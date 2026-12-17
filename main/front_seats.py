"""프론트(yh-front/script.js SV_SEATCAM.layout)와 같은 좌석 계산.
seat-map: columns(화면 왼→오), rows(화면 위→아래), area(좌석 전체 사각형 네 꼭짓점, 영상 대비 0~1).
사람 기준점 = 사람 박스 가로 중앙 · 위에서 30% (프론트 BODY_Y) → 원근 변환으로 좌석 칸."""
BODY_Y = 0.3


def homography(area):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = area["topLeft"], area["topRight"], area["bottomRight"], area["bottomLeft"]
    sx, sy = x0 - x1 + x2 - x3, y0 - y1 + y2 - y3
    g = h = 0.0
    if sx or sy:
        dx1, dx2, dy1, dy2 = x1 - x2, x3 - x2, y1 - y2, y3 - y2
        den = dx1 * dy2 - dx2 * dy1
        g = (sx * dy2 - dx2 * sy) / den
        h = (dx1 * sy - sx * dy1) / den
    return [[x1 - x0 + g * x1, x3 - x0 + h * x3, x0], [y1 - y0 + g * y1, y3 - y0 + h * y3, y0], [g, h, 1.0]]


def invert3(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    A, B, C = e * i - f * h, -(d * i - f * g), d * h - e * g
    det = a * A + b * B + c * C
    return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
            [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
            [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]]


def apply(m, x, y):
    w = m[2][0] * x + m[2][1] * y + m[2][2]
    return (m[0][0] * x + m[0][1] * y + m[0][2]) / w, (m[1][0] * x + m[1][1] * y + m[1][2]) / w


class SeatLayout:
    def __init__(self, seat_map):
        self.cols, self.rows = seat_map["columns"], seat_map["rows"]
        self.Hinv = invert3(homography(seat_map["area"]))

    def locate(self, x, y):
        """영상 대비 0~1 좌표 → 'B3' 같은 좌석 | None"""
        u, v = apply(self.Hinv, x, y)
        if not (0 <= u < 1 and 0 <= v < 1):
            return None
        return f"{self.cols[int(u * len(self.cols))]}{self.rows[int(v * len(self.rows))]}"

    def seat_of_box(self, box, W, H):
        x1, y1, x2, y2 = box[:4]
        return self.locate((x1 + x2) / 2 / W, (y1 + BODY_Y * (y2 - y1)) / H)

    def assign(self, boxes, W, H):
        """{자리: 사람 박스} → {자리: 좌석}. 겹치지 않으면 seat_of_box 그대로.
        두 사람 이상이 같은 칸이면 (카메라 각도가 좌석 영역 설정과 다를 때) 겹친 사람들을 칸 중심에 가까운 순서로 빈 칸에 나눠 넣음"""
        nc, nr = len(self.cols), len(self.rows)
        pos = {}
        for sid, (x1, y1, x2, y2) in ((k, b[:4]) for k, b in boxes.items()):
            u, v = apply(self.Hinv, (x1 + x2) / 2 / W, (y1 + BODY_Y * (y2 - y1)) / H)
            pos[sid] = (u * nc, v * nr)
        out = {sid: self.seat_of_box(b, W, H) for sid, b in boxes.items()}
        clash = {s for s in out.values() if s and list(out.values()).count(s) > 1}
        if not clash:
            return out
        movers = [sid for sid, s in out.items() if s in clash]
        taken = {s for s in out.values() if s and s not in clash}
        cells = [(c, r, f"{self.cols[c]}{self.rows[r]}") for c in range(nc) for r in range(nr)]
        pairs = sorted(((pos[sid][0] - c - 0.5) ** 2 + (pos[sid][1] - r - 0.5) ** 2, sid, name)
                       for sid in movers for c, r, name in cells)
        for _, sid, name in pairs:
            if sid in movers and name not in taken:
                out[sid] = name; taken.add(name); movers.remove(sid)
        return out

    def assign_present(self, boxes, W, H, present):
        """{자리: 사람 박스} → {자리: 좌석}, 감독관이 입실 체크한 좌석에만 1:1 로 (12/17 사용자 요청: 사람이 아니라 자리 기준).
        영상 속 사람마다 좌석 칸 좌표(열·줄 단위)를 구하고, 입실 좌석 칸 중심까지 거리 제곱 합이 가장 작은 짝을 고름.
        카메라 각도·좌석 영역 설정이 조금 달라 한 줄씩 밀려 보여도 감독관이 본 좌석으로 붙음.
        입실 좌석보다 사람이 많으면 남는 사람은 예전 방식(assign) 좌석"""
        from itertools import permutations
        nc, nr = len(self.cols), len(self.rows)
        cell = {f"{c}{r}": (i + 0.5, j + 0.5) for i, c in enumerate(self.cols) for j, r in enumerate(self.rows)}
        seats = [s for s in sorted(present) if s in cell]
        pos = {}
        for sid, (x1, y1, x2, y2) in ((k, b[:4]) for k, b in boxes.items()):
            u, v = apply(self.Hinv, (x1 + x2) / 2 / W, (y1 + BODY_Y * (y2 - y1)) / H)
            pos[sid] = (u * nc, v * nr)
        out = self.assign(boxes, W, H)
        people = sorted(pos)
        if not seats or not people or len(people) > 8:
            return out
        d = lambda p, s: (pos[p][0] - cell[s][0]) ** 2 + (pos[p][1] - cell[s][1]) ** 2
        best = None
        if len(people) <= len(seats):
            for perm in permutations(seats, len(people)):
                c = sum(d(p, s) for p, s in zip(people, perm))
                if best is None or c < best[0]:
                    best = (c, dict(zip(people, perm)))
        else:
            for perm in permutations(people, len(seats)):
                c = sum(d(p, s) for p, s in zip(perm, seats))
                if best is None or c < best[0]:
                    best = (c, dict(zip(perm, seats)))
        taken = set(best[1].values())
        for p in people:
            if p not in best[1] and out.get(p) in taken:
                out[p] = None                       # 남는 사람이 입실 좌석과 겹치면 좌석 없음
        out.update(best[1])
        return out



def rank_match(points, columns, rows, present):
    """카메라가 찾은 책상 → 입실 좌석을 '줄·열 순서'로 짝지음 (좌석 영역을 몰라도 됨, 12/17 웹캠 실시간용).
    points = {책상: (x, y)} 영상 대비 0~1 / columns = 화면 왼→오 열 이름 / rows = 화면 위→아래 줄 이름 / present = 입실 좌석
    입실 좌석의 줄마다 인원수를 알므로, 찾은 책상을 위에서부터 그 줄 수만큼 y 가 크게 벌어지는 곳에서 끊어 줄로 나누고
    줄 안에서는 왼쪽부터 짝지음. 줄 수·줄별 인원이 입실 좌석과 다르면 None (호출한 쪽이 다른 방법을 씀)"""
    cell = [(j, i, f"{c}{r}") for j, r in enumerate(rows) for i, c in enumerate(columns) if f"{c}{r}" in present]
    want = [[s for j2, i, s in sorted(cell, key=lambda x: x[1]) if j2 == j] for j in sorted({j for j, _, _ in cell})]
    if not want or len(points) != len(cell):
        return None
    ids = sorted(points, key=lambda k: points[k][1])
    k = len(want)
    cuts = sorted(sorted(range(1, len(ids)), key=lambda n: points[ids[n]][1] - points[ids[n - 1]][1], reverse=True)[:k - 1])
    groups, prev = [], 0
    for c in cuts + [len(ids)]:
        groups.append(ids[prev:c])
        prev = c
    if len(groups) != k or any(len(g) != len(w) for g, w in zip(groups, want)):
        return None
    out = {}
    for g, w in zip(groups, want):
        for sid, seat in zip(sorted(g, key=lambda s: points[s][0]), w):
            out[sid] = seat
    return out

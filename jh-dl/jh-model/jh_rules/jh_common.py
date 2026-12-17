"""공통: 관절 번호, 사람 목록 만들기, 자리 배정, 횟수 세기"""

import numpy as np

PERSON_CONF = 0.5   # 이 확률 이상인 사람만 사용
KP_CONF = 0.5       # 이 확률 이상인 관절만 '보임'
STAND_RATIO = 2.5   # 허벅지가 안 보일 때만 쓰는 예비 기준: 박스 높이가 너비의 이 배 이상 + 발목 보임 → '서 있음'
THIGH_DROP = 0.6    # 무릎이 엉덩이보다 '몸통 길이 × 이 값' 이상 아래 + 허벅지가 세로 → '서 있음' (임의값)

# COCO 관절 번호
NOSE = 0
L_SH, R_SH = 5, 6
L_WR, R_WR = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANK, R_ANK = 15, 16


def fmt(sec):
    """시험 시작 후 경과 시간 → mm:ss"""
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def inside(pt, r):
    return r[0] <= pt[0] <= r[2] and r[1] <= pt[1] <= r[3]


GAP_SEC = 1.0   # 조건이 이 시간보다 짧게 끊기면 같은 행동이 이어진 것으로 봄 (관절 깜빡임 대비, 임의값)


class Episode:
    """조건이 min_sec 이상 이어지면 1회로 세고, 시작·끝을 기록.
    GAP_SEC 보다 짧게 끊긴 건 무시 (한두 장면 관절을 놓쳐도 1회가 2회로 쪼개지지 않게)"""

    def __init__(self, seat, kind, min_sec, log):
        self.seat, self.kind, self.min_sec, self.log = seat, kind, min_sec, log
        self.since = None
        self.last_true = None
        self.active = False
        self.count = 0
        self.total = 0.0

    def update(self, cond, t):
        if cond:
            if self.since is None:
                self.since = t
            self.last_true = t
            if not self.active and t - self.since >= self.min_sec:
                self.active = True
                self.count += 1
                print(f"[{fmt(t)}] {self.seat['label']}  {self.kind} 시작 ({self.count}회째)")
        elif self.since is not None and t - self.last_true < GAP_SEC:
            return  # 잠깐 끊김 → 계속 이어지는 것으로
        else:
            self.close(self.last_true if self.last_true is not None else t)

    def close(self, t):
        if self.active:
            dur = t - self.since
            self.total += dur
            self.log.append([self.seat["id"], self.seat["exam_no"], self.kind,
                             fmt(self.since), fmt(t), round(dur, 1)])
            print(f"[{fmt(t)}] {self.seat['label']}  {self.kind} 끝 ({dur:.1f}초)")
        self.since, self.last_true, self.active = None, None, False

    def current(self, t):
        return t - self.since if self.active else 0.0


class MoveCounter:
    """반복 동작 세기: 손이 영역에 '들어왔다 떨어진' 횟수.
    press_sec 이상 들어와 있으면 1회, release_sec 이상 떨어져야 다음 회를 셀 수 있음.
    (release_sec 보다 짧게 떨어진 건 관절 깜빡임으로 보고 같은 동작으로 봄)
    12/11: 판정 간격이 press_sec 보다 길면 한 장면만 닿아도 1회로 셈 (예전엔 두 장면 연속이어야 해서 짧은 터치를 놓침),
           '영역 밖'이 release_miss 장면 연속이어야 뗀 것으로 봄 (한 장면만 놓쳐도 쪼개지던 것 막기)"""

    def __init__(self, seat, kind, press_sec, release_sec, log, long_sec=None, long_kind=None, release_miss=1):
        self.seat, self.kind, self.log = seat, kind, log
        self.long_sec, self.long_kind = long_sec, long_kind  # 이 시간 이상 닿아 있었으면 long_kind 로 기록
        self.long = 0
        self.press_sec, self.release_sec = press_sec, release_sec
        self.release_miss, self.miss = release_miss, 0
        self.since = self.last_in = None
        self.prev_t = None
        self.pressed = False
        self.count = 0

    def update(self, cond, t):
        step = 0.0 if self.prev_t is None else t - self.prev_t  # 이번 판정이 대표하는 시간
        self.prev_t = t
        if cond:
            self.miss = 0
            if self.since is None:
                self.since = t
            self.last_in = t
            if not self.pressed and (t - self.since) + step >= self.press_sec:
                self.pressed = True
                self.count += 1
        elif self.since is not None:
            self.miss += 1
            if t - self.last_in >= self.release_sec and self.miss >= self.release_miss:
                self.close()

    def close(self, t=None):
        if self.pressed:
            dur = self.last_in - self.since
            kind = self.kind
            if self.long_sec is not None and dur >= self.long_sec:
                kind = self.long_kind
                self.long += 1
            self.log.append([self.seat["id"], self.seat["exam_no"], kind,
                             fmt(self.since), fmt(self.last_in), round(dur, 1)])
        self.since = self.last_in = None
        self.pressed = False
        self.miss = 0


def open_cam(source, w=1920, h=1080):
    """웹캠 번호 / 영상 파일 열기. 웹캠은 DirectShow 를 먼저 씀
    (12/11: USB 웹캠 C920 을 기본 방식(MSMF)으로 열면 첫 화면 뒤 'can't grab frame' 으로 멈춤)"""
    import cv2
    if not str(source).isdigit():
        return cv2.VideoCapture(source)
    for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(int(source), api)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            ok = any(cap.read()[0] for _ in range(5))
            if ok:
                return cap
        cap.release()
    return cv2.VideoCapture(int(source))


def face_box(p, conf=0.3):
    """예비용 얼굴 네모: 자세 관절(코·눈·귀)로 대략 계산.
    얼굴 담당 결과가 없거나 얼굴을 놓쳤을 때 화면 테두리가 비지 않게 쓰는 용도."""
    if p is None:
        return None
    k, kc = p["kxy"], p["kc"]
    pts = [k[j] for j in range(5) if kc[j] >= conf]  # 0 코, 1·2 눈, 3·4 귀
    if not pts:
        return None
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    ws = []
    if kc[3] >= conf and kc[4] >= conf:
        ws.append(abs(k[3][0] - k[4][0]) * 1.1)
    if kc[1] >= conf and kc[2] >= conf:
        ws.append(abs(k[1][0] - k[2][0]) * 2.4)
    if kc[L_SH] >= conf and kc[R_SH] >= conf:
        ws.append(abs(k[L_SH][0] - k[R_SH][0]) * 0.45)
    w = max(ws) if ws else (p["box"][2] - p["box"][0]) * 0.3
    h = w * 1.3
    cx = sum(xs) / len(xs)
    cy = k[NOSE][1] if kc[NOSE] >= conf else sum(ys) / len(ys)
    return [int(cx - w / 2), int(cy - 0.6 * h), int(cx + w / 2), int(cy + 0.4 * h)]


def behaviors(rows):
    """좌석 하나의 사건 목록 → 행동별 횟수 + 타임스탬프 (12/10 결정: 행동마다 좌석별로 횟수와 시간 기록)
    rows: dict(event, start, end, sec, clock_start, clock_end)
    옷 만지기 = 닿을 때마다 1회, 잠깐 닿음 '터치' / 오래 만짐 '만짐' 으로 나눠서 (12/11)"""
    def times(name, **extra):
        return [dict({"start": r["start"], "end": r["end"], "sec": float(r["sec"]),
                      "clock_start": r.get("clock_start", ""), "clock_end": r.get("clock_end", "")}, **extra)
                for r in rows if r["event"] == name]

    ab, wr = times("자리비움"), times("손목 책상 밑") + times("손목 책상 밖")
    tap, hold = times("옷 만지기(터치)", kind="터치"), times("옷 만지기(만짐)", kind="만짐")
    return {
        "자리비움": {"value": 1 if ab else 0, "count": len(ab), "times": ab},
        "손목 책상 밑": {"count": len(wr), "times": wr},
        "옷 만지기": {"count": len(tap) + len(hold), "touch": len(tap), "hold": len(hold),
                   "times": sorted(tap + hold, key=lambda x: x["start"])},
    }


def is_standing(k, kc, box, conf=KP_CONF):
    """서 있는지: 허벅지(엉덩이→무릎)가 세로로 길게 내려가 있으면 서 있음, 가로(앉음)면 아님.
    멀리서 앉은 모습이 다리까지 다 보여도 '앉음'으로 봄 (12/10 멀리서 테스트에서 앉은 사람을 서 있다고 빼던 문제)"""
    sh = [k[j][1] for j in (L_SH, R_SH) if kc[j] >= conf]
    votes = []
    for hip, knee in ((L_HIP, L_KNEE), (R_HIP, R_KNEE)):
        if kc[hip] >= conf and kc[knee] >= conf and sh:
            torso = max(1.0, k[hip][1] - min(sh))
            dx, dy = k[knee][0] - k[hip][0], k[knee][1] - k[hip][1]
            votes.append(dy > THIGH_DROP * torso and abs(dy) > 1.2 * abs(dx))
    if votes:
        return all(votes)
    # 허벅지가 안 보이면(책상에 가려짐 등) 아주 길쭉하고 발목까지 보일 때만 서 있음
    x1, y1, x2, y2 = box
    return (y2 - y1) > STAND_RATIO * (x2 - x1) and max(kc[L_ANK], kc[R_ANK]) >= conf


def person_list(r, min_conf=None):
    """YOLO pose 결과 → 앉은 사람 목록 (서 있는 사람 제외). min_conf: 사람 확률 기준 (기본 PERSON_CONF)"""
    min_conf = PERSON_CONF if min_conf is None else min_conf
    out = []
    if r.boxes is None or r.keypoints is None:
        return out
    confs = r.boxes.conf.cpu().numpy()
    xyxy = r.boxes.xyxy.cpu().numpy()
    kxy = r.keypoints.xy.cpu().numpy()
    kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kxy.shape[:2])
    for i, c in enumerate(confs):
        if c < min_conf:
            continue
        x1, y1, x2, y2 = xyxy[i]
        k, kcf = kxy[i], kc[i]
        if is_standing(k, kcf, (x1, y1, x2, y2)):
            continue  # 서 있는 사람(감독관 등)
        # 자리 배정 기준점: 어깨 중간점 (안 보이면 박스 위쪽 1/3 지점)
        if kcf[L_SH] >= KP_CONF and kcf[R_SH] >= KP_CONF:
            anchor = ((k[L_SH][0] + k[R_SH][0]) / 2, (k[L_SH][1] + k[R_SH][1]) / 2)
        else:
            anchor = ((x1 + x2) / 2, y1 + (y2 - y1) / 3)
        out.append({"box": (x1, y1, x2, y2), "area": (x2 - x1) * (y2 - y1),
                    "kxy": k, "kc": kcf, "anchor": anchor})
    return out


ZOOM_H = 0.4      # 사람 키가 화면 높이의 이 비율보다 작으면(멀리 있음) 그 사람 부분만 잘라 크게 다시 봄
ZOOM_IMGSZ = 416      # 12/11: 640 → 416 (속도 164ms → 89ms, 손목 확실도는 비슷)


def zoom_refine(model, frame, people):
    """멀리 있어 작게 나온 사람은 주변을 잘라 확대해서 관절을 다시 찾고, 더 확실한 관절로 바꿈.
    (12/10 멀리서 테스트: 손목이 보이는 비율 78% → 84%, yolo11n 기준)
    12/11: 잘라낸 사람들을 한 번에 묶어서 AI 에 넣음 (사람마다 따로 넣으면 사람 수만큼 느려짐)"""
    H, W = frame.shape[:2]
    todo = []
    for p in people:
        x1, y1, x2, y2 = p["box"]
        bw, bh = x2 - x1, y2 - y1
        if bh >= ZOOM_H * H:
            continue
        cx1, cy1 = int(max(0, x1 - 0.4 * bw)), int(max(0, y1 - 0.25 * bh))
        cx2, cy2 = int(min(W, x2 + 0.4 * bw)), int(min(H, y2 + 0.25 * bh))
        todo.append((p, cx1, cy1, frame[cy1:cy2, cx1:cx2]))
    if not todo:
        return people
    results = model([c for _, _, _, c in todo], imgsz=ZOOM_IMGSZ, verbose=False)
    for (p, cx1, cy1, _), r in zip(todo, results):
        x1, y1, x2, y2 = p["box"]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            continue
        bx = r.boxes.xyxy.cpu().numpy()
        mid = ((x1 + x2) / 2 - cx1, (y1 + y2) / 2 - cy1)
        j = int(np.argmin([((b[0] + b[2]) / 2 - mid[0]) ** 2 + ((b[1] + b[3]) / 2 - mid[1]) ** 2 for b in bx]))
        k2 = r.keypoints.xy[j].cpu().numpy() + np.array([cx1, cy1])
        c2 = r.keypoints.conf[j].cpu().numpy() if r.keypoints.conf is not None else np.ones(len(k2))
        better = c2 > p["kc"]
        p["kxy"] = np.where(better[:, None], k2, p["kxy"])
        p["kc"] = np.where(better, c2, p["kc"])
        k, kc = p["kxy"], p["kc"]
        if kc[L_SH] >= KP_CONF and kc[R_SH] >= KP_CONF:
            p["anchor"] = ((k[L_SH][0] + k[R_SH][0]) / 2, (k[L_SH][1] + k[R_SH][1]) / 2)
    return people


def assign(people, seats):
    """자리 영역 안에 기준점(어깨 중간)이 있는 사람을 그 자리에 배정 (자리당 1명, 사람당 1자리).
    12/11: 4명 이상이면 앞줄 사람 영역이 뒷줄까지 겹침 → 영역 안 후보 중 책상 윗면 가운데에 가장 가까운 짝부터 배정
    (예전: 자리 순서대로 '가장 큰 사람' → 앞줄 큰 사람이 뒷줄 자리에 잡힐 수 있었음)"""
    pairs = []
    for si, s in enumerate(seats):
        x1, top, x2, _ = s["desk"]
        cx, w = (x1 + x2) / 2, max(1.0, x2 - x1)
        for pi, p in enumerate(people):
            if inside(p["anchor"], s["zone"]):
                ax, ay = p["anchor"]
                pairs.append((((ax - cx) / w) ** 2 + ((ay - top) / w) ** 2, si, pi))
    used_s, used_p, result = set(), set(), {}
    for _, si, pi in sorted(pairs):
        if si in used_s or pi in used_p:
            continue
        used_s.add(si)
        used_p.add(pi)
        result[seats[si]["id"]] = people[pi]
    return result


OCC_MAX = 0.5  # 팔 영역이 앞사람 머리·어깨에 이 비율 넘게 가리면 손목·옷 만지기는 판정하지 않음 (12/11, 임의값)


def occluded(p, people):
    """p 의 팔 영역(어깨 ~ 어깨 아래 1.2배, 좌우 0.5배 넓힘)이 앞사람(박스 아래가 더 아래) 머리·어깨에 가린 비율 (0~1).
    어깨가 안 보이면 1"""
    k, kc = p["kxy"], p["kc"]
    if min(kc[L_SH], kc[R_SH]) < KP_CONF:
        return 1.0
    sx1, sx2 = sorted([k[L_SH][0], k[R_SH][0]])
    sw = sx2 - sx1
    sy = (k[L_SH][1] + k[R_SH][1]) / 2
    r = (sx1 - 0.5 * sw, sy, sx2 + 0.5 * sw, sy + 1.2 * sw)
    area = max(1e-6, (r[2] - r[0]) * (r[3] - r[1]))
    worst = 0.0
    for q in people:
        if q is p or q["box"][3] <= p["box"][3]:
            continue
        qk, qc, b = q["kxy"], q["kc"], q["box"]
        if min(qc[L_SH], qc[R_SH]) >= KP_CONF:
            hy = (qk[L_SH][1] + qk[R_SH][1]) / 2 + 0.6 * abs(qk[L_SH][0] - qk[R_SH][0])
        else:
            hy = b[1] + (b[3] - b[1]) * 0.4
        w = max(0, min(r[2], b[2]) - max(r[0], b[0]))
        h = max(0, min(r[3], hy) - max(r[1], b[1]))
        worst = max(worst, w * h / area)
    return worst


# 12/13: 앉아 있는 사람만 자리 주인으로 (지나가는 사람을 빈자리 주인으로 착각하지 않게)
SEAT_BIG = 1.3  # 몸 크기(어깨너비×1.5)가 자리 평소 크기의 이 배보다 크면 서서 걷는 사람 → 그 자리 사람 아님 (지나갈 때 1.4~1.6배, 앉은 사람 99% 는 1.2배 이하)


def seated_fix(assigned, people, seat_pts):
    """팀 공통 자리 배정 결과에서 '서서 지나가는 사람'(몸이 너무 크게 보임)만 빼고,
    그 자리 근처의 다른 사람(앉은 주인)으로 바꿈. 어깨·귀가 안 보여 크기를 모르면 그대로 둠.
    seat_pts: {자리: (x, y, 크기)}. 반환 {자리: 사람}"""
    from seats import seat_point

    def big(p, pt):
        sp = seat_point(p["box"], p["kxy"], p["kc"])
        return sp is not None and sp[2] / pt[2] > SEAT_BIG

    out, used = {}, {id(p) for p in assigned.values()}
    for sid, p in assigned.items():
        pt = seat_pts.get(sid)
        if pt is None or not big(p, pt):
            out[sid] = p
            continue
        best = None  # 지나가는 사람 대신, 자리 근처에 있는 다른 (작은) 사람
        for q in people:
            if id(q) in used or big(q, pt):
                continue
            sp = seat_point(q["box"], q["kxy"], q["kc"])
            if sp is None:
                continue
            d = ((sp[0] - pt[0]) ** 2 + (sp[1] - pt[1]) ** 2) ** 0.5 / pt[2]
            if d <= 0.8 and (best is None or d < best[0]):
                best = (d, q)
        if best:
            out[sid] = best[1]
            used.add(id(best[1]))
    # 12/13: 팀 공통 배정은 어깨·귀가 안 보이면(숙여서 손을 내릴 때 등) 사람을 자리에 안 넣음
    # → 빈 자리는 남은 사람 중 '어깨 가운데(안 보이면 박스 위 1/3)'가 자리 점 가까이 있는 사람으로 채움
    for sid, pt in seat_pts.items():
        if sid in out:
            continue
        best = None
        for q in people:
            if id(q) in used:
                continue
            ax, ay = anchor_of(q)
            d = ((ax - pt[0]) ** 2 + (ay - pt[1]) ** 2) ** 0.5 / pt[2]
            if d <= 0.8 and (best is None or d < best[0]):
                best = (d, q)
        if best:
            out[sid] = best[1]
            used.add(id(best[1]))
    return out


def anchor_of(p):
    k, kc, (x1, y1, x2, y2) = p["kxy"], p["kc"], p["box"]
    if kc[L_SH] >= KP_CONF and kc[R_SH] >= KP_CONF:
        return (k[L_SH][0] + k[R_SH][0]) / 2, (k[L_SH][1] + k[R_SH][1]) / 2
    return (x1 + x2) / 2, y1 + (y2 - y1) / 3


# 12/13: 자리비움 확인용. 앞사람과 겹치면 AI 확률이 0.5 아래로 떨어져 사람 목록에서 빠짐 → 자리비움 오탐 (조원 영상 조원1 2:40)
# 앉아 있을 때 0.43~0.85, 실제로 비웠을 때 0.0 → 빈자리로 보일 때 이 확률 이상인 사람이 자리에 있으면 '있음'
ABSENT_CONF = 0.3


def someone_at_seat(low_people, pt):
    """확률 낮은 사람까지 포함한 목록에서, 자리 점(pt=(x, y, 크기)) 근처에 앉은 크기의 사람이 있는지"""
    from seats import seat_point
    for q in low_people:
        sp = seat_point(q["box"], q["kxy"], q["kc"])
        if sp is None:
            continue
        d = ((sp[0] - pt[0]) ** 2 + (sp[1] - pt[1]) ** 2) ** 0.5 / pt[2]
        if d <= 0.5 and 0.55 <= sp[2] / pt[2] <= SEAT_BIG:
            return True
    return False

"""
좌석 등록 도구 (시험 시작 전 1번 실행)

카메라 화면(또는 사진·영상)에서 책상마다 영역을 정해 seats.json 으로 저장합니다.
같이 seating.csv (자리번호 ↔ 수험번호 배치도) 틀도 만들어 줍니다.

실행 예
    python jh_seat_setup.py                     # 웹캠 0번 화면에서 직접 그리기
    python jh_seat_setup.py --source class.jpg  # 사진에서 그리기
    python jh_seat_setup.py --auto              # AI가 앉은 사람 위치로 자동 생성 (확인 후 저장)
    python jh_seat_setup.py --grid 3x2 --me     # 3명 x 2줄 + 내 자리(아랫줄 가운데)만 크게 (웹캠 테스트)
    python jh_seat_setup.py --empty 4 --live    # 내 자리 크게 + 사람 없는 곳에 작은 빈 자리 4개 (웹캠 테스트)

직접 그리기 조작
    마우스 드래그 : 책상 영역(책상 윗면) 그리기 → 자리 1, 2, 3 ... 순서로 번호가 붙음
    u : 마지막 자리 지우기
    s 또는 Enter : 저장하고 종료
    (q, Esc, 창 닫기도 그린 자리가 있으면 저장하고 종료)

자리 영역(zone)은 책상 영역 위쪽으로 자동으로 넓혀 만듭니다.
(칠판 위 정면 카메라에서는 앉은 사람의 상반신이 책상 위쪽에 찍히기 때문)
"""

import argparse
import csv
import json
import os

import cv2
import numpy as np

sys_path = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402

if sys_path not in sys.path:
    sys.path.insert(0, sys_path)
from jh_rules.jh_common import is_standing  # noqa: E402

ZONE_UP = 1.0      # 자리 영역을 책상 위로 '책상 너비 x 이 값' 만큼 올림
ZONE_SIDE = 0.10   # 자리 영역을 좌우로 '책상 너비 x 이 값' 만큼 넓힘
STAND_RATIO = 1.8  # 박스 높이가 너비의 이 배 이상이고 발목이 보이면 '서 있음'


def zone_from_desk(desk, w, h):
    x1, y1, x2, y2 = desk
    dw = x2 - x1
    zx1 = max(0, int(x1 - ZONE_SIDE * dw))
    zx2 = min(w - 1, int(x2 + ZONE_SIDE * dw))
    zy1 = max(0, int(y1 - ZONE_UP * dw))
    return [zx1, zy1, zx2, int(y2)]


ME_WIDEN = 0.1  # (12/10 옆 사람 때문에 0.2 → 0.1) --empty 에서 내 자리를 좌우로 더 넓히는 비율 (임의값)
BLUR_LIVE = True  # --no-blur 면 각도 맞추는 화면에서 다른 사람 모자이크 안 함
ME_IDX = None  # --grid 와 --me 를 같이 쓸 때 내 자리 번호(0부터). 다른 자리 영역은 내 영역과 안 겹치게 잘림


def clip_zone(z, mz):
    """z 에서 mz(내 자리 영역)와 겹치는 부분을 빼고 남는 가장 큰 직사각형"""
    if z[2] <= mz[0] or mz[2] <= z[0] or z[3] <= mz[1] or mz[3] <= z[1]:
        return z
    parts = [[z[0], z[1], min(z[2], mz[0]), z[3]], [max(z[0], mz[2]), z[1], z[2], z[3]],
             [z[0], z[1], z[2], min(z[3], mz[1])], [z[0], max(z[1], mz[3]), z[2], z[3]]]
    parts = [q for q in parts if q[2] > q[0] and q[3] > q[1]]
    if not parts:
        return [z[0], z[1], z[0], z[1]]  # 내 몸에 완전히 가려진 자리 → 아무도 배정 안 됨
    return max(parts, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))


def split_neighbors(desks, zs):
    """같은 줄 옆 사람끼리 자리 영역이 겹치면 두 책상 가운데에서 나눔 (12/11, 4명 이상 대비)"""
    zs = [list(z) for z in zs]
    for i, a in enumerate(desks):
        for j, b in enumerate(desks):
            if j <= i:
                continue
            same_row = min(a[3], b[3]) - max(a[1], b[1]) > 0.5 * min(a[3] - a[1], b[3] - b[1])
            if not same_row:
                continue
            l, r = (i, j) if a[0] + a[2] < b[0] + b[2] else (j, i)
            if zs[l][2] > zs[r][0]:
                mid = int(((desks[l][0] + desks[l][2]) / 2 + (desks[r][0] + desks[r][2]) / 2) / 2)
                mid = min(max(mid, desks[l][2]), desks[r][0]) if desks[l][2] <= desks[r][0] else mid
                zs[l][2], zs[r][0] = mid, mid
    return zs


def zones_for(desks, w, h):
    zs = split_neighbors(desks, [zone_from_desk(d, w, h) for d in desks])
    if ME_IDX is not None and ME_IDX < len(zs):
        zs = [z if i == ME_IDX else clip_zone(z, zs[ME_IDX]) for i, z in enumerate(zs)]
    return zs


def live_frame(cap, model_path, grid="", me_on=False, skip=(), empty=0):
    """웹캠 화면을 계속 보여 주며 각도를 맞추게 함 → Enter / Space / s / 창 X 로 그 순간 화면을 사용"""
    from ultralytics import YOLO

    model = YOLO(model_path)
    win = "angle  (Enter / Space / X: use this view)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    frame, sk, i, shown = None, None, 0, False
    while True:
        ok, f = cap.read()
        if not ok:
            continue
        frame = f
        if i % 5 == 0:
            r = model(f, imgsz=640, verbose=False)[0]
            sk = r.plot(boxes=False, labels=False)
            if BLUR_LIVE:
                sk = blur_others_from_result(sk, r)
            if empty:  # 지금 화면이면 좌석이 어떻게 잡힐지 미리 보여 줌
                hh, ww = f.shape[:2]
                sk = draw(sk, empty_plan(ww, hh, empty, r))
            elif grid:
                hh, ww = f.shape[:2]
                sk = draw(sk, grid_plan(ww, hh, grid, me_on, desks_from_result(r), skip))
        show = sk.copy() if sk is not None else f.copy()
        h = show.shape[0]
        cv2.putText(show, "Desk + hands + notebook at the bottom, shoulders visible", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        cv2.putText(show, "Enter / Space / close window = use this view", (20, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        cv2.imshow(win, show)
        k = cv2.waitKey(1) & 0xFF
        visible = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 1
        closed = shown and not visible
        shown = shown or visible
        i += 1
        if k in (13, 32, ord("s"), ord("q"), 27) or closed or os.path.exists("STOP"):
            break
    if os.path.exists("STOP"):
        os.remove("STOP")
    cv2.destroyAllWindows()
    print("[각도] 이 화면으로 좌석을 만들어요")
    return frame


def grab_frame(source, live=False, model_path=None, grid="", me_on=False, skip=(), empty=0):
    if os.path.isfile(source) and source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        return cv2.imread(source)
    from jh_rules.jh_common import open_cam
    cap = open_cam(source)
    if live:
        frame = live_frame(cap, model_path, grid, me_on, skip, empty)
        cap.release()
        return frame
    frame = None
    for _ in range(15):  # 카메라가 밝기를 맞출 시간
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    return frame


def auto_desks(frame, model_path, conf=0.5):
    """앉은 사람의 어깨·손목 위치로 책상 영역을 대략 추정"""
    from ultralytics import YOLO

    r = YOLO(model_path)(frame, imgsz=1280, verbose=False)[0]
    return desks_from_result(r, conf)


def desks_from_result(r, conf=0.5):
    desks = []
    if r.boxes is None:
        return desks
    for i, c in enumerate(r.boxes.conf.cpu().numpy()):
        if c < conf:
            continue
        x1, y1, x2, y2 = r.boxes.xyxy[i].cpu().numpy()
        kxy = r.keypoints.xy[i].cpu().numpy()
        kc = r.keypoints.conf[i].cpu().numpy()
        if is_standing(kxy, kc, (x1, y1, x2, y2)):
            continue  # 키가 길고 발목까지 보이면 서 있는 사람(감독관 등) → 자리로 만들지 않음
        bh = y2 - y1
        # 책상 윗면: 손목이 보이면 손목 높이, 아니면 사람 박스 아래쪽 1/3
        wr = [kxy[k][1] for k in (9, 10) if kc[k] >= 0.5]
        top = min(wr) - 0.05 * bh if wr else y2 - bh / 3
        desks.append([int(x1), int(top), int(x2), int(y2 + 0.05 * bh)])

    # 위쪽 줄(뒷줄)부터, 같은 줄은 왼쪽부터 번호
    if desks:
        hs = np.median([d[3] - d[1] for d in desks])
        desks.sort(key=lambda d: (d[1] + d[3]) / 2)
        rows, cur = [], [desks[0]]
        for d in desks[1:]:
            if abs((d[1] + d[3]) / 2 - (cur[-1][1] + cur[-1][3]) / 2) < hs:
                cur.append(d)
            else:
                rows.append(cur)
                cur = [d]
        rows.append(cur)
        desks = [d for row in rows for d in sorted(row, key=lambda d: d[0])]
    return desks


def fill_desks(desks, n, w, h, cols=3, rows=2):
    """자리가 n개보다 적으면 화면을 cols x rows 칸으로 나눠 가상 자리를 채움 (노트북 웹캠 테스트용).
    이미 있는 사람(어깨 근처)을 덮는 칸은 건너뜀."""
    people = [((d[0] + d[2]) / 2, d[1] - 0.25 * (d[2] - d[0])) for d in desks]
    cw, ch = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            if len(desks) >= n:
                return desks
            d = [int(c * cw + 0.1 * cw), int(r * ch + 0.65 * ch), int((c + 1) * cw - 0.1 * cw), int((r + 1) * ch - 0.02 * ch)]
            z = zone_from_desk(d, w, h)
            if any(z[0] <= px <= z[2] and z[1] <= py <= z[3] for px, py in people):
                continue
            desks.append(d)
    return desks


def solo_desks(desks, n_empty, w, h):
    """노트북 웹캠 테스트용: 가장 큰 사람(나) 자리 1개 + 옆 빈 공간에 빈 자리 n_empty개를 세로로"""
    if not desks:
        raise SystemExit("화면에서 사람을 찾지 못했어요. 카메라 앞에 앉아 주세요.")
    me = max(desks, key=lambda d: d[2] - d[0])  # 카메라에 가장 가까운(가장 넓은) 사람 = 나
    me = [me[0], me[1], me[2], min(me[3], h - 2)]
    z = zone_from_desk(me, w, h)
    # 다른 사람이 없는 쪽에 빈 자리 배치 (양쪽 다 비면 더 넓은 쪽)
    others = [((d[0] + d[2]) / 2) for d in desks if d is not me and d[:2] != me[:2]]
    left_busy = any(x < z[0] for x in others)
    right_busy = any(x > z[2] for x in others)
    use_right = (not right_busy and left_busy) or (left_busy == right_busy and w - z[2] >= z[0])
    x1, x2 = (z[2] + 10, w - 10) if use_right else (10, z[0] - 10)
    sw, ch = x2 - x1, h / n_empty
    out = [me]
    for i in range(n_empty):
        dw = 0.8 * sw
        dx1 = x1 + 0.1 * sw
        out.append([int(dx1), int((i + 1) * ch - 0.3 * ch), int(dx1 + dw), int((i + 1) * ch - 0.03 * ch)])
    return out


def blur_faces(frame, model_path):
    """미리보기 사진에 얼굴이 남지 않게 사람 머리 부분을 모자이크"""
    from ultralytics import YOLO

    img = frame.copy()
    h, w = img.shape[:2]
    r = YOLO(model_path)(img, imgsz=1280, verbose=False)[0]
    if r.boxes is None or r.keypoints is None:
        return img
    boxes = r.boxes.xyxy.cpu().numpy()
    me = int(np.argmax(boxes[:, 2] - boxes[:, 0])) if len(boxes) else -1  # 가장 넓은 사람 = 나
    for i, (kxy, kc, box) in enumerate(zip(r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy(), boxes)):
        pts = np.array([kxy[k] for k in range(5) if kc[k] >= 0.3])  # 코, 눈, 귀
        if i != me:  # 다른 사람은 몸 전체 (뒷모습·지나가는 사람 포함)
            x1, y1, x2, y2 = box
        elif len(pts):
            cx, cy = pts.mean(0)
            sw = abs(kxy[5][0] - kxy[6][0]) if min(kc[5], kc[6]) >= 0.3 else (box[2] - box[0]) / 2
            s = max(sw * 0.75, np.ptp(pts[:, 0]) * 1.4, 40)
            x1, y1, x2, y2 = cx - s, cy - 1.3 * s, cx + s, cy + 1.1 * s
        else:
            x1, y1, x2, y2 = box[0], box[1], box[2], box[1] + (box[3] - box[1]) / 4
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        small = cv2.resize(img[y1:y2, x1:x2], (max(1, (x2 - x1) // 25), max(1, (y2 - y1) // 25)))
        img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return img


def empty_plan(w, h, n, r):
    """노트북 혼자 테스트: 내 자리(가장 넓은 사람) 크게 + 사람이 없는 곳에 작은 빈 자리 n개.
    빈 자리는 네 귀퉁이에 가까운 빈 공간부터 채움. 번호는 윗줄부터, 왼쪽부터."""
    global ME_IDX
    found = desks_from_result(r) if r is not None else []
    if not found:
        ME_IDX = None
        return []
    me = max(found, key=lambda d: d[2] - d[0])
    mw = me[2] - me[0]
    # 내 자리는 넉넉하게: 좌우로 ME_WIDEN 만큼 더 넓힘 (몸을 기울여도 자리 안에 있게)
    me = [max(0, int(me[0] - ME_WIDEN * mw)), me[1], min(w - 1, int(me[2] + ME_WIDEN * mw)), min(me[3], h - 2)]
    # 옆에 사람이 있으면 내 자리(영역 포함)가 그 사람 몸에 닿지 않게 그쪽만 줄임
    if r.boxes is not None:
        mcx = (me[0] + me[2]) / 2
        for bx in r.boxes.xyxy.cpu().numpy():
            if bx[0] <= mcx <= bx[2]:
                continue  # 나
            if bx[0] > mcx:
                me[2] = min(me[2], int(bx[0] - 0.12 * (me[2] - me[0])))
            elif bx[2] < mcx:
                me[0] = max(me[0], int(bx[2] + 0.12 * (me[2] - me[0])))
    blocked = [zone_from_desk(me, w, h)]
    if r.boxes is not None:  # 다른 사람 박스도 피함 (조금 넓혀서)
        for b in r.boxes.xyxy.cpu().numpy():
            bw, bh = b[2] - b[0], b[3] - b[1]
            blocked.append([b[0] - 0.05 * bw, b[1] - 0.05 * bh, b[2] + 0.05 * bw, b[3] + 0.05 * bh])

    def hit(z, q):
        return not (z[2] <= q[0] or q[2] <= z[0] or z[3] <= q[1] or q[3] <= z[1])

    dw, dh = w // 16, h // 22         # 빈 자리 책상 크기 (아주 작게: 1920x1080 기준 120x49)
    targets = [(0, 0), (w, 0), (0, h), (w, h), (w / 2, 0), (w / 2, h), (0, h / 2), (w, h / 2)]
    empties = []
    for tx, ty in targets:
        if len(empties) >= n:
            break
        best = None
        for y in range(int(dw * 1.1), h - dh, 12):          # 자리 영역이 화면 위로 넘치지 않게
            for x in range(int(dw * 0.1) + 2, w - dw - int(dw * 0.1) - 2, 12):
                d = [x, y, x + dw, y + dh]
                z = zone_from_desk(d, w, h)
                if any(hit(z, q) for q in blocked):
                    continue
                cx, cy = (z[0] + z[2]) / 2, (z[1] + z[3]) / 2
                dist = (cx - tx) ** 2 + (cy - ty) ** 2
                if best is None or dist < best[0]:
                    best = (dist, d, z)
        if best:
            empties.append(best[1])
            blocked.append(best[2])
    desks = sorted([me] + empties, key=lambda d: (d[1] > h / 2, d[0]))  # 윗줄 먼저, 왼쪽부터
    ME_IDX = desks.index(me)
    return desks


def grid_plan(w, h, grid, me_on, found, skip=()):
    """--grid (--me) 좌석 계산. found = 사람별 책상 추정값 (desks_from_result)"""
    global ME_IDX
    cols, rows = (int(v) for v in grid.lower().split("x"))
    desks = fill_desks([], cols * rows, w, h, cols=cols, rows=rows)
    ME_IDX = None
    if me_on and found:
        me = max(found, key=lambda d: d[2] - d[0])
        ME_IDX = cols * (rows - 1) + cols // 2
        desks[ME_IDX] = [me[0], me[1], me[2], min(me[3], h - 2)]
    if skip:  # 뺄 칸 (1부터, 격자 순서). 내 자리는 빼지 않음
        drop = {k - 1 for k in skip if ME_IDX is None or k - 1 != ME_IDX}
        me_desk = desks[ME_IDX] if ME_IDX is not None else None
        desks = [d for i, d in enumerate(desks) if i not in drop]
        if me_desk is not None:
            ME_IDX = desks.index(me_desk)
    return desks


def blur_others_from_result(img, r):
    """가장 넓은 사람(나)만 두고 다른 사람은 몸 전체 모자이크"""
    if r.boxes is None or len(r.boxes) < 2:
        return img
    boxes = r.boxes.xyxy.cpu().numpy()
    me = int(np.argmax(boxes[:, 2] - boxes[:, 0]))
    h, w = img.shape[:2]
    for i, b in enumerate(boxes):
        if i == me:
            continue
        x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        small = cv2.resize(img[y1:y2, x1:x2], (max(1, (x2 - x1) // 20), max(1, (y2 - y1) // 20)))
        img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return img


def draw(frame, desks):
    h, w = frame.shape[:2]
    img = frame.copy()
    for i, (d, z) in enumerate(zip(desks, zones_for(desks, w, h))):
        cv2.rectangle(img, (z[0], z[1]), (z[2], z[3]), (0, 200, 0), 2)
        cv2.rectangle(img, (d[0], d[1]), (d[2], d[3]), (255, 160, 0), 2)
        cv2.putText(img, f"S{i + 1}", (z[0] + 6, z[1] + 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 3)
    cv2.putText(img, f"drag: desk   u: undo   s/Enter: save   ({len(desks)} seats)", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="웹캠 번호, 영상 파일, 또는 사진 파일")
    ap.add_argument("--out", default="seats.json")
    ap.add_argument("--seating", default="seating.csv")
    ap.add_argument("--auto", action="store_true", help="AI로 자동 생성")
    ap.add_argument("--model", default="yolo11s-pose.pt")  # 12/10: n → s (손목·어깨를 더 잘 찾음, 약 2배 느림)
    ap.add_argument("--fill", type=int, default=0, help="자리가 이 수보다 적으면 가상 자리로 채움 (웹캠 테스트용)")
    ap.add_argument("--solo", type=int, default=0, help="노트북 혼자 테스트: 내 자리 크게 1개 + 옆에 빈 자리 N개")
    ap.add_argument("--grid", default="", help="화면을 칸으로 나눠 자리 생성. 예) 3x2 = 한 줄에 3명, 2줄")
    ap.add_argument("--me", action="store_true",
                    help="--grid 와 함께: 아랫줄 가운데 자리를 화면 속 내 위치에 맞춰 크게 (노트북 웹캠 테스트용)")
    ap.add_argument("--skip", default="", help="--grid 에서 뺄 칸 번호(1부터, 쉼표). 예) 2 = 윗줄 가운데 빼기")
    ap.add_argument("--empty", type=int, default=0,
                    help="노트북 혼자 테스트: 내 자리 크게 + 사람 없는 곳에 작은 빈 자리 N개 (자동 배치)")
    ap.add_argument("--live", action="store_true", help="웹캠 화면을 보면서 각도를 맞춘 뒤 Enter 로 그 화면 사용")
    ap.add_argument("--no-show", action="store_true", help="화면 없이 자동 생성만 (테스트용)")
    ap.add_argument("--no-blur", action="store_true", help="각도 맞추는 화면에서 다른 사람 모자이크 안 함")
    args = ap.parse_args()
    global BLUR_LIVE
    BLUR_LIVE = not args.no_blur
    skip = tuple(int(v) for v in args.skip.split(",") if v.strip())

    frame = grab_frame(args.source, live=args.live and args.source.isdigit(), model_path=args.model,
                       grid=args.grid, me_on=args.me, skip=skip, empty=args.empty)
    if frame is None:
        raise SystemExit("화면을 가져오지 못했어요. --source 를 확인하세요.")
    h, w = frame.shape[:2]

    desks = auto_desks(frame, args.model) if args.auto else []
    if args.auto:
        print(f"[자동] 앉은 사람 {len(desks)}명 → 자리 {len(desks)}개 생성")
    if args.empty:
        from ultralytics import YOLO
        desks = empty_plan(w, h, args.empty, YOLO(args.model)(frame, imgsz=1280, verbose=False)[0])
        if not desks:
            raise SystemExit("화면에서 사람을 찾지 못했어요. 카메라 앞에 앉아 주세요.")
        print(f"[내 자리] S{ME_IDX + 1} (크게) + 빈 자리 {len(desks) - 1}개 (사람 없는 곳, 작게)")
    elif args.solo:
        desks = solo_desks(auto_desks(frame, args.model), args.solo, w, h)
        print(f"[혼자 테스트] 내 자리 S1 + 빈 자리 {args.solo}개")
    elif args.grid:
        cols, rows = (int(v) for v in args.grid.lower().split("x"))
        found = auto_desks(frame, args.model) if args.me else []
        if args.me and not found:
            raise SystemExit("화면에서 사람을 찾지 못했어요. 카메라 앞에 앉아 주세요.")
        desks = grid_plan(w, h, args.grid, args.me, found, skip)
        if ME_IDX is not None:
            print(f"[내 자리] S{ME_IDX + 1} 을 내 위치에 맞춰 크게, 다른 자리는 겹치지 않게 자름")
        print(f"[격자] 한 줄에 {cols}명 x {rows}줄{' (' + str(len(skip)) + '칸 뺌)' if skip else ''} → 자리 {len(desks)}개")
    elif args.fill and len(desks) < args.fill:
        before = len(desks)
        desks = fill_desks(desks, args.fill, w, h)
        print(f"[채우기] 가상 자리 {len(desks) - before}개 추가 → 총 {len(desks)}개")

    if not args.no_show:
        state = {"start": None, "cur": None}

        def on_mouse(ev, x, y, flags, _):
            if ev == cv2.EVENT_LBUTTONDOWN:
                state["start"] = (x, y)
            elif ev == cv2.EVENT_MOUSEMOVE and state["start"]:
                state["cur"] = (x, y)
            elif ev == cv2.EVENT_LBUTTONUP and state["start"]:
                (x0, y0), (x1, y1) = state["start"], (x, y)
                if abs(x1 - x0) > 10 and abs(y1 - y0) > 10:
                    desks.append([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)])
                    print(f"[자리 추가] S{len(desks)}  책상 {desks[-1]}")
                state["start"] = state["cur"] = None

        win = "seat_setup"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, min(w, 1600), int(min(w, 1600) * h / w))
        cv2.setMouseCallback(win, on_mouse)
        while True:
            img = draw(frame, desks)
            if state["start"] and state["cur"]:
                cv2.rectangle(img, state["start"], state["cur"], (0, 255, 255), 2)
            cv2.imshow(win, img)
            k = cv2.waitKey(20) & 0xFF
            visible = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 1
            closed = state.get("shown", False) and not visible  # 한 번 보였다가 X 버튼으로 닫힘
            state["shown"] = state.get("shown", False) or visible
            if k == ord("u") and desks:
                desks.pop()
            elif k in (ord("s"), 13) or k == ord("q") or k == 27 or closed:
                # s / Enter / q / Esc / 창 닫기 → 그린 자리가 있으면 저장
                if not desks:
                    cv2.destroyAllWindows()
                    print("그린 자리가 없어서 저장하지 않고 종료했어요.")
                    return
                break
        cv2.destroyAllWindows()

    seats = [{"id": f"S{i + 1}", "desk": d, "zone": z} for i, (d, z) in enumerate(zip(desks, zones_for(desks, w, h)))]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"frame_size": [w, h], "seats": seats}, f, ensure_ascii=False, indent=2)
    shot = blur_faces(frame, args.model) if BLUR_LIVE else frame  # --no-blur 면 미리보기도 모자이크 안 함
    cv2.imwrite(os.path.splitext(args.out)[0] + "_preview.jpg", draw(shot, desks))
    print(f"[저장] {args.out}  (자리 {len(seats)}개)")

    # 배치도 틀: 이미 있으면 건드리지 않음
    if not os.path.exists(args.seating):
        with open(args.seating, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["seat_id", "exam_no", "name"])
            for s in seats:
                wr.writerow([s["id"], "", ""])
        print(f"[저장] {args.seating}  ← 수험번호를 채워 주세요")


if __name__ == "__main__":
    main()

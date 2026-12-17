"""
다인원(4~6명) 시험 감독 - 3번 담당 항목 실행 파일

칠판 위 정면 카메라 1대로 여러 명을 동시에 보면서 자리마다 판정합니다.
항목별 판정 규칙은 jh_rules/ 폴더에 있습니다.
  jh_rules/jh_absent.py        1) 자리비움 (0/1)
  jh_rules/jh_wrist_off.py     2) 손목 책상 위에 없음 (횟수)
  jh_rules/jh_touch_clothes.py 3) 옷(얼굴 밑) 만지기 (횟수) — 12/15 프로젝트에서 제외, 꺼 둠 (USE_TOUCH)

먼저 jh_seat_setup.py 로 seats.json(책상 영역)과 seating.csv(수험번호)를 만들어야 합니다.

실행 예
    python jh_exam_monitor.py                       # 웹캠 0번 실시간
    python jh_exam_monitor.py --source mock.mp4     # 녹화 영상 분석
조작
    q / Esc / 창 X : 종료 → 결과 화면 + results/ 폴더에 결과 저장
    (키가 안 먹으면 같은 폴더에 STOP 이라는 빈 파일을 만들어도 종료)
    s : 현재 화면 저장 (saved_frames/)
녹화
    감독 화면이 results/video_시간.mp4 로 저장됨 (끄려면 --no-record)
"""

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jh_rules import jh_absent, jh_common, jh_touch_clothes, jh_touch_ens, jh_touch_seq, jh_wrist_off  # noqa: E402
from jh_rules.jh_common import (Episode, MoveCounter, assign, behaviors, face_box, fmt, open_cam,  # noqa: E402
                                 person_list, zoom_refine)

PREDICT_EVERY = 2     # 몇 프레임마다 AI를 돌릴지 (속도 조절)
CLIP_PAD = 10         # 결과 영상 구간: 행동 앞뒤로 몇 초씩 (프론트 문서 기준)
REC_FPS = 10          # 웹캠 녹화 초당 장면 수
STOP_FILE = "STOP"    # 이 이름의 파일이 생기면 결과 저장 후 종료 (키가 안 먹을 때)

# 항목 목록: (키, 규칙 모듈, 기준 시간, 화면 표시 이름, 색)
ITEMS = [
    ("absent", jh_absent, jh_absent.ABSENT_SEC, "AWAY", (0, 0, 255)),
    ("touch", jh_touch_clothes, jh_touch_clothes.TOUCH_SEC, "TOUCH", (0, 255, 255)),
    ("wrist", jh_wrist_off, jh_wrist_off.WRIST_SEC, "UNDER DESK", (255, 0, 255)),
]
# 12/15: 옷 만지기는 프로젝트에서 제외 → 판정·화면 표시·결과에서 뺌. 코드·문서는 보관 (True 로 바꾸면 다시 켜짐)
#   제외 이유: 관절로는 턱 괴기와 구분이 안 되고, 새 환경 시험(Desktop/오후)에서 F1 0.22 (jh_docs/jh_3_touch_clothes.md)
USE_TOUCH = False
if not USE_TOUCH:
    ITEMS = [it for it in ITEMS if it[0] != "touch"]

# --strict: 놓치지 않게 모든 기준을 느슨하게 (오탐은 늘어남). 전부 임의값
STRICT = [
    (jh_absent, "ABSENT_SEC", 1.5),
    (jh_wrist_off, "WRIST_SEC", 1.0),
    (jh_touch_clothes, "TOUCH_SEC", 0.8),
    (jh_touch_clothes, "MOVE_PRESS_SEC", 0.1),
    (jh_touch_clothes, "MOVE_RELEASE_SEC", 1.0),
    (jh_touch_clothes, "SIDE", 0.3),
    (jh_touch_clothes, "CHEST", 1.0),
    (jh_touch_clothes, "WR_CONF", 0.3),
    (jh_common, "GAP_SEC", 0.5),
]


def apply_strict():
    global ITEMS
    for mod, name, v in STRICT:
        print(f"[엄격] {mod.__name__.split('.')[-1]}.{name}: {getattr(mod, name)} → {v}")
        setattr(mod, name, v)
    ITEMS = [(k, m, {"absent": jh_absent.ABSENT_SEC, "touch": jh_touch_clothes.TOUCH_SEC,
                     "wrist": jh_wrist_off.WRIST_SEC}[k], n, c) for k, m, _, n, c in ITEMS]


def load_seats(seats_path, seating_path):
    with open(seats_path, encoding="utf-8") as f:
        data = json.load(f)
    names = {}
    if os.path.exists(seating_path):
        with open(seating_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                names[row["seat_id"]] = (row.get("exam_no", "").strip(), row.get("name", "").strip())
    seats = []
    for s in data["seats"]:
        exam_no, name = names.get(s["id"], ("", ""))
        seats.append({**s, "exam_no": exam_no, "name": name,
                      "label": f"{s['id']}({exam_no})" if exam_no else s["id"]})
    return seats


SCAN_SEC = 5.0   # 시작할 때 자리를 훑는 시간 (팀 공통 cj-seat 기본값)


def desk_guess(p):
    """사람 1명 → 책상 영역 [x1, 윗면, x2,아래] (jh_seat_setup --auto 와 같은 방식: 손목 높이부터 사람 박스 아래까지)"""
    x1, y1, x2, y2 = p["box"]
    bh = y2 - y1
    wr = [p["kxy"][j][1] for j in (9, 10) if p["kc"][j] >= 0.5]
    top = min(wr) - 0.05 * bh if wr else y2 - bh / 3
    return [x1, top, x2, y2 + 0.05 * bh]


def scan_seats(read, model, args, fps, live, seating_path):
    """팀 공통 자리 인식(seats.py, cj-seat)으로 먼저 자리를 훑어 정함 → 그다음 행동 인식.
    번호는 팀 공통 규칙(D01 = 화면 아래 앞줄 왼쪽부터)이라 다른 팀원 기능과 같은 학생 = 같은 번호.
    내 판정에 필요한 책상 영역은 훑는 동안 사람 앞의 흰 책상 윗면을 사진에서 찾아 정함 (jh_desk_edge, 12/11).
    못 찾은 자리만 예전처럼 손목·몸 위치로 짐작.
    손목 판정용으로 훑는 동안의 평소 팔 자세(팔꿈치·손목 위치)도 자리마다 저장 (12/11)."""
    from seats import SeatMap, seat_point
    from jh_seat_setup import split_neighbors, zone_from_desk
    from jh_rules.jh_desk_edge import desk_mask, find_desk, learn_desk_color
    from jh_rules.jh_wrist_off import arm_pose

    sm = SeatMap(scan_sec=args.scan_sec, out_dir="results", prefix="jh")
    seen, i, t0 = [], 0, time.time()
    desk_color = None
    print(f"[자리] {args.scan_sec:.0f}초 동안 자리를 훑어요 (팀 공통 자리 인식). 모두 자리에 앉아 있어 주세요.")
    while True:
        frame = read()
        if frame is None:
            break
        t = time.time() - t0 if live else i / fps
        i += 1
        if not live and i % PREDICT_EVERY:
            continue
        people = person_list(model(frame, imgsz=args.imgsz, verbose=False)[0])
        if not getattr(args, "no_zoom", False):
            people = zoom_refine(model, frame, people)  # 12/13: 판정 때와 똑같이 확대해서 관절을 찾음 (안 하면 평소 자세를 잘못 배움)
        if desk_color is None:
            desk_color = learn_desk_color(frame, people)  # 12/12: 책상 색을 처음 장면에서 배움 (흰색 고정 X)
        mask = desk_mask(frame, desk_color)
        jh_wrist_off.PEOPLE = people
        seen.append([(seat_point(p["box"], p["kxy"], p["kc"]), desk_guess(p), find_desk(mask, p), arm_pose(p),
                      jh_wrist_off.shoulder_frame(p)) for p in people])
        sids = sm.update(frame, t, [(j, p["box"], p["kxy"], p["kc"]) for j, p in enumerate(people)])
        if not args.no_show:
            show = frame.copy()
            sm.draw_scanning(show, t, [(j, p["box"], p["kxy"], p["kc"]) for j, p in enumerate(people)])
            cv2.imshow("exam_monitor  (q: quit, s: save frame)", show)
            cv2.waitKey(1)
        if sids is not None or (not sm.scanning and sm.seats):
            break
    if not sm.seats:
        return None, None
    h, w = frame.shape[:2] if frame is not None else (1080, 1920)
    ids = list(sm.seats)
    desks, bases, desks_wr = [], [], []
    for sid in ids:
        sx, sy, ss = sm.seats[sid]
        mine = [(dg, de, ap, sh) for frame_pts in seen for pt, dg, de, ap, sh in frame_pts
                if pt is not None and np.hypot(pt[0] - sx, pt[1] - sy) <= 0.6 * max(ss, pt[2])]
        img = [de for _, de, _, _ in mine if de is not None]  # 12/11: 사진에서 찾은 흰 책상 윗면 우선
        # 옷 만지기 영역 아래 끝은 예전처럼 평소 손목 높이 기준 (사진 책상으로 바꾸면 오탐 37 → 102)
        desks_wr.append([int(v) for v in np.median(np.array([dg for dg, _, _, _ in mine]), axis=0)] if mine else None)
        if img:
            desks.append([int(v) for v in np.median(np.array(img), axis=0)])
        elif mine:  # 못 찾으면 예전 방식 (손목 높이로 짐작)
            desks.append([int(v) for v in np.median(np.array([dg for dg, _, _, _ in mine]), axis=0)])
        else:  # 거의 안 보였으면 어깨 위치로 대략
            desks.append([int(sx - ss / 2), int(sy + 0.6 * ss), int(sx + ss / 2), int(sy + 1.0 * ss)])
        # 12/14: 평소 팔 자세는 손을 책상 위에 올려 둔 장면에서만 배움
        #   (촬영 시작 박수처럼 손을 책상보다 위로 든 장면은 버림 → 박수 자세를 '평소'로 배워 생기던 손목 오탐)
        poses = [jh_wrist_off.desk_pose(ap, sh, desks[-1][1]) for _, _, ap, sh in mine]
        poses = [ap for ap in poses if ap is not None]
        bases.append(np.nanmedian(np.array(poses), axis=0).tolist() if poses else None)  # 12/11: 평소 팔 자세
    zones = split_neighbors(desks, [zone_from_desk(d, w, h) for d in desks])
    names = {}
    if os.path.exists(seating_path):
        with open(seating_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                names[row["seat_id"]] = (row.get("exam_no", "").strip(), row.get("name", "").strip())
    seats = []
    for sid, d, z, b, dw in zip(ids, desks, zones, bases, desks_wr):
        exam_no, name = names.get(sid, ("", ""))
        seats.append({"id": sid, "desk": d, "zone": z, "exam_no": exam_no, "name": name,
                      "label": f"{sid}({exam_no})" if exam_no else sid, "base": b, "desk_wr": dw or d,
                      "pt": [sm.seats[sid][0], sm.seats[sid][1], sm.seats[sid][2] / 1.5]})  # 12/12: 자리 어깨 위치·평소 어깨 너비
    return seats, sm


def others_boxes(r, conf=0.3):
    """가장 넓은(카메라에 가장 가까운) 사람 = 나, 나머지 사람 박스 목록"""
    if r.boxes is None or len(r.boxes) == 0:
        return []
    bs = [b for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) if c >= conf]
    if len(bs) <= 1:
        return []
    me = max(range(len(bs)), key=lambda i: bs[i][2] - bs[i][0])
    return [[int(v) for v in b] for i, b in enumerate(bs) if i != me]


def pixelate(img, b, block=20):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    small = cv2.resize(img[y1:y2, x1:x2], (max(1, (x2 - x1) // block), max(1, (y2 - y1) // block)))
    img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="웹캠 번호, 영상 파일, 또는 사진 파일")
    ap.add_argument("--seats", default=None,
                    help="좌석 파일 (jh_seat_setup.py 로 만든 seats.json). 안 주면 시작할 때 팀 공통 자리 인식으로 먼저 훑음")
    ap.add_argument("--scan-sec", type=float, default=SCAN_SEC, help="자리 훑는 시간(초)")
    ap.add_argument("--seating", default="seating.csv")
    ap.add_argument("--model", default="yolo11s-pose.pt")  # 12/10: n → s (손목·어깨를 더 잘 찾음, 약 2배 느림)
    ap.add_argument("--imgsz", type=int, default=1280, help="AI 입력 크기 (뒷줄이 작으면 크게)")
    ap.add_argument("--max-sec", type=float, default=0, help="이 시간(초) 뒤 자동 종료 (0 = 끄기 전까지)")
    ap.add_argument("--no-show", action="store_true", help="화면 없이 실행 (테스트용)")
    ap.add_argument("--blur-others", action="store_true",
                    help="노트북 혼자 테스트: 가장 가까운 사람(나)만 두고 다른 사람은 모자이크")
    ap.add_argument("--only-me", action="store_true",
                    help="노트북 혼자 테스트: 결과는 내 자리(가장 큰 책상)·나(가장 넓은 사람)만 (--blur-others 면 자동)")
    ap.add_argument("--strict", action="store_true", help="엄격 모드: 짧고 애매한 행동도 다 잡기 (오탐 늘어남)")
    ap.add_argument("--no-zoom", action="store_true", help="멀리 있는 사람 확대해서 다시 보기 끄기")
    ap.add_argument("--no-record", action="store_true", help="감독 화면 녹화 끄기")
    ap.add_argument("--dump", action="store_true",
                    help="장면마다 자리별 관절·옷 만지기 후보 손 사진을 results/dump_시간.pkl 로 저장 (학습·분석용)")
    args = ap.parse_args()
    if args.strict:
        apply_strict()

    from ultralytics import YOLO

    model = YOLO(args.model)

    # 입력: 사진이면 같은 장면을 반복 재생, 영상·웹캠은 그대로
    still = None
    if os.path.isfile(args.source) and args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        still = cv2.imread(args.source)
        fps = 10.0
    else:
        cap = open_cam(args.source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    live = args.source.isdigit()

    def read():
        if still is not None:
            return still.copy()
        ok, f = cap.read()
        return f if ok else None

    seatmap = None
    if args.seats:
        seats = load_seats(args.seats, args.seating)
    else:
        # 1) 자리 인식 먼저 (팀 공통 seats.py) → 2) 행동 인식
        seats, seatmap = scan_seats(read, model, args, 10.0 if still is not None else fps,
                                    live, args.seating)
        if not seats:
            print("[자리] 앉아 있는 사람을 찾지 못해서 끝냅니다.")
            return
        print("[자리] " + ", ".join(f"{s['id']} 책상 {s['desk']}" for s in seats))
        if still is None and not live:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 녹화 영상은 처음부터 다시 (훑은 부분도 판정)
    only_me = args.only_me or args.blur_others
    if only_me:
        # 모자이크한 다른 사람·빈 자리는 결과에서 빼고, 내 자리(가장 큰 책상)만 판정
        def desk_area(s):
            d = s["desk"]
            return (d[2] - d[0]) * (d[3] - d[1])
        seats = [max(seats, key=desk_area)]
        print(f"[나만 판정] 결과는 내 자리 {seats[0]['id']} 만 (모자이크한 사람·빈 자리는 제외)")
    log = []
    eps = {s["id"]: {key: Episode(s, mod.NAME, sec, log) for key, mod, sec, _, _ in ITEMS} for s in seats}
    tc = jh_touch_clothes
    # 옷 만지기: 닿을 때마다 1회, 잠깐 닿음 = 터치 / HOLD_SEC 이상 = 만짐
    delays = {s["id"]: jh_touch_seq.Delay() for s in seats}  # 12/13: 옷 만지기 0.6초 늦춰 판정
    moves = {} if not USE_TOUCH else {s["id"]: MoveCounter(s, tc.TAP_NAME, tc.MOVE_PRESS_SEC, tc.MOVE_RELEASE_SEC, log,
                                  long_sec=tc.HOLD_SEC, long_kind=tc.HOLD_NAME,
                                  release_miss=tc.MOVE_RELEASE_MISS) for s in seats}
    # 12/15: 옷 만지기를 평가 영상으로 학습한 두 모델 평균으로 판정 (jh_rules/jh_touch_ens.py). 모델이 없으면 예전 방식
    use_ens = USE_TOUCH and tc.MODE == "ens" and jh_touch_ens.ready()
    if use_ens:
        moves = {s["id"]: jh_touch_ens.Seat(s, log, tc.TAP_NAME, tc.HOLD_NAME) for s in seats}

    # 웹캠은 화면이 들어올 때마다 판정 (12/11: 두 장면마다 하니 판정 간격이 약 0.9초라 짧은 터치를 놓침)
    pred_every = 1 if live else PREDICT_EVERY

    win = "exam_monitor  (q: quit, s: save frame)"
    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 720)

    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    started_wall = time.time()
    started_str = time.strftime("%Y-%m-%d %H:%M:%S")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs("results", exist_ok=True)
    # 녹화: 화면에 보이는 그대로(블러, 자리 네모, 경고 포함) 저장. 웹캠은 실제 시간에 맞춰 REC_FPS로 기록
    writer, rec_fps, rec_next = None, (REC_FPS if live else fps), 0.0
    video_path = f"results/video_{stamp}.mp4"
    frame_idx, t = 0, 0.0
    dump = []  # --dump 용
    zones, sk, blur_boxes = {}, None, []
    while True:
        if still is not None:
            frame = still.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                break
        # 시간: 웹캠은 실제 시간, 영상·사진은 프레임 기준 시간 (분석 속도와 무관하게)
        t = time.time() - started_wall if live else frame_idx / fps
        if args.max_sec and t >= args.max_sec:
            break

        if frame_idx % pred_every == 0:
            r = model(frame, imgsz=args.imgsz, verbose=False)[0]
            sk = r.plot(boxes=False, labels=False)  # 관절 뼈대만 그림
            blur_boxes = others_boxes(r) if args.blur_others else []
            people = person_list(r)
            low_people = person_list(r, jh_common.ABSENT_CONF)  # 12/13: 자리비움 확인용 (확률 낮은 사람 포함)
            if not args.no_zoom:
                people = zoom_refine(model, frame, people)
            if only_me and people:
                people = [max(people, key=lambda q: q["box"][2] - q["box"][0])]  # 가장 넓은 사람 = 나
            if seatmap is not None:
                # 팀 공통 자리 인식으로 배정 (가장 가까운 자리, 한 자리에 한 명, 자리 밖 사람은 None)
                sids = seatmap.update(frame, t, [(j, p["box"], p["kxy"], p["kc"]) for j, p in enumerate(people)]) or {}
                assigned = {sid: people[j] for j, sid in sids.items() if sid}
                # 12/13: 앉아 있는 사람만 자리 주인으로 (지나가는 사람은 몸이 1.4~1.6배로 커 보임)
                assigned = jh_common.seated_fix(assigned, people, seatmap.seats)
            else:
                assigned = assign(people, seats)
            zones, faces = {}, {}
            jh_wrist_off.PEOPLE, jh_wrist_off.NOW = people, t  # 12/12: 앞사람 복귀 시각 계산용
            jh_touch_clothes.FRAME = frame  # 12/13: 옷 만지기 손 인식용
            if args.dump:
                jh_touch_clothes.TRACE = []
                dump.append((t, {sid: (None if p is None else {k: p[k] for k in ("box", "kxy", "kc")})
                                 for sid, p in ((s["id"], assigned.get(s["id"])) for s in seats)},
                             jh_touch_clothes.TRACE))
            for s in seats:
                p = assigned.get(s["id"])
                # 12/11: 앞사람에 팔이 많이 가린 장면은 옷 만지기는 판정 안 함, 손목은 팔꿈치만 봄 (12/13)
                hidden = p is not None and jh_common.occluded(p, people) > jh_common.OCC_MAX
                for key, mod, _, _, _ in ITEMS:
                    if hidden and key == "wrist":
                        # 12/13: 손목은 못 믿으니 팔꿈치만 봄. 내려가 있으면 '책상 밑', 올라와 있으면 '아님'
                        # (예전처럼 '이전 상태 유지'로 하면 한 번 켜진 뒤 가려진 동안 계속 켜져서 30초짜리 오탐이 생김)
                        eps[s["id"]][key].update(jh_wrist_off.judge_hidden(p, s), t)
                        continue
                    if key == "touch" and use_ens:
                        moves[s["id"]].push(t, p, hidden)
                        eps[s["id"]][key].update(moves[s["id"]].active, t)  # 화면 경고용
                        continue
                    if key == "touch":
                        # 12/13: 옷 만지기는 시간 흐름 모델이 뒤 0.6초까지 보고 판단 → 결과가 0.6초 늦게, 원래 시각으로 들어옴
                        # (가린 장면은 판정 안 함. 움직임 기록에는 넣음)
                        cands = [] if hidden else jh_touch_clothes.candidates(p, s)
                        for tv, v, skip in delays[s["id"]].push(t, p, cands, hidden):
                            if not skip:
                                eps[s["id"]][key].update(v, tv)
                                moves[s["id"]].update(v, tv)
                        continue
                    if (key == "absent" and p is None and seatmap is not None and s["id"] in seatmap.seats
                            and jh_common.someone_at_seat(low_people, seatmap.seats[s["id"]])):
                        eps[s["id"]][key].update(False, t)  # 12/13: 확률 낮게라도 자리에 사람이 있음 → 자리비움 아님
                        continue
                    v = mod.judge(p, s)
                    eps[s["id"]][key].update(v, t)
                if p is not None:
                    if USE_TOUCH:
                        zones[s["id"]] = jh_touch_clothes.zone(p, s)
                    faces[s["id"]] = face_box(p)

        show = sk.copy() if sk is not None else frame.copy()
        for b in blur_boxes:
            pixelate(show, b)
            pixelate(frame, b)  # s 로 저장하는 사진에도 남지 않게
        alerts = []
        for s in seats:
            e = eps[s["id"]]
            active = [(name, color, key) for key, _, _, name, color in ITEMS if e[key].active]
            c = active[0][1] if active else (0, 200, 0)
            z, d = s["zone"], s["desk"]
            cv2.rectangle(show, (z[0], z[1]), (z[2], z[3]), c, 4 if active else 2)
            cv2.rectangle(show, (d[0], d[1]), (d[2], d[3]), (255, 160, 0), 1)
            if zones.get(s["id"]) is not None:
                tz = [int(v) for v in zones[s["id"]]]
                cv2.rectangle(show, (tz[0], tz[1]), (tz[2], tz[3]), (0, 255, 255), 1)
            cv2.putText(show, s["label"], (z[0] + 6, z[1] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
            m = moves.get(s["id"])
            cnt = (f"A{e['absent'].count} T{m.count - m.long}/H{m.long} W{e['wrist'].count}" if m is not None
                   else f"A{e['absent'].count} W{e['wrist'].count}")
            cv2.putText(show, cnt,
                        (z[0] + 6, z[1] + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            fb = faces.get(s["id"])
            if fb is not None:  # 얼굴 테두리 (예비용: 관절로 계산). 감지되면 색이 바뀌고 위에 행동 이름
                cv2.rectangle(show, (fb[0], fb[1]), (fb[2], fb[3]), c, 4 if active else 2)
                tag = s["id"] + (" " + "/".join(n for n, _, _ in active) if active else "")
                cv2.putText(show, tag, (fb[0], max(20, fb[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
            for name, color, key in active:
                alerts.append((f"{s['label']} {name} {e[key].current(t):.0f}s", color))

        cv2.putText(show, fmt(t), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        for i, (msg, c) in enumerate(alerts[:6]):
            cv2.putText(show, msg, (20, 90 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 3)

        if not args.no_record:
            if writer is None:
                writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), rec_fps,
                                         (show.shape[1], show.shape[0]))
            if live:
                while rec_next <= t:  # 처리 속도가 느려도 영상 길이 = 실제 시간
                    writer.write(show)
                    rec_next += 1.0 / rec_fps
            else:
                writer.write(show)

        if not args.no_show:
            cv2.imshow(win, show)
            delay = 1 if (live or still is None) else int(1000 / fps)
            k = cv2.waitKey(delay) & 0xFF
            closed = frame_idx > 5 and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
            if k in (ord("q"), ord("Q"), 27) or closed or os.path.exists(STOP_FILE):
                break  # q / Esc / 창 X / STOP 파일 → 결과 저장 후 종료
            if k == ord("s"):
                os.makedirs("saved_frames", exist_ok=True)
                cv2.imwrite(f"saved_frames/{int(time.time())}.jpg", frame)
        frame_idx += 1

    if still is None:
        cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    # ===== 결과 정리 =====
    for s in seats:
        for e in eps[s["id"]].values():
            e.close(t)
        if s["id"] in moves:
            moves[s["id"]].close()

    def clock(mmss):
        """경과 시간(mm:ss) → 실제 시각 HH:MM:SS (웹캠일 때만, 영상은 빈칸)"""
        if not live:
            return ""
        m, sec_ = mmss.split(":")
        return time.strftime("%H:%M:%S", time.localtime(started_wall + int(m) * 60 + int(sec_)))

    def mmss(x):
        m, sec_ = x.split(":")
        return int(m) * 60 + int(sec_)

    dur = t
    log[:] = [r for r in log if r[2] != tc.NAME]  # 옷 만지기는 터치/만짐 기록만 남김 (덩어리 기록은 화면 경고용)
    summary = []
    for s in seats:
        e = eps[s["id"]]
        summary.append({
            "seat_id": s["id"], "exam_no": s["exam_no"], "name": s["name"],
            "absent": 1 if e["absent"].count > 0 else 0,
            "absent_count": e["absent"].count, "absent_sec": round(e["absent"].total, 1),
            "wrist_off_count": e["wrist"].count, "wrist_off_sec": round(e["wrist"].total, 1),
            "behaviors": behaviors([{"event": r[2], "start": r[3], "end": r[4], "sec": r[5],
                                     "clock_start": clock(r[3]), "clock_end": clock(r[4])}
                                    for r in log if r[0] == s["id"]]),
        })
        if USE_TOUCH:
            m = moves[s["id"]]
            summary[-1].update({"touch_count": m.count,  # 옷 만지기 전체 = 터치 + 만짐
                                "touch_tap": m.count - m.long, "touch_hold": m.long})

    with open(f"results/summary_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump({"start": started_str, "duration_sec": round(t, 1), "source": args.source,
                   "seats": summary}, f, ensure_ascii=False, indent=2)
    with open(f"results/events_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        # 영상 구간 위치: 녹화 파일 이름 + 행동 시작 10초 전 ~ 끝 10초 후 (프론트 결과 리포트 재생용)
        vname = os.path.basename(video_path) if writer is not None else ""
        wr.writerow(["seat_id", "exam_no", "event", "start", "end", "sec", "clock_start", "clock_end",
                     "video", "clip_start", "clip_end"])
        wr.writerows([row + [clock(row[3]), clock(row[4]), vname,
                             fmt(max(0, mmss(row[3]) - CLIP_PAD)), fmt(min(dur, mmss(row[4]) + CLIP_PAD))]
                      for row in log])

    if args.dump:
        import pickle
        with open(f"results/dump_{stamp}.pkl", "wb") as f:
            pickle.dump({"source": args.source, "fps": fps, "seats": [s["id"] for s in seats], "frames": dump}, f)
        print(f"기록: results/dump_{stamp}.pkl")

    print("\n================ 결과 ================")
    print(f"시작 {started_str}, 길이 {fmt(t)}")
    print("자리   수험번호      자리비움(0/1)  손목 책상 밑" + ("  옷 만지기 (터치 · 만짐)" if USE_TOUCH else ""))
    for r in summary:
        print(f"{r['seat_id']:<6}{r['exam_no'] or '-':<12}"
              f"{r['absent']} ({r['absent_sec']:.0f}s)      "
              f"{r['wrist_off_count']}회 ({r['wrist_off_sec']:.0f}s)    "
              + (f"{r['touch_count']}회 (터치 {r['touch_tap']} · 만짐 {r['touch_hold']})" if USE_TOUCH else ""))
    print(f"저장: results/summary_{stamp}.json, results/events_{stamp}.csv")
    if writer is not None:
        print(f"녹화: {video_path}")

    if not args.no_show:
        import jh_show_result  # 한국어 결과 창 (저장된 파일로 그림)

        jh_show_result.show(stamp)

if __name__ == "__main__":
    main()

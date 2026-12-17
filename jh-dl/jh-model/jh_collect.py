"""학습용 녹화: 화면 안내대로 행동하면 '정답(어떤 행동인지)'이 자동으로 같이 저장됨.

    python jh_collect.py --set touch     # 2번 옷 만지기 (목, 어깨, 팔, 상반신), 3회차
    python jh_collect.py --set desk      # 3번 책상 밑 손, 배꼽 아래 (높은 각도)
    python jh_collect.py --rounds 2      # 회차 수
    python jh_collect.py --source 영상.mp4 --no-wait   # 도구 시험용

조작키
    Enter : (시작 화면에서) 각도 맞춘 뒤 시작
    Space : 잠깐 멈춤 / 계속
    r     : 방금 행동 다시 (방금 것은 정답에서 빼고 다시 안내)
    n     : 이번 행동 건너뛰기
    q     : 끝내기 (지금까지 것은 저장됨)

저장 (results/collect/, GitHub 에 안 올라감)
    collect_<시각>.mp4  : 선·글자 없는 원본 영상
    collect_<시각>.npz  : 장면마다 관절 17개 위치·확실도, 사람 네모, 정답 번호, 시간
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jh_rules.jh_common import open_cam, person_list, zoom_refine  # noqa: E402

# 정답 번호 (학습할 때 이 번호로 나눔)
LABELS = {
    -1: "준비 (학습에 안 씀)",
    0: "평소 (필기·가만히)",
    1: "목 만지기",
    2: "어깨 주변 만지기",
    3: "팔 만지기",
    4: "상반신 만지기 (배꼽 위)",
    5: "배꼽 아래 만지기",
    6: "책상 밑에 손 (꼼지락)",
    7: "턱 괴기 (아님)",
    8: "머리·귀 만지기 (아님)",
}

# 한 회차 순서: (정답 번호, 화면 안내). 2번(옷 만지기)과 3번(책상 밑)은 각도가 달라서 따로 녹화
SETS = {
    "touch": [  # 2번 옷(얼굴 밑) 만지기: 목 → 어깨 주변 → 팔 → 상반신(배꼽 위)
        (1, "오른손으로 목 만지기"),
        (1, "왼손으로 목 만지기"),
        (2, "오른손으로 왼쪽 어깨 주변 만지기"),
        (2, "왼손으로 오른쪽 어깨 주변 만지기"),
        (3, "오른손으로 왼팔 만지기"),
        (3, "왼손으로 오른팔 만지기"),
        (4, "오른손으로 가슴·배(배꼽 위) 만지기"),
        (4, "양손으로 가슴·배(배꼽 위) 만지기"),
        (7, "턱 괴기 (아님)"),
        (8, "머리 긁기 / 귀 만지기 (아님)"),
    ],
    "desk": [  # 3번 손목 책상 위에 없음 (높은 각도): 배꼽 아래, 책상 밑 손
        (5, "오른손으로 배꼽 아래 만지기"),
        (5, "양손으로 배꼽 아래 만지기"),
        (6, "양손을 책상 밑에 두고 꼼지락"),
        (6, "오른손만 책상 밑에 두고 꼼지락"),
        (6, "왼손만 책상 밑에 두고 꼼지락"),
        (0, "책상 위에서 손 꼼지락 (아님)"),
        (7, "턱 괴기 (아님)"),
    ],
}
SETS["all"] = SETS["touch"] + SETS["desk"]
STYLE = ["천천히 계속 만지기", "톡톡 여러 번", "자연스럽게 (내 습관대로)"]

READY_SEC, ACT_SEC, REST_SEC = 2.0, 4.0, 4.0
REC_FPS = 10
FONT = "C:/Windows/Fonts/malgunbd.ttf"


def plan(rounds, which):
    steps = []
    for r in range(rounds):
        for lab, msg in SETS[which]:
            steps.append((r, lab, msg, STYLE[r % len(STYLE)]))
    return steps


def put_text(img, lines, font):
    """한국어 글자를 위쪽에 크게 (반투명 검은 띠 위)"""
    h = 20 + 52 * len(lines)
    over = img.copy()
    cv2.rectangle(over, (0, 0), (img.shape[1], h), (0, 0, 0), -1)
    img = cv2.addWeighted(over, 0.55, img, 0.45, 0)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for i, (txt, color) in enumerate(lines):
        d.text((20, 12 + 52 * i), txt, font=font, fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--set", default="all", choices=["touch", "desk", "all"],
                    help="touch: 2번 옷 만지기 / desk: 3번 책상 밑 (각도 다름) / all: 둘 다")
    ap.add_argument("--model", default="yolo11s-pose.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--no-wait", action="store_true", help="시작 화면 없이 바로 (시험용)")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    font = ImageFont.truetype(FONT, 40)

    live = args.source.isdigit()
    cap = open_cam(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    win = "collect  (Enter start, Space pause, r redo, n skip, q quit)"
    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 720)

    # 시작 화면: 각도 맞추기
    if live and not args.no_wait and not args.no_show:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            show = put_text(frame, [("각도를 맞추고 Enter 를 누르면 시작해요", (255, 255, 255)),
                                    ("상반신과 책상, 책상 밑이 다 보이게 (높은 곳에서)", (200, 200, 200))], font)
            cv2.imshow(win, show)
            k = cv2.waitKey(1) & 0xFF
            if k in (13, 10):
                break
            if k == ord("q"):
                return

    os.makedirs("results/collect", exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = f"results/collect/collect_{args.set}_{stamp}"
    writer = None
    rec_next = 0.0

    steps = plan(args.rounds, args.set)
    si, phase, phase_start = 0, "ready", 0.0
    paused, pause_at, paused_total = False, 0.0, 0.0
    started = time.time()
    rows = {"vt": [], "t": [], "label": [], "step": [], "round": [], "kxy": [], "kc": [], "box": []}
    frame_idx = 0

    def drop_step(i):
        for j, s in enumerate(rows["step"]):
            if s == i:
                rows["label"][j] = -1

    while si < len(steps):
        ok, frame = cap.read()
        if not ok:
            break
        fsize = (frame.shape[1], frame.shape[0])
        now = (time.time() - started) if live else frame_idx / fps
        frame_idx += 1

        # 원본 녹화 (선·글자 없이)
        if writer is None:
            writer = cv2.VideoWriter(base + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                     REC_FPS if live else fps, (frame.shape[1], frame.shape[0]))
        if live:
            while rec_next <= now:
                writer.write(frame)
                rec_next += 1.0 / REC_FPS
        else:
            writer.write(frame)

        t = now - paused_total
        rnd, lab, msg, style = steps[si]
        if not paused:
            el = t - phase_start
            if phase == "ready" and el >= READY_SEC:
                phase, phase_start = "act", t
            elif phase == "act" and el >= ACT_SEC:
                phase, phase_start = "rest", t
            elif phase == "rest" and el >= REST_SEC:
                si, phase, phase_start = si + 1, "ready", t
                if si >= len(steps):
                    break
                rnd, lab, msg, style = steps[si]

        cur = {"ready": -1, "act": lab, "rest": 0}[phase] if not paused else -1

        r = model(frame, imgsz=args.imgsz, verbose=False)[0]
        people = zoom_refine(model, frame, person_list(r))
        me = max(people, key=lambda p: p["box"][2] - p["box"][0]) if people else None
        rows["t"].append(t)
        rows["vt"].append(now)  # 영상 시간 (멈춘 시간 포함)
        rows["label"].append(cur)
        rows["step"].append(si)
        rows["round"].append(rnd)
        if me is None:
            rows["kxy"].append(np.full((17, 2), np.nan, np.float32))
            rows["kc"].append(np.zeros(17, np.float32))
            rows["box"].append(np.full(4, np.nan, np.float32))
        else:
            rows["kxy"].append(np.asarray(me["kxy"], np.float32))
            rows["kc"].append(np.asarray(me["kc"], np.float32))
            rows["box"].append(np.asarray(me["box"], np.float32))

        if not args.no_show:
            show = r.plot(boxes=False, labels=False) if me is not None else frame.copy()
            left = {"ready": READY_SEC, "act": ACT_SEC, "rest": REST_SEC}[phase] - (t - phase_start)
            if paused:
                head = ("멈춤 (Space 로 계속)", (255, 200, 0))
            elif phase == "ready":
                head = (f"준비: {msg}", (255, 255, 255))
            elif phase == "act":
                head = (f"지금! {msg}  ({style})", (255, 80, 80))
            else:
                head = ("손을 책상 위에 두고 필기하는 척", (120, 255, 120))
            show = put_text(show, [head, (f"{rnd + 1}회차  {si + 1}/{len(steps)}   {max(0, left):.0f}초"
                                          + ("" if me is not None else "   ⚠ 사람이 안 보여요"), (220, 220, 220))], font)
            cv2.imshow(win, show)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord(" "):
                if paused:
                    paused_total += now - pause_at
                    paused = False
                    phase, phase_start = "ready", now - paused_total
                else:
                    paused, pause_at = True, now
            elif k == ord("r"):
                back = si if phase != "ready" else max(0, si - 1)
                drop_step(back)
                si, phase, phase_start = back, "ready", t
            elif k == ord("n"):
                drop_step(si)
                si, phase, phase_start = si + 1, "ready", t

    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()
    if not rows["t"]:
        print("저장할 게 없어요")
        return
    np.savez_compressed(
        base + ".npz",
        t=np.array(rows["t"], np.float32), vt=np.array(rows["vt"], np.float32), label=np.array(rows["label"], np.int16),
        step=np.array(rows["step"], np.int16), round=np.array(rows["round"], np.int16),
        kxy=np.stack(rows["kxy"]), kc=np.stack(rows["kc"]), box=np.stack(rows["box"]),
        frame_size=np.array(fsize), steps=np.array([s[2] for s in steps]))
    lab = np.array(rows["label"])
    print(f"저장: {base}.mp4, {base}.npz  (장면 {len(lab)}개)")
    for k, v in LABELS.items():
        n = int((lab == k).sum())
        if n:
            print(f"  {k:>2} {v:<22} {n}장면")


if __name__ == "__main__":
    main()

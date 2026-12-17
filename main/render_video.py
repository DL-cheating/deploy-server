"""통합 결과 확인용 영상: outputs/<이름>_combined.csv 의 행동을 원본 영상 위에 그려 outputs/<이름>_view.mp4 로 저장

예) python render_video.py --name 부정행위5인            (run_video.py 를 먼저 실행)
    python render_video.py --name 부정행위5인 --from 60 --to 180 --scale 0.5

- 사람 박스 + 자리 번호 (cj), 그 순간 잡힌 행동을 박스 위에 표시 (행동 끝난 뒤 1초 더 보여줌)
- 왼쪽 위: 영상 시각 / 오른쪽: 지금까지 기록 수
- 개인정보: 결과 영상은 outputs/ 에만 저장 (올리지 말 것)
"""
import argparse
import csv
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

paths.add_paths()

COLOR = {"ear_touch": (0, 0, 255), "tilt": (0, 165, 255), "glasses_on": (255, 0, 255),
         "glasses_off": (255, 0, 255), "writing": (0, 200, 0), "writing_after_end": (0, 255, 255),
         "absent": (128, 128, 255), "wrist_under_desk": (255, 255, 0),
         "note": (0, 128, 255), "passing": (203, 192, 255), "looking_around": (255, 128, 0), "phone_use": (0, 0, 180),
         "posture_suspect": (0, 0, 120)}
SHORT = {"ear_touch": "EAR", "tilt": "TILT", "glasses_on": "GLASSES ON", "glasses_off": "GLASSES OFF",
         "writing": "WRITING", "writing_after_end": "WRITING AFTER END",
         "absent": "ABSENT", "wrist_under_desk": "WRIST UNDER DESK",
         "note": "NOTE", "passing": "PASSING", "looking_around": "LOOKING AROUND", "phone_use": "PHONE",
         "posture_suspect": "HAND DOWN+BOW"}
HOLD = 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="", help="cj-eval/answers 의 영상 이름")
    ap.add_argument("--video", default="", help="답지 없는 영상 파일 (run_video.py --video 로 먼저 실행)")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--from", dest="t0", type=float, default=0)
    ap.add_argument("--to", dest="t1", type=float, default=0)
    ap.add_argument("--scale", type=float, default=0.5, help="저장 크기 배율")
    ap.add_argument("--suffix", default="", help="outputs/<이름>_combined<suffix>.csv 를 그려 <이름>_view<suffix>.mp4 로 저장")
    ap.add_argument("--no-writing", action="store_true", help="필기는 표시하지 않음 (화면이 복잡할 때)")
    args = ap.parse_args()

    import run_eval as R
    if args.video:
        video = Path(args.video).resolve()
        name, ans, stride = video.stem, None, args.stride
    else:
        item = next((x for x in R.VIDEOS + R.TEST_VIDEOS + R.NORMAL_VIDEOS if x[0] == args.name), None)
        if item is None:
            sys.exit(f"답지에 '{args.name}' 없음")
        name, video, ans, feats, stride = item
    data = R.load_data(name, video, stride, ans)
    cj_frames = {i: rows for i, t, rows in data["frames"]}

    rows_csv = list(csv.DictReader(open(paths.OUTPUTS / f"{name}_combined{args.suffix}.csv", encoding="utf-8-sig")))
    evs = [(r["seat_id"], r["behavior"], float(r["start_sec"]), float(r["end_sec"]), r["detail"]) for r in rows_csv
           if not (args.no_writing and r["behavior"] == "writing")]

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w, h = int(W * args.scale), int(H * args.scale)
    tmp = Path(tempfile.gettempdir()) / f"render_{abs(hash(name))}.mp4"      # 한글 경로 VideoWriter 실패 회피
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if args.t0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.t0 * fps))
    i = int(args.t0 * fps) - 1
    rows = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        t = i / fps
        if args.t1 and t > args.t1:
            break
        rows = cj_frames.get(i, rows)
        active = {}
        for sid, b, s, e, d in evs:
            if s <= t <= e + HOLD:
                active.setdefault(sid, []).append((b, d))
        for sid, pid, box, kp, cf in rows:
            if sid is None:
                continue
            x1, y1, x2, y2 = map(int, box)
            acts = sorted(active.get(sid, []), key=lambda a: list(SHORT).index(a[0]))   # 필기는 마지막
            col = COLOR[acts[0][0]] if acts else (200, 200, 200)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 4 if acts else 2)
            cv2.putText(frame, sid, (x1 + 4, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 0), 3, cv2.LINE_AA)
            for k, (b, d) in enumerate(acts):
                txt = SHORT[b] + (" " + d.split(" (")[0] if b in ("ear_touch", "tilt") else "")
                y = max(40, y1 - 15 - 45 * k)
                cv2.putText(frame, txt, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 7, cv2.LINE_AA)
                cv2.putText(frame, txt, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, COLOR[b], 3, cv2.LINE_AA)
        # 자리 못 맞춘 기록은 화면 아래에
        nos = [b for b, d in active.get("", [])]
        if nos:
            cv2.putText(frame, "no seat: " + ", ".join(SHORT[b] for b in nos), (20, H - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
        mm, ss = divmod(t, 60)
        cv2.putText(frame, f"{int(mm)}:{ss:04.1f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4,
                    cv2.LINE_AA)
        done = Counter(b for sid, b, s, e, d in evs if s <= t)
        panel = frame[80:80 + 45 * len(SHORT) + 15, 10:400]
        panel[:] = (panel * 0.35).astype(panel.dtype)          # 왼쪽 위 어두운 칸에 누적 기록 수
        for k, b in enumerate(SHORT):
            cv2.putText(frame, f"{SHORT[b]} {done[b]}", (20, 120 + 45 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        COLOR[b], 3, cv2.LINE_AA)
        out.write(cv2.resize(frame, (w, h)))
    out.release()
    dst = paths.OUTPUTS / f"{name}_view{args.suffix}.mp4"
    shutil.move(str(tmp), str(dst))
    print(f"[영상] {dst}")


if __name__ == "__main__":
    main()

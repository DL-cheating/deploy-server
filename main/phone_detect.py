"""휴대폰 물체 검출 (12/17 사용자 요청: 휴대폰은 '진짜 휴대폰이 보이거나' 손 내리고 깊게 숙였을 때만).

1초마다 cj 가 자리를 매긴 학생 박스(옆 10%·아래 25% 넓힘)를 잘라 YOLO11n(COCO 'cell phone')으로 휴대폰을 찾는다.
결과는 main/cache/phone/<영상>.pkl 에 {시각: [(자리, 확률, 박스), ...]} 로 저장 (확률 0.10 이상 모두 → 기준은 나중에 정함).
사용: python phone_detect.py <영상 이름> [...]
"""
import adapters.threads  # noqa: F401  (다른 import 보다 먼저: CPU 코어 다 쓰기)
import pickle
import sys
import time

import cv2

import paths

paths.add_paths()
import run_eval as R  # noqa: E402
import run_video as RV  # noqa: E402
from ultralytics import YOLO  # noqa: E402

PHONE = 67                      # COCO cell phone
EVERY = 1.0                     # 초마다
MODEL = paths.MAIN / "models" / "yolo11n.pt"


def crops(frame, rows):
    H, W = frame.shape[:2]
    out = []
    for sid, pid, b, kp, cf in rows:
        if sid is None:
            continue
        x1, y1, x2, y2 = b[:4]
        w, h = x2 - x1, y2 - y1
        X1, Y1 = max(0, int(x1 - 0.1 * w)), max(0, int(y1))
        X2, Y2 = min(W, int(x2 + 0.1 * w)), min(H, int(y2 + 0.25 * h))
        if X2 - X1 > 20 and Y2 - Y1 > 20:
            out.append((sid, (X1, Y1), frame[Y1:Y2, X1:X2]))
    return out


def run(name, model):
    class A:
        pass
    A.name, A.video, A.stride = name, "", 3
    nm, video, stride, ans = RV.find_video(A)
    data = R.load_data(nm, video, stride, ans)
    frames = {i: rows for i, t, rows in data["frames"]}
    start = data.get("start", 0.0)
    out_file = paths.MAIN / "cache" / "phone" / f"{name}.pkl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    res, nxt, i, t0, last = {}, start, -1, time.time(), None
    while cap.grab():
        i += 1
        if i in frames:
            last = frames[i]
        t = i / fps
        if t < nxt or last is None:
            continue
        nxt += EVERY
        frame = cap.retrieve()[1]
        cs = crops(frame, last)
        dets = []
        if cs:
            for (sid, (ox, oy), _), r in zip(cs, model.predict([c for _, _, c in cs], imgsz=640, classes=[PHONE],
                                                                conf=0.10, verbose=False)):
                for bx, cf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                    dets.append((sid, round(cf, 3), (bx[0] + ox, bx[1] + oy, bx[2] + ox, bx[3] + oy)))
        res[round(t, 2)] = dets
        if len(res) % 60 == 0:
            print(f"  {name} {t:.0f}초 (경과 {time.time() - t0:.0f}초)", flush=True)
    cap.release()
    pickle.dump(res, open(out_file, "wb"))
    n = sum(1 for v in res.values() for d in v if d[1] >= 0.25)
    print(f"[휴대폰 검출] {name}: {len(res)}장, 확률 0.25 이상 {n}개 → {out_file.name} ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    m = YOLO(str(MODEL))
    for nm in sys.argv[1:]:
        run(nm, m)

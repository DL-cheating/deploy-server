"""
정상 시험 영상(부정행위 없음)에서 옷 만지기 '아님' 학습 예시 뽑기 (12/14)

    python jh_extract_normal.py <영상> [<영상> ...]
    python jh_extract_normal.py <영상> --from 0:23 --to 3:18    이 구간만 씀 (나머지 무시)
      → results/collect/normal_<영상이름>.npz  (jh_train_touch.py 가 '아님'으로 같이 학습)

영상 속 모든 사람을 따라가면서, 손목이 가슴 영역에 들어온 장면(필기·책 넘기기·물 마시기 등)을
  0.5초마다 하나씩 골라 손 사진(96×96)과 시간 흐름 창(앞 1.2초 ~ 뒤 0.6초 관절)을 저장.
  실제 시험장 각도·조명에서 '옷 만지기처럼 보이지만 아닌 손'을 모델에 가르치려는 것.
주의: 영상 전체가 정상 행동이어야 함 (옷 만지기가 섞이면 그 장면도 '아님'으로 배움).
"""

import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from jh_rules import jh_touch_clothes as tc  # noqa: E402
from jh_rules import jh_touch_cls as cls  # noqa: E402
from jh_rules import jh_touch_seq as seq  # noqa: E402
from jh_rules.jh_common import person_list, zoom_refine  # noqa: E402

STEP = 2        # 몇 장면마다 볼지 (30fps → 15장면/초)
EVERY = 0.5     # 같은 사람·같은 손은 이 초마다 하나만 (비슷한 장면 반복 방지)
MIN_LEN = 60    # 이 장면 수보다 짧게 보인 사람(지나가는 사람 등)은 뺌


class Tracker:
    """사람마다 번호 붙이기 (가장 가까운 어깨 가운데끼리 잇기, 앉아 있는 영상용)"""

    def __init__(self):
        self.last = {}   # 번호 → (어깨 가운데, 어깨 너비)
        self.nid = 0

    def __call__(self, ps):
        ids, used = [], set()
        for p in ps:
            k = p["kxy"]
            c = (k[5] + k[6]) / 2
            sw = max(abs(k[5][0] - k[6][0]), 1.0)
            best, bd = None, 1e9
            for i, (lc, lsw) in self.last.items():
                d = np.hypot(*(c - lc)) / lsw
                if i not in used and d < 1.0 and d < bd:
                    best, bd = i, d
            if best is None:
                best = self.nid
                self.nid += 1
            used.add(best)
            self.last[best] = (c, sw)
            ids.append(best)
        return ids


def main(v, t0=0.0, t1=None):
    from ultralytics import YOLO
    model = YOLO(os.path.join(HERE, "yolo11s-pose.pt"))
    cap = cv2.VideoCapture(v)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tr = Tracker()
    series, crops, meta, lastt = {}, [], [], {}
    fi = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if t1 is not None and fi / fps > t1:
            break
        if fi % STEP == 0 and fi / fps >= t0:
            t = fi / fps
            ps = zoom_refine(model, f, person_list(model(f, imgsz=1280, verbose=False)[0]))
            ps = [{"box": p["box"], "kxy": p["kxy"], "kc": p["kc"]} for p in ps if min(p["kc"][5], p["kc"][6]) >= 0.5]
            for p, i in zip(ps, tr(ps)):
                series.setdefault(i, []).append((t, p))
                for j in (9, 10):
                    if not tc.wrist_in(p, None, j) or t - lastt.get((i, j), -9) < EVERY:
                        continue
                    c = cls.crop(f, p, j)
                    if c is not None:
                        lastt[(i, j)] = t
                        crops.append(c)
                        meta.append((t, i, j))
            if int(t) % 20 == 0 and fi % int(fps) == 0:
                print(f"  {t:.0f}초", flush=True)
        fi += 1
    keep = {i for i, s_ in series.items() if len(s_) >= MIN_LEN}
    sel = [n for n, (_, i, _) in enumerate(meta) if i in keep]
    crops = [crops[n] for n in sel]
    meta = [meta[n] for n in sel]
    wins = [seq.window(series[i], t, j) for t, i, j in meta]
    name = os.path.splitext(os.path.basename(v))[0]
    out = os.path.join(HERE, "results", "collect", f"normal_{name}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, crops=np.array(crops, np.uint8), wins=np.array(wins, np.float32), meta=np.array(meta))
    print(f"{name}: 사람 {len(keep)}명, '아님' 예시 {len(crops)}개 → {out}")


def sec(s):
    p = [float(x) for x in s.split(":")]
    return p[0] * 60 + p[1] if len(p) == 2 else p[0]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--from", dest="t0", default="0")
    ap.add_argument("--to", dest="t1", default=None)
    a = ap.parse_args()
    for v in a.videos:
        main(v, sec(a.t0), sec(a.t1) if a.t1 else None)

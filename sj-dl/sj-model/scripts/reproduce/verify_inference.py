"""저장된 예측값(logits)을 현재 폴더 구조 · 환경에서 다시 계산해 비교한다. 기존 파일은 덮어쓰지 않는다.

    ../.venv/bin/python scripts/reproduce/verify_inference.py          # final_v3 · final_v4 구성 모델, 3 · 4라운드 크롭 1,353장
"""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
from project_paths import R  # noqa: E402
from common_v3 import ALL_CLASSES, Member, combine_logits  # noqa: E402
from eval_v3 import read_index  # noqa: E402

SET = "evr34v7"
rows = read_index(SET)
new, ok = {}, True
for d in ("E02b_c_384", "E02b_v_384", "E08_c_384_all", "E08_v_384_all"):
    m, out = Member(f"models/v3/{d}/best.pt"), []
    for i in range(0, len(rows), 32):
        out.append(m.logits([(Image.open(R(r["path"])).convert("RGB"), tuple(int(r[k]) for k in ("x0", "y0", "x1", "y1")) + (1,)) for r in rows[i:i + 32]]))
    a, b = np.concatenate(out), np.load(R(f"models/v3/{d}/{SET}_logits.npy"))
    new[d] = a
    same = int((a.argmax(1) == b.argmax(1)).sum())
    ok &= same == len(b)
    print(f"{d:16s} n={len(b)} 최대 logit 차이 {np.abs(a - b).max():.2e}  같은 판정 {same}/{len(b)}", flush=True)

y = np.array([r["label"] for r in rows])
for key, c, v in (("final_v3", "E02b_c_384", "E02b_v_384"), ("final_v4", "E08_c_384_all", "E08_v_384_all")):
    spec = next(s for s in json.load(open(R("src/inference/models.json"), encoding="utf-8")) if s["key"] == key)
    w = [m["w"] for m in spec["members"]]
    p = combine_logits([new[c], new[v]], "soft", w).argmax(1)
    print(key, "정상 오탐", f"{(p[y == 'normal'] != 0).mean():.3f}", "탐지", f"{(p[y != 'normal'] != 0).mean():.3f}",
          {k: f"{int((p[y == k] == i).sum())}/{int((y == k).sum())}" for i, k in enumerate(ALL_CLASSES)})
print("통과" if ok else "판정이 달라진 이미지가 있음")
sys.exit(not ok)

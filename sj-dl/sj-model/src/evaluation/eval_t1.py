"""T1 추가 촬영본 크롭(sj-data/v3_cache/t1_index.csv)에 대한 평가.

    ../.venv/bin/python src/evaluation/eval_t1.py                  # final_v3 · final_v4 (T1 을 학습에 쓰지 않은 모델 = 새 인물 · 새 영상 기준선)
    ../.venv/bin/python src/evaluation/eval_t1.py E09_c E09_v      # 지정한 c. · v. 쌍 (+ 클래스별 가중 앙상블)
결과: models/v3/t1_eval/<이름>.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
os.chdir(ROOT)
from common_v3 import ALL_CLASSES, combine_logits  # noqa: E402
from eval_v3 import V3, infer, load_set, metrics, read_index  # noqa: E402
from analyze_v3 import class_weights  # noqa: E402

IDX = os.environ.get("T1_INDEX", "t1")   # t1 = 최초 라벨, t1v2 = 사용자 정답으로 고친 라벨
OUT = f"{V3}/{IDX}_eval"


def summary(y, p):
    m = metrics(y, p)
    rec = {c: round(m["per_class"][c]["recall"], 3) if m["per_class"][c]["support"] else None for c in ALL_CLASSES} if "per_class" in m else None
    return m, rec


def report(name, y, pred, rows, subsets):
    res = {}
    for sn, mask in subsets.items():
        if not mask.any():
            continue
        yy, pp = y[mask], pred[mask]
        K = len(ALL_CLASSES)
        cm = np.zeros((K, K), int)
        for a, b in zip(yy, pp):
            cm[a, b] += 1
        rec = {c: (round(float(cm[k, k] / cm[k].sum()), 3) if cm[k].sum() else None) for k, c in enumerate(ALL_CLASSES)}
        have = [v for v in rec.values() if v is not None]
        warn = yy > 0
        res[sn] = dict(n=int(mask.sum()), support={c: int(cm[k].sum()) for k, c in enumerate(ALL_CLASSES)}, recall=rec,
                       macro_recall_present=round(float(np.mean(have)), 3),
                       fpr=round(float((pp[yy == 0] > 0).mean()), 3) if (yy == 0).any() else None,
                       fnr=round(float((pp[warn] == 0).mean()), 3) if warn.any() else None,
                       confusion=cm.tolist())
        r = res[sn]
        print(f"{name:28s} {sn:10s} n={r['n']:5d} macroR={r['macro_recall_present']:.3f} FPR={r['fpr']} FNR={r['fnr']} recall={[r['recall'][c] for c in ALL_CLASSES]}")
    os.makedirs(R(OUT), exist_ok=True)
    json.dump(res, open(R(f"{OUT}/{name}.json"), "w"), ensure_ascii=False, indent=1)
    return res


def main():
    rows = read_index(IDX)
    y = np.array([ALL_CLASSES.index(r["label"]) for r in rows])
    vid = np.array([r["video"] for r in rows])
    subsets = dict(all=np.ones(len(y), bool), r2=vid == "r2", not_r2=vid != "r2", r3=vid == "r3")
    for p in "ABCD":
        subsets[f"r3_{p}"] = (vid == "r3") & np.array([r["student_id"] == p for r in rows])
    for p in "ABCD":
        subsets[f"person_{p}"] = np.array([r["student_id"] == p for r in rows])
    if len(sys.argv) >= 3:
        pairs = [(sys.argv[1] + "+" + sys.argv[2], sys.argv[1], sys.argv[2], None)]
    else:
        s3 = json.load(open(R(f"{V3}/SELECTION.json")))["ensemble"]["w_c"]
        s4 = json.load(open(R(f"{V3}/SELECTION_v4.json")))
        w4 = s4["final"]["members"][0]["w"]
        pairs = [("final_v3", "E02b_c_384", "E02b_v_384", s3), ("final_v4", "E08_c_384_all", "E08_v_384_all", w4)]
    for name, c, v, w in pairs:
        lc, lv = infer(f"{V3}/{c}", IDX), infer(f"{V3}/{v}", IDX)
        report(c, y, lc.argmax(1), rows, subsets)
        report(v, y, lv.argmax(1), rows, subsets)
        if w is None:  # PROTOCOL: w_k = F1c_k / (F1c_k + F1v_k), dev_new
            dc, dy = load_set(f"{V3}/{c}", "dev_new")
            w = class_weights(dc, load_set(f"{V3}/{v}", "dev_new")[0], dy)
            print("w_c =", [round(float(x), 4) for x in w])
        w = np.array(w)
        report(name, y, combine_logits([lc, lv], "soft", [w, 1 - w]).argmax(1), rows, subsets)


if __name__ == "__main__":
    main()

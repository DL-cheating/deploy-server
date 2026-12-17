"""정상(normal) 판정 기준값(operating point) 선정 (v2).

모델 출력 확률에서 normal 클래스에만 가중치 exp(b) 를 곱하고 다시 정규화한 뒤 argmax 한다.
  b > 0 : normal 쪽으로 기울임 → 정상 오탐률(FPR)↓, 미탐률(FNR)↑
  b = 0 : 기존 argmax 와 동일
(AUROC 는 normal 확률의 순서가 바뀌지 않으므로 b 와 무관)

선정 규칙 (결과를 보기 전에 고정, val 만 사용 / test 는 고정된 b 를 적용만 함):
  1) 후보: b ∈ [-1.0, 3.0], 0.1 간격
  2) 제약: val_new FNR ≤ FNR(b=0) + 0.10,  val_old macro-F1 ≥ macro-F1(b=0) - 0.02
  3) 목표: val_new FPR ≤ 0.10 을 만족하는 후보 중 val_new macro-F1 최대 → 동률이면 |b| 작은 쪽
  4) 목표를 만족하는 후보가 없으면, 제약을 만족하면서 FPR 이 b=0 보다 낮아지는 후보 중
     val_new macro-F1 이 b=0 대비 0.02 이상 떨어지지 않는 것 가운데 FPR 최소 → 그래도 없으면 b=0

입력:
  --member DIR           단일 모델 실험 폴더 (val_new/val_old_logits.npy)
  --ens DIR              ensemble_v2.py 출력 폴더 (ensemble.json 의 selected 조합을 val 에 재계산)
출력: <out>/operating_point.json  (곡선 전체 + 선정된 b)
  --test : 고정된 b 를 test_new/test_old 에 적용 (member: test_*_logits.npy, ens: test_*_probs.npy 필요)

예시:
  python src/evaluation/operating_point_v2.py --member models/v2/N13_convnext_oldnew_crop224_r4 --out models/v2/OP_N13
  python src/evaluation/operating_point_v2.py --ens models/v2/N19_ens --out models/v2/OP_N19 [--test]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
from train_v2 import metrics_v2, softmax  # noqa: E402
from ensemble_v2 import combine, load  # noqa: E402

B_GRID = [round(-1.0 + 0.1 * i, 1) for i in range(41)]
FPR_TARGET, FNR_SLACK, OLD_F1_SLACK, NEW_F1_SLACK = 0.10, 0.10, 0.02, 0.02


def apply_bias(prob, b):
    p = prob.copy()
    p[:, 0] *= np.exp(b)
    return p / p.sum(1, keepdims=True)


def short(m):
    return dict(accuracy=m["accuracy"], macro_f1=m["macro_f1"], fpr=m["fpr_normal_as_warning"],
                fnr=m["fnr_warning_as_normal"], per_class_f1={k: v["f1"] for k, v in m["per_class"].items()})


def val_probs(a):
    if a.member:
        out = {}
        for tag in ("val_new", "val_old"):
            lg, y, _ = load(a.member, tag)
            out[tag] = (softmax(lg), y)
        return out
    e = json.load(open(R(os.path.join(a.ens, "ensemble.json"))))
    s, t = e["selected"], e["temperatures"]
    c, v = os.path.join(ROOT, e["c"]), os.path.join(ROOT, e["v"])
    out = {}
    for tag in ("val_new", "val_old"):
        lc, y, _ = load(c, tag)
        lv, _, _ = load(v, tag)
        out[tag] = (combine(lc, lv, s["method"], s["w_c"], t["c"], t["v"]), y)
    return out


def select(curve):
    base = next(r for r in curve if r["b"] == 0.0)
    ok = [r for r in curve
          if r["val_new"]["fnr"] <= base["val_new"]["fnr"] + FNR_SLACK + 1e-9
          and r["val_old"]["macro_f1"] >= base["val_old"]["macro_f1"] - OLD_F1_SLACK - 1e-9]
    hit = [r for r in ok if r["val_new"]["fpr"] <= FPR_TARGET + 1e-9]
    if hit:
        r = max(hit, key=lambda r: (round(r["val_new"]["macro_f1"], 6), -abs(r["b"])))
        return r, "target_met"
    lower = [r for r in ok if r["val_new"]["fpr"] < base["val_new"]["fpr"] - 1e-9
             and r["val_new"]["macro_f1"] >= base["val_new"]["macro_f1"] - NEW_F1_SLACK - 1e-9]
    if lower:
        r = min(lower, key=lambda r: (round(r["val_new"]["fpr"], 6), -r["val_new"]["macro_f1"], abs(r["b"])))
        return r, "fpr_reduced_target_not_met"
    return base, "no_adjustment"


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--member")
    g.add_argument("--ens")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    os.makedirs(R(a.out), exist_ok=True)
    jp = os.path.join(a.out, "operating_point.json")

    if not a.test:
        vp = val_probs(a)
        curve = []
        for b in B_GRID:
            curve.append(dict(b=b, **{tag: short(metrics_v2(y, apply_bias(p, b))) for tag, (p, y) in vp.items()}))
        sel, why = select(curve)
        res = dict(source=os.path.relpath(a.member or a.ens, ROOT), kind="member" if a.member else "ensemble",
                   rule=dict(grid=[B_GRID[0], B_GRID[-1], 0.1], fpr_target=FPR_TARGET, fnr_slack=FNR_SLACK,
                             old_f1_slack=OLD_F1_SLACK, new_f1_slack=NEW_F1_SLACK),
                   selected_b=sel["b"], selected_reason=why, selected_val=sel,
                   baseline_val=next(r for r in curve if r["b"] == 0.0), curve=curve)
        with open(R(jp), "w") as fp:
            json.dump(res, fp, ensure_ascii=False, indent=1)
        for r in curve:
            if abs(r["b"] * 10) % 5 == 0 or r["b"] == sel["b"]:
                mark = " <== selected" if r["b"] == sel["b"] else ""
                print(f"  b={r['b']:+.1f}  new F1={r['val_new']['macro_f1']:.4f} FPR={r['val_new']['fpr']:.3f} "
                      f"FNR={r['val_new']['fnr']:.3f} | old F1={r['val_old']['macro_f1']:.4f} "
                      f"FPR={r['val_old']['fpr']:.3f}{mark}")
        print("selected b =", sel["b"], why)
    else:
        res = json.load(open(R(jp)))
        b = res["selected_b"]
        src = os.path.join(ROOT, res["source"])
        res["test"] = {}
        for tag in ("test_new", "test_old"):
            if res["kind"] == "member":
                f = os.path.join(src, f"{tag}_logits.npy")
                if not os.path.exists(R(f)):
                    continue
                prob = softmax(np.load(R(f)))
            else:
                f = os.path.join(src, f"{tag}_probs.npy")
                if not os.path.exists(R(f)):
                    continue
                prob = np.load(R(f))
            y = np.load(R(os.path.join(src, f"{tag}_labels.npy")))
            res["test"][tag] = dict(b0=metrics_v2(y, prob), selected=metrics_v2(y, apply_bias(prob, b)))
            m0, m1 = res["test"][tag]["b0"], res["test"][tag]["selected"]
            print(f"{tag}: b=0 F1={m0['macro_f1']:.4f} FPR={m0['fpr_normal_as_warning']:.3f} FNR={m0['fnr_warning_as_normal']:.3f}"
                  f" | b={b:+.1f} F1={m1['macro_f1']:.4f} FPR={m1['fpr_normal_as_warning']:.3f} FNR={m1['fnr_warning_as_normal']:.3f}")
        with open(R(jp), "w") as fp:
            json.dump(res, fp, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

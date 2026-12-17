"""c.(ConvNeXt-T) + v.(ViT-S) 앙상블 비교 (v2).

각 실험 폴더에 저장된 val logits 로 앙상블 방식·가중치를 val_new 에서 선정하고,
--test 를 주면 선정이 끝난(고정된) 조합만 test 에 적용한다 (test 로 선정하지 않음).

방식:
    soft     : 확률 평균  p = w·p_c + (1-w)·p_v   (w=0.5 → 단순 Soft Voting, 0.1~0.9 → Weighted Soft Voting)
    logit    : logit 평균 z = w·z_c + (1-w)·z_v
    soft_cal : 모델별 temperature scaling(val_new 에서 NLL 최소) 후 확률 가중 평균  (Calibration)
선정 기준: val_new macro-F1 최대 → 동률이면 정상 오탐률(FPR) 낮은 쪽 → 그다음 w=0.5 에 가까운 쪽.

예시:
    python src/evaluation/ensemble_v2.py --c models/v2/N01_convnext_new --v models/v2/N02_vit_new --out models/v2/N03_ens_new
    python src/evaluation/ensemble_v2.py --c ... --v ... --out ... --test      # 고정 조합을 test 에 적용
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
from train_v2 import metrics_v2, softmax  # noqa: E402

W_GRID = [round(0.1 * i, 1) for i in range(1, 10)]


def load(d, tag):
    lg = np.load(R(os.path.join(d, f"{tag}_logits.npy")))
    y = np.load(R(os.path.join(d, f"{tag}_labels.npy")))
    paths = json.load(open(R(os.path.join(d, f"{tag}_paths.json"))))
    return lg, y, paths


def fit_temperature(lg, y):
    ts = np.exp(np.linspace(np.log(0.25), np.log(8), 200))
    nll = [-np.log(softmax(lg / t)[np.arange(len(y)), y] + 1e-12).mean() for t in ts]
    return float(ts[int(np.argmin(nll))])


def combine(lc, lv, method, w, tc=1.0, tv=1.0):
    if method == "logit":
        return softmax(w * lc + (1 - w) * lv)
    if method == "soft_cal":
        return w * softmax(lc / tc) + (1 - w) * softmax(lv / tv)
    return w * softmax(lc) + (1 - w) * softmax(lv)


def short(m):
    return dict(accuracy=m["accuracy"], macro_f1=m["macro_f1"], weighted_f1=m["weighted_f1"],
                fpr=m["fpr_normal_as_warning"], fnr=m["fnr_warning_as_normal"],
                per_class_f1={k: v["f1"] for k, v in m["per_class"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", required=True)
    ap.add_argument("--v", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    os.makedirs(R(a.out), exist_ok=True)
    jp = os.path.join(a.out, "ensemble.json")

    if not a.test:
        lc, y, pc = load(a.c, "val_new")
        lv, y2, pv = load(a.v, "val_new")
        assert pc == pv and (y == y2).all()
        oc, yo, _ = load(a.c, "val_old")
        ov, _, _ = load(a.v, "val_old")
        tc, tv = fit_temperature(lc, y), fit_temperature(lv, y)
        res = dict(c=os.path.relpath(a.c, ROOT), v=os.path.relpath(a.v, ROOT), temperatures=dict(c=tc, v=tv),
                   single=dict(c=dict(val_new=short(metrics_v2(y, softmax(lc))), val_old=short(metrics_v2(yo, softmax(oc)))),
                               v=dict(val_new=short(metrics_v2(y, softmax(lv))), val_old=short(metrics_v2(yo, softmax(ov))))),
                   grid=[])
        for method in ("soft", "logit", "soft_cal"):
            for w in W_GRID:
                mn = metrics_v2(y, combine(lc, lv, method, w, tc, tv))
                mo = metrics_v2(yo, combine(oc, ov, method, w, tc, tv))
                res["grid"].append(dict(method=method, w_c=w, w_v=round(1 - w, 1), val_new=short(mn), val_old=short(mo)))
        best = max(res["grid"], key=lambda g: (round(g["val_new"]["macro_f1"], 6), -g["val_new"]["fpr"], -abs(g["w_c"] - 0.5)))
        res["selected"] = dict(method=best["method"], w_c=best["w_c"], w_v=best["w_v"], rule="val_new macro-F1 → FPR → |w-0.5|")
        res["selected_val"] = dict(val_new=best["val_new"], val_old=best["val_old"])
        sv = next(g for g in res["grid"] if g["method"] == "soft" and g["w_c"] == 0.5)
        res["soft_voting_equal_val"] = dict(val_new=sv["val_new"], val_old=sv["val_old"])
        with open(R(jp), "w") as fp:
            json.dump(res, fp, ensure_ascii=False, indent=1)
        print(f"single c: new F1={res['single']['c']['val_new']['macro_f1']:.4f} FPR={res['single']['c']['val_new']['fpr']:.3f} | "
              f"v: new F1={res['single']['v']['val_new']['macro_f1']:.4f} FPR={res['single']['v']['val_new']['fpr']:.3f}")
        print(f"T_c={tc:.2f} T_v={tv:.2f}")
        for g in res["grid"]:
            print(f"  {g['method']:8s} w_c={g['w_c']:.1f}  new F1={g['val_new']['macro_f1']:.4f} FPR={g['val_new']['fpr']:.3f} "
                  f"FNR={g['val_new']['fnr']:.3f} | old F1={g['val_old']['macro_f1']:.4f}")
        print("selected:", res["selected"], res["selected_val"]["val_new"]["macro_f1"])
    else:
        res = json.load(open(R(jp)))
        s = res["selected"]
        tc, tv = res["temperatures"]["c"], res["temperatures"]["v"]
        res["test"] = {}
        for tag in ("test_new", "test_old"):
            if not os.path.exists(R(os.path.join(a.c, f"{tag}_logits.npy"))):
                continue
            lc, y, pc = load(a.c, tag)
            lv, y2, pv = load(a.v, tag)
            assert pc == pv and (y == y2).all()
            prob = combine(lc, lv, s["method"], s["w_c"], tc, tv)
            m = metrics_v2(y, prob)
            res["test"][tag] = m
            np.save(R(os.path.join(a.out, f"{tag}_probs.npy")), prob)
            np.save(R(os.path.join(a.out, f"{tag}_labels.npy")), y)
            with open(R(os.path.join(a.out, f"{tag}_paths.json")), "w") as fp:
                json.dump(pc, fp)
            print(f"{tag}: acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} FPR={m['fpr_normal_as_warning']:.3f} "
                  f"FNR={m['fnr_warning_as_normal']:.3f}")
        with open(R(jp), "w") as fp:
            json.dump(res, fp, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

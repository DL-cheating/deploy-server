"""v3 최종 선정 — PROTOCOL.md 규칙을 그대로 적용해 models/v3/SELECTION.json 을 쓴다 (독립 평가셋은 읽지 않음).

    ../.venv/bin/python src/evaluation/select_v3.py

이미 SELECTION.json 이 있으면 덮어쓰지 않고 끝낸다.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
os.chdir(ROOT)
from common_v3 import ALL_CLASSES, WARN, combine_logits, decide, softmax_np  # noqa: E402
from eval_v3 import V3, load_set, metrics, tune_thresholds  # noqa: E402
from analyze_v3 import class_weights, short, temporal_select  # noqa: E402

OUT = f"{V3}/SELECTION.json"
C_CAND = ["E02b_c_384", "E04_c_384_e12"]                       # 인정된 c. 모델 (추가 규칙)
V_CAND = ["E02b_v_384", "E01d_v_dual", "E04_v_dual384_e12"]    # 인정된 v. 모델


def dev_f1(name):
    lg, y = load_set(f"{V3}/{name}", "dev_new")
    return metrics(y, lg.argmax(1))


def main():
    if os.path.exists(R(OUT)):
        print("이미 선정이 고정되어 있음:", OUT)
        return
    sel = dict(written_at=time.strftime("%Y-%m-%d %H:%M:%S"), rule="models/v3/PROTOCOL.md", independent_set_used=False)
    cs = {n: dev_f1(n) for n in C_CAND}
    vs = {n: dev_f1(n) for n in V_CAND}
    c = max(cs, key=lambda n: cs[n]["macro_f1"])
    v = max(vs, key=lambda n: vs[n]["macro_f1"])
    sel["c_candidates"] = {n: short(m) for n, m in cs.items()}
    sel["v_candidates"] = {n: short(m) for n, m in vs.items()}
    sel["c_final"], sel["v_final"] = c, v
    dc, dv = f"{V3}/{c}", f"{V3}/{v}"

    # ---- EXP 05: 클래스별 가중치 앙상블 (교차 적합 점수로 채택 여부, 가중치는 dev 전체로 확정)
    L = {s: (load_set(dc, s)[0], load_set(dv, s)[0], load_set(dc, s)[1]) for s in ("val_new", "test_new", "dev_new")}
    preds_a, preds_t, ys = [], [], []
    for fit, ev in (("val_new", "test_new"), ("test_new", "val_new")):
        w = class_weights(*L[fit])
        pf = combine_logits([L[fit][0], L[fit][1]], "soft", [w, 1 - w])
        pe = combine_logits([L[ev][0], L[ev][1]], "soft", [w, 1 - w])
        thr, _ = tune_thresholds(pf, L[fit][2])
        preds_a.append(pe.argmax(1))
        preds_t.append(decide(pe, "threshold", 0, thr))
        ys.append(L[ev][2])
    yy = np.concatenate(ys)
    ens_cf = metrics(yy, np.concatenate(preds_a))
    ens_thr_cf = metrics(yy, np.concatenate(preds_t))
    best_single = max(cs[c]["macro_f1"], vs[v]["macro_f1"])
    use_ens = ens_cf["macro_f1"] >= best_single + 0.02
    w = class_weights(*L["dev_new"])
    sel["ensemble"] = dict(adopted=bool(use_ens), kind="class-wise soft voting (w_k = F1c_k / (F1c_k + F1v_k), dev_new)",
                           crossfit_dev=short(ens_cf), best_single_dev_f1=round(best_single, 4),
                           w_c=[round(float(x), 4) for x in w], w_v=[round(float(1 - x), 4) for x in w], classes=ALL_CLASSES)

    # ---- EXP 03: 판정 기준. 교차 적합에서 임계값이 argmax 보다 나을 때만 임계값 사용.
    if use_ens:
        members = [(c, [float(x) for x in w]), (v, [float(1 - x) for x in w])]
        p_dev = combine_logits([L["dev_new"][0], L["dev_new"][1]], "soft", [w, 1 - w])
        arg_cf, thr_cf = ens_cf, ens_thr_cf
        seq_dirs, seq_w = [dc, dv], [w, 1 - w]
    else:
        one = c if cs[c]["macro_f1"] >= vs[v]["macro_f1"] else v
        d1 = f"{V3}/{one}"
        members = [(one, None)]
        P = {s: softmax_np(load_set(d1, s)[0]) for s in ("val_new", "test_new", "dev_new")}
        Y = {s: load_set(d1, s)[1] for s in P}
        pa, pt, ys = [], [], []
        for fit, ev in (("val_new", "test_new"), ("test_new", "val_new")):
            thr, _ = tune_thresholds(P[fit], Y[fit])
            pa.append(P[ev].argmax(1)); pt.append(decide(P[ev], "threshold", 0, thr)); ys.append(Y[ev])
        arg_cf, thr_cf = metrics(np.concatenate(ys), np.concatenate(pa)), metrics(np.concatenate(ys), np.concatenate(pt))
        p_dev = P["dev_new"]
        seq_dirs, seq_w = [d1], None
    y_dev = L["dev_new"][2]
    use_thr = thr_cf["macro_f1"] > arg_cf["macro_f1"]
    thr_dev, m_thr_dev = tune_thresholds(p_dev, y_dev)
    sel["decision"] = dict(mode="threshold" if use_thr else "argmax", normal_bias=0.0, thresholds=thr_dev if use_thr else None,
                           argmax_crossfit=short(arg_cf), threshold_crossfit=short(thr_cf),
                           threshold_fit_on_dev=dict(thr=thr_dev, dev_new=short(m_thr_dev)),
                           reason="임계값은 한 쌍에서 정한 값을 다른 쌍에 적용(교차 적합)했을 때 argmax 보다 높을 때만 사용")
    mode, thr = ("threshold", thr_dev) if use_thr else ("argmax", None)
    sel["final_dev_new"] = short(metrics(y_dev, decide(p_dev, mode, 0.0, thr)))

    # ---- EXP 06: 연속 프레임 파라미터 (seq)
    prob = combine_logits([load_set(d, "seq")[0] for d in seq_dirs], "soft", seq_w)
    t = temporal_select(prob, mode, 0.0, thr)
    sel["temporal"] = dict(selected=t["selected"], selected_result=t["selected_result"], no_stabilization=t["no_stabilization"])

    sel["final"] = dict(key="final_v3", members=[dict(exp=n, path=f"{V3}/{n}/best.pt", w=wk) for n, wk in members], method="soft",
                        mode=mode, normal_bias=0.0, thresholds=thr, **t["selected"])
    with open(R(OUT), "w") as fp:
        json.dump(sel, fp, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: sel[k] for k in ("c_final", "v_final", "final")}, ensure_ascii=False, indent=1))
    print("ensemble", sel["ensemble"]["adopted"], sel["ensemble"]["crossfit_dev"]["macro_f1"], "vs single", sel["ensemble"]["best_single_dev_f1"])
    print("decision", sel["decision"]["mode"], "argmax cf", arg_cf["macro_f1"], "thr cf", thr_cf["macro_f1"])
    print("final dev", sel["final_dev_new"])
    for k in ("no_stabilization", "selected_result"):
        x = sel["temporal"][k]
        print(k, x["segments"], x["counts"])


if __name__ == "__main__":
    main()

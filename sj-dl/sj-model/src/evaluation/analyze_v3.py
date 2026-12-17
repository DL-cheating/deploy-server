"""v3 분석 — 저장된 logits 만 사용 (추가 학습 없음). 결과: models/v3/analysis/*.json

    ../.venv/bin/python src/evaluation/analyze_v3.py table                      # 모든 실험 요약 (dev_new / ext / old)
    ../.venv/bin/python src/evaluation/analyze_v3.py decision <dir> ...         # EXP 03: normal bias 적용/미적용, 클래스별 임계값
    ../.venv/bin/python src/evaluation/analyze_v3.py ensemble <c_dir> <v_dir>   # EXP 05: soft / weighted soft / 클래스별 가중치
    ../.venv/bin/python src/evaluation/analyze_v3.py temporal <name> <dir> [<dir2>]   # EXP 06: 연속 프레임 (seq 세트)

'교차 적합' = val_new(P34)에서 정한 값을 test_new(P56)에 적용하고 그 반대도 해서 합친 점수. 같은 표본에서 정하고 재는 낙관적 점수와 구분해 함께 적는다.
"""
import collections
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R, rlistdir  # noqa: E402
os.chdir(ROOT)
from common_v3 import ALL_CLASSES, WARN, combine_logits, decide, softmax_np  # noqa: E402
from eval_v3 import V3, load_set, metrics, read_index, tune_thresholds  # noqa: E402
from temporal_v3 import run_sequence  # noqa: E402

OUT = f"{V3}/analysis"
os.makedirs(R(OUT), exist_ok=True)


def short(m):
    return dict(macro_f1=round(m["macro_f1"], 4), macro_recall=round(m["macro_recall"], 4), accuracy=round(m["accuracy"], 4),
                fpr=round(m["fpr"], 4), fnr=round(m["fnr"], 4), recall={c: round(m["per_class"][c]["recall"], 3) for c in ALL_CLASSES},
                precision={c: round(m["per_class"][c]["precision"], 3) for c in ALL_CLASSES},
                f1={c: round(m["per_class"][c]["f1"], 3) for c in ALL_CLASSES}, confusion_matrix=m["confusion_matrix"])


def dump(name, obj):
    with open(R(f"{OUT}/{name}.json"), "w") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def folds(d_or_probs):
    """(val_new, test_new) 두 겹."""
    return ("val_new", "test_new"), ("test_new", "val_new")


# ----------------------------------------------------------------------------- 요약 표
def table():
    from sklearn.metrics import roc_auc_score
    rows = {}
    for name in sorted(rlistdir(V3)):
        d = f"{V3}/{name}"
        if not os.path.exists(R(f"{d}/val_new_logits.npy")) or not os.path.exists(R(f"{d}/test_new_logits.npy")):
            continue
        r = {}
        for s in ("val_new", "test_new", "dev_new", "val_old", "test_old"):
            lg, y = load_set(d, s)
            r[s] = short(metrics(y, lg.argmax(1)))
            if s == "dev_new":
                r[s]["auroc"] = round(float(roc_auc_score(y != 0, 1 - softmax_np(lg)[:, 0])), 4)
        if os.path.exists(R(f"{d}/ext_logits.npy")):
            lg, y = load_set(d, "ext")
            w = lg.argmax(1) != 0
            r["ext"] = dict(auroc=round(float(roc_auc_score(y, 1 - softmax_np(lg)[:, 0])), 4), fpr=round(float(w[y == 0].mean()), 4),
                            fnr=round(float((~w[y == 1]).mean()), 4))
        if os.path.exists(R(f"{d}/metrics.json")):
            m = json.load(open(R(f"{d}/metrics.json")))
            r["train"] = dict(best_epoch=m["best_epoch"], train_s=round(m["train_time_s"]), ms_mps=round(m["latency_ms_mps"], 1),
                              args={k: m["args"][k] for k in ("view", "img", "upscale_from", "loss", "balance", "seed", "epochs", "extra_train")})
        rows[name] = r
    dump("table", rows)
    print(f"{'exp':22s} dev F1   rec   FPR   FNR  AUROC | recall note pass look phone | val   test_new | ext AUROC | old")
    for n, r in rows.items():
        d = r["dev_new"]
        rc = d["recall"]
        print(f"{n:22s} {d['macro_f1']:.3f} {d['macro_recall']:.3f} {d['fpr']:.3f} {d['fnr']:.3f} {d['auroc']:.3f} |"
              f"        {rc['note']:.2f} {rc['passing']:.2f} {rc['looking_around']:.2f} {rc['phone_use']:.2f}  |"
              f" {r['val_new']['macro_f1']:.3f} {r['test_new']['macro_f1']:.3f}    | {r.get('ext', {}).get('auroc', float('nan')):.3f}     | {r['val_old']['macro_f1']:.3f}")
    return rows


# ----------------------------------------------------------------------------- EXP 03 판정 기준
def decision(dirs):
    res = {}
    for d in dirs:
        name = os.path.basename(d.rstrip("/"))
        P = {s: (softmax_np(load_set(d, s)[0]), load_set(d, s)[1]) for s in ("val_new", "test_new", "dev_new", "val_old")}
        p, y = P["dev_new"]
        r = dict(argmax=short(metrics(y, p.argmax(1))))
        r["bias_curve"] = [dict(b=b, **{k: short(metrics(y, decide(p, "argmax", b)))[k] for k in ("macro_f1", "macro_recall", "fpr", "fnr")})
                           for b in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.3, 2.0)]
        thr, m = tune_thresholds(p, y)
        r["threshold_fit_on_dev"] = dict(thr=thr, dev_new=short(m), val_old=short(metrics(P["val_old"][1], decide(P["val_old"][0], "threshold", 0, thr))))
        preds, ys, fold_thr = [], [], {}
        for fit, ev in folds(d):
            t, _ = tune_thresholds(*P[fit])
            fold_thr[fit] = t
            preds.append(decide(P[ev][0], "threshold", 0, t))
            ys.append(P[ev][1])
        r["threshold_crossfit"] = dict(dev_new=short(metrics(np.concatenate(ys), np.concatenate(preds))), fold_thr=fold_thr)
        res[name] = r
        a, c, f = r["argmax"], r["threshold_crossfit"]["dev_new"], r["threshold_fit_on_dev"]["dev_new"]
        print(f"{name:22s} argmax F1 {a['macro_f1']:.3f} FPR {a['fpr']:.3f} FNR {a['fnr']:.3f} | 임계값(교차) F1 {c['macro_f1']:.3f} FPR {c['fpr']:.3f} "
              f"FNR {c['fnr']:.3f} | 임계값(dev 적합) F1 {f['macro_f1']:.3f} FPR {f['fpr']:.3f} FNR {f['fnr']:.3f}  thr={thr}")
        print("    bias: " + "  ".join(f"b={x['b']:+.1f}:F1 {x['macro_f1']:.3f}/FPR {x['fpr']:.2f}/FNR {x['fnr']:.2f}" for x in r["bias_curve"]))
    return res


# ----------------------------------------------------------------------------- EXP 05 앙상블
def class_weights(lc, lv, y):
    """검증셋 클래스별 F1 비율로 c. 가중치 결정 (탐색 없음): w_k = F1c_k / (F1c_k + F1v_k)."""
    fc = metrics(y, lc.argmax(1))["per_class"]
    fv = metrics(y, lv.argmax(1))["per_class"]
    w = []
    for c in ALL_CLASSES:
        a, b = fc[c]["f1"], fv[c]["f1"]
        w.append(a / (a + b) if a + b > 0 else 0.5)
    return np.array(w)


def ens_prob(lc, lv, kind, w):
    if kind == "class":
        return combine_logits([lc, lv], "soft", [w, 1 - w])
    return combine_logits([lc, lv], "soft", [w, 1 - w])


def ensemble(dc, dv):
    L = {s: (load_set(dc, s)[0], load_set(dv, s)[0], load_set(dc, s)[1]) for s in ("val_new", "test_new", "dev_new", "val_old")}
    lc, lv, y = L["dev_new"]
    grid = [round(0.1 * i, 1) for i in range(1, 10)]
    res = dict(c=dc, v=dv, single_c=short(metrics(y, lc.argmax(1))), single_v=short(metrics(y, lv.argmax(1))),
               soft_voting=short(metrics(y, ens_prob(lc, lv, "s", 0.5).argmax(1))),
               weighted_grid=[dict(w_c=w, **{k: short(metrics(y, ens_prob(lc, lv, "s", w).argmax(1)))[k] for k in ("macro_f1", "fpr", "fnr")})
                              for w in grid])

    def best_w(lc, lv, y):
        return max(grid, key=lambda w: (round(metrics(y, ens_prob(lc, lv, "s", w).argmax(1))["macro_f1"], 6), -abs(w - 0.5)))
    wfit = best_w(lc, lv, y)
    cw = class_weights(lc, lv, y)
    res["weighted_fit_on_dev"] = dict(w_c=wfit, dev_new=short(metrics(y, ens_prob(lc, lv, "s", wfit).argmax(1))))
    res["classwise_fit_on_dev"] = dict(w_c={c: round(float(v), 3) for c, v in zip(ALL_CLASSES, cw)},
                                       dev_new=short(metrics(y, ens_prob(lc, lv, "class", cw).argmax(1))))
    for kind in ("weighted", "classwise"):
        preds, ys = [], []
        for fit, ev in folds(None):
            a, b, yy = L[fit]
            w = best_w(a, b, yy) if kind == "weighted" else class_weights(a, b, yy)
            preds.append(ens_prob(L[ev][0], L[ev][1], "class" if kind == "classwise" else "s", w).argmax(1))
            ys.append(L[ev][2])
        res[f"{kind}_crossfit"] = short(metrics(np.concatenate(ys), np.concatenate(preds)))
    o = L["val_old"]
    res["val_old"] = dict(c=short(metrics(o[2], o[0].argmax(1)))["macro_f1"], v=short(metrics(o[2], o[1].argmax(1)))["macro_f1"],
                          soft=short(metrics(o[2], ens_prob(o[0], o[1], "s", 0.5).argmax(1)))["macro_f1"])
    for k in ("single_c", "single_v", "soft_voting", "weighted_crossfit", "classwise_crossfit"):
        m = res[k]
        print(f"  {k:20s} F1 {m['macro_f1']:.3f} rec {m['macro_recall']:.3f} FPR {m['fpr']:.3f} FNR {m['fnr']:.3f}  recall " +
              " ".join(f"{m['recall'][c]:.2f}" for c in WARN))
    print("  weighted(dev 적합) w_c =", wfit, " classwise w_c =", res["classwise_fit_on_dev"]["w_c"])
    return res


# ----------------------------------------------------------------------------- EXP 06 연속 프레임
def segments(times, labels, max_gap=1.01):
    """같은 경고 라벨이 max_gap 이내로 이어진 묶음 → [(label_idx, t_start, t_end)]."""
    segs, cur = [], None
    for t, l in zip(times, labels):
        if cur and l == cur[0] and t - cur[2] <= max_gap:
            cur[2] = t
        else:
            if cur and cur[0] != 0:
                segs.append(tuple(cur))
            cur = [l, t, t]
    if cur and cur[0] != 0:
        segs.append(tuple(cur))
    return segs


def temporal_eval(seqs, mode="argmax", bias=0.0, thr=None, smooth_s=1.0, min_on_s=1.0, min_off_s=1.0, tol=1.0):
    """seqs: [(times, probs(N,5), y(N,), score_mask(N,))]. 프레임 지표 + 행동 구간 지표 + 횟수 차이."""
    Y, P = [], []
    n_seg = n_hit = n_ev = n_ev_ok = 0
    cnt_abs = collections.Counter()
    cnt_gt, cnt_pr = collections.Counter(), collections.Counter()
    flag = collections.Counter()
    for times, probs, y, mask in seqs:
        labs, events, out = run_sequence(times, probs, mode=mode, bias=bias, thr=thr, smooth_s=smooth_s, min_on_s=min_on_s,
                                         min_off_s=min_off_s)
        Y.append(y[mask])
        P.append(labs[mask])
        gt = segments(times, y)
        ev = [(ALL_CLASSES.index(e["label"]), e["start"], e["end"]) for e in events]
        for g in gt:      # 구간 탐지: 같은 행동의 확정 구간이 (시작-tol ~ 종료+tol) 과 겹치면 탐지
            n_seg += 1
            n_hit += any(e[0] == g[0] and e[1] <= g[2] + tol and e[2] >= g[1] - tol for e in ev)
        for e in ev:      # 오경보 구간: 같은 행동의 실제 구간과 겹치지 않는 확정 구간
            n_ev += 1
            n_ev_ok += any(e[0] == g[0] and e[1] <= g[2] + tol and e[2] >= g[1] - tol for g in gt)
        for k, c in enumerate(ALL_CLASSES):
            if k == 0:
                continue
            a, b = sum(g[0] == k for g in gt), sum(e[0] == k for e in ev)
            cnt_gt[c] += a
            cnt_pr[c] += b
            cnt_abs[c] += abs(a - b)
            flag[(c, int(a > 0), int(b > 0))] += 1
    m = metrics(np.concatenate(Y), np.concatenate(P))
    rec = n_hit / n_seg if n_seg else 0.0
    prec = n_ev_ok / n_ev if n_ev else 0.0
    return dict(frame=short(m), n_sequences=len(seqs), segments=dict(n_actual=n_seg, detected=n_hit, detection_rate=round(rec, 4),
                n_predicted=n_ev, predicted_correct=n_ev_ok, false_events=n_ev - n_ev_ok, precision=round(prec, 4),
                f1=round(2 * rec * prec / (rec + prec), 4) if rec + prec else 0.0),
                counts={c: dict(actual=cnt_gt[c], predicted=cnt_pr[c], abs_error_sum=cnt_abs[c]) for c in WARN},
                flags={c: dict(tp=flag[(c, 1, 1)], fn=flag[(c, 1, 0)], fp=flag[(c, 0, 1)], tn=flag[(c, 0, 0)]) for c in WARN})


def build_seqs(prob, name="seq", split=None):
    rows = read_index(name)
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if name == "seq":
            if split and r["split"] != split:
                continue
            groups[(r["video"], r["side"])].append((float(r["t"]), i, r["status"] == "labeled"))
        else:
            groups[r["student_id"]].append((float(r["time_s"]), i, True))
    seqs = []
    for k in sorted(groups):
        g = sorted(groups[k])
        idx = [i for _, i, _ in g]
        y = np.array([ALL_CLASSES.index(rows[i]["label"]) for i in idx])
        seqs.append((np.array([t for t, _, _ in g]), prob[idx], y, np.array([m for _, _, m in g])))
    return seqs


GRID = list(itertools.product([0.0, 1.0, 1.5, 2.0], [0.0, 0.5, 1.0, 1.5], [0.5, 1.0, 1.5]))


def temporal_select(prob, mode="argmax", bias=0.0, thr=None):
    """사전 규칙 6: seq 에서 구간 F1(탐지율 × 정밀도) 최대 → 횟수 오차 합 최소 → 지연(시작 확정) 짧은 쪽."""
    seqs = build_seqs(prob)
    res = []
    for sm, on, off in GRID:
        r = temporal_eval(seqs, mode, bias, thr, sm, on, off)
        res.append(dict(smooth_s=sm, min_on_s=on, min_off_s=off, seg_f1=r["segments"]["f1"], detection_rate=r["segments"]["detection_rate"],
                        false_events=r["segments"]["false_events"], count_err=sum(v["abs_error_sum"] for v in r["counts"].values()),
                        frame_f1=r["frame"]["macro_f1"], frame_fpr=r["frame"]["fpr"], frame_fnr=r["frame"]["fnr"]))
    best = max(res, key=lambda r: (r["seg_f1"], -r["count_err"], -r["min_on_s"], -r["smooth_s"]))
    raw = temporal_eval(seqs, mode, bias, thr, 0.0, 0.0, 0.5)
    return dict(selected={k: best[k] for k in ("smooth_s", "min_on_s", "min_off_s")}, selected_result=temporal_eval(
        seqs, mode, bias, thr, best["smooth_s"], best["min_on_s"], best["min_off_s"]), no_stabilization=raw, grid=res)


def temporal(name, dirs, mode="argmax", bias=0.0, thr=None, w=None):
    lgs = [load_set(d, "seq")[0] for d in dirs]
    prob = combine_logits(lgs, "soft", w)
    r = temporal_select(prob, mode, bias, thr)
    a, b = r["no_stabilization"], r["selected_result"]
    print(f"{name}: 선정 {r['selected']}")
    for tag, x in (("안정화 없음", a), ("안정화 적용", b)):
        s = x["segments"]
        print(f"  {tag}: 프레임 F1 {x['frame']['macro_f1']:.3f} FPR {x['frame']['fpr']:.3f} FNR {x['frame']['fnr']:.3f} | 구간 탐지 {s['detected']}/{s['n_actual']} "
              f"오경보 구간 {s['false_events']} (예측 {s['n_predicted']}) | 횟수 " +
              " ".join(f"{c}:{v['predicted']}/{v['actual']}" for c, v in x["counts"].items()))
    return r


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "table":
        table()
    elif cmd == "decision":
        dump("decision_" + "_".join(os.path.basename(d.rstrip("/")) for d in sys.argv[2:])[:80], decision(sys.argv[2:]))
    elif cmd == "ensemble":
        dump(f"ensemble_{os.path.basename(sys.argv[2])}__{os.path.basename(sys.argv[3])}", ensemble(sys.argv[2], sys.argv[3]))
    elif cmd == "temporal":
        dump(f"temporal_{sys.argv[2]}", temporal(sys.argv[2], sys.argv[3:]))

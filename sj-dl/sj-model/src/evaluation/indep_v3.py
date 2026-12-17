"""독립 평가셋 평가 (v3) — SELECTION.json 이 고정된 뒤에만 실행. 선정에는 쓰지 않고 결과만 기록한다.

    ../.venv/bin/python src/evaluation/eval_v3.py indep <dir> ...     # logits 저장 (먼저 실행)
    ../.venv/bin/python src/evaluation/indep_v3.py                    # → models/v3/indep/results.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
os.chdir(ROOT)
from common_v3 import ALL_CLASSES, WARN, combine_logits, decide  # noqa: E402
from eval_v3 import V3, load_set, metrics, read_index  # noqa: E402
from analyze_v3 import build_seqs, short, temporal_eval  # noqa: E402

OUT = f"{V3}/indep"


def frame_block(y, pred):
    m = metrics(y, pred)
    s = short(m)
    s["n"] = m["n"]
    s["support"] = {c: m["per_class"][c]["support"] for c in ALL_CLASSES}
    s["macro_f1_warn4"] = round(float(np.mean([m["per_class"][c]["f1"] for c in WARN if m["per_class"][c]["support"]])), 4)
    return s


def old_segments(rows, y, pred):
    """기존 eval_independent.py 와 같은 정의: 같은 학생·같은 라벨이 1초 이내로 이어진 묶음, 한 프레임이라도 경고면 탐지."""
    sid = np.array([r["student_id"] for r in rows])
    t = np.array([float(r["time_s"]) for r in rows])
    seg = np.zeros(len(rows), int)
    order = np.lexsort((t, sid))
    k = -1
    for a, b in zip([None] + list(order[:-1]), order):
        if a is None or sid[a] != sid[b] or y[a] != y[b] or t[b] - t[a] > 1.01:
            k += 1
        seg[b] = k
    n = hit_any = hit_maj = hit_cls = 0
    per = {c: dict(n=0, any=0, same_class=0) for c in WARN}
    for s in np.unique(seg[y != 0]):
        mk = seg == s
        c = ALL_CLASSES[y[mk][0]]
        w = (pred[mk] != 0).mean()
        same = (pred[mk] == y[mk][0]).any()
        n += 1; hit_any += w > 0; hit_maj += w >= 0.5; hit_cls += same
        per[c]["n"] += 1; per[c]["any"] += int(w > 0); per[c]["same_class"] += int(same)
    return dict(n=n, detected_any=int(hit_any), detected_majority=int(hit_maj), detected_same_class=int(hit_cls), per_class=per)


def main():
    sel = json.load(open(R(f"{V3}/SELECTION.json")))
    fin = sel["final"]
    tp = {k: fin[k] for k in ("smooth_s", "min_on_s", "min_off_s")}
    c, v = sel["c_final"], sel["v_final"]
    wc, wv = np.array(sel["ensemble"]["w_c"]), np.array(sel["ensemble"]["w_v"])
    specs = {
        "final_v3": dict(label="새 최종: c.384 + v.384 클래스별 가중 앙상블", dirs=[c, v], w=[wc, wv], bias=0.0),
        "c_v3": dict(label=f"c. ConvNeXt-T 384 ({c})", dirs=[c], w=None, bias=0.0),
        "v_v3": dict(label=f"v. ViT-S 384 ({v})", dirs=[v], w=None, bias=0.0),
        "ens_soft_v3": dict(label="c.384 + v.384 Soft Voting (0.5:0.5)", dirs=[c, v], w=None, bias=0.0),
        "final_v2": dict(label="기존 최종: N16 + normal bias 1.3", dirs=["R_N16"], w=None, bias=1.3),
        "c_v2": dict(label="기존 c. (N16, b=0)", dirs=["R_N16"], w=None, bias=0.0),
        "v_v2": dict(label="기존 v. (N18)", dirs=["R_N18"], w=None, bias=0.0),
        "E00_c_base_s42": dict(label="v3 기준선 c. 224 (6 epoch)", dirs=["E00_c_base_s42"], w=None, bias=0.0),
        "E04_c_384_e12": dict(label="c. 384 12 epoch (불채택 조합)", dirs=["E04_c_384_e12"], w=None, bias=0.0),
    }
    rows = read_index("indep")
    y = np.array([ALL_CLASSES.index(r["label"]) for r in rows])
    high = np.array([r["confidence"] == "high" for r in rows])
    sid = np.array([r["student_id"] for r in rows])
    res = dict(note="선정(SELECTION.json) 고정 후 1회 평가. 연속 프레임 파라미터는 모든 모델에 최종 모델의 값을 동일 적용.",
               selection_written_at=sel["written_at"], temporal_params=tp, n=len(rows), models={})
    os.makedirs(R(OUT), exist_ok=True)
    for key, sp in specs.items():
        if not all(os.path.exists(R(f"{V3}/{d}/indep_logits.npy")) for d in sp["dirs"]):
            print("skip", key)
            continue
        prob = combine_logits([load_set(f"{V3}/{d}", "indep")[0] for d in sp["dirs"]], "soft", sp["w"])
        pred = decide(prob, "argmax", sp["bias"])
        seqs = build_seqs(prob, "indep")
        r = dict(label=sp["label"], normal_bias=sp["bias"], all=frame_block(y, pred), high=frame_block(y[high], pred[high]),
                 per_student={s: {k: frame_block(y[sid == s], pred[sid == s])[k] for k in ("n", "fpr", "fnr", "macro_f1", "accuracy")}
                              for s in sorted(set(sid))},
                 segments_frame_rule=old_segments(rows, y, pred),
                 temporal_none=temporal_eval(seqs, "argmax", sp["bias"], None, 0.0, 0.0, 0.5),
                 temporal_selected=temporal_eval(seqs, "argmax", sp["bias"], None, **tp))
        res["models"][key] = r
        a, h, sg, t0, t1 = r["all"], r["high"], r["segments_frame_rule"], r["temporal_none"]["segments"], r["temporal_selected"]["segments"]
        print(f"{key:15s} all F1 {a['macro_f1']:.3f} acc {a['accuracy']:.3f} FPR {a['fpr']:.3f} FNR {a['fnr']:.3f} | high F1 {h['macro_f1']:.3f} FPR {h['fpr']:.3f} "
              f"FNR {h['fnr']:.3f} | recall(high) " + " ".join(f"{h['recall'][c]:.2f}" for c in WARN) +
              f" | 구간 any/과반/전체 {sg['detected_any']}/{sg['detected_majority']}/{sg['n']} | 안정화 전 탐지 {t0['detected']}/{t0['n_actual']} 오경보 {t0['false_events']}"
              f" → 후 {t1['detected']}/{t1['n_actual']} 오경보 {t1['false_events']}")
    with open(R(f"{OUT}/results.json"), "w") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main()

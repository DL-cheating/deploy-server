"""E08 (기존 독립 평가셋을 학습에 추가) 정리 — PROTOCOL.md 'E08' 규칙. 결과: models/v3/SELECTION_v4.json, webcam/models.json 에 final_v4 추가.

    ../.venv/bin/python src/evaluation/finalize_v4.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
os.chdir(ROOT)
from common_v3 import ALL_CLASSES, combine_logits  # noqa: E402
from eval_v3 import V3, infer, load_set, metrics, read_index  # noqa: E402
from analyze_v3 import class_weights, short, temporal_select  # noqa: E402

OUT = f"{V3}/SELECTION_v4.json"
C, V = "E08_c_384_all", "E08_v_384_all"
CL, VL = "E08_c_384_lo4", "E08_v_384_lo4"
C3, V3M = "E02b_c_384", "E02b_v_384"


def dev(c, v):
    lc, y = load_set(f"{V3}/{c}", "dev_new")
    lv, _ = load_set(f"{V3}/{v}", "dev_new")
    w = class_weights(lc, lv, y)
    return lc, lv, y, w


def ens(a, b, w):
    return combine_logits([a, b], "soft", [w, 1 - w])


def main():
    res = dict(written_at=time.strftime("%Y-%m-%d %H:%M:%S"), rule="models/v3/PROTOCOL.md (E08)",
               note="E08 모델은 기존 독립 평가셋(e01~e05)을 학습에 사용함. e01~e05 수치는 독립 평가가 아님. 채택 여부는 새 영상 평가로 결정.")
    # ---- 참고 측정: e04 제외 학습 → e04 (같은 영상의 다른 사람)
    rows = read_index("indep")
    m4 = np.array([r["student_id"] == "e04" for r in rows])
    y_ind = np.array([ALL_CLASSES.index(r["label"]) for r in rows])
    lc3, lv3, _, w3 = dev(C3, V3M)
    sel3 = json.load(open(R(f"{V3}/SELECTION.json")))
    w3 = np.array(sel3["ensemble"]["w_c"])
    ic, iv = load_set(f"{V3}/{C3}", "indep")[0][m4], load_set(f"{V3}/{V3M}", "indep")[0][m4]
    lo = dict(before=dict(c=short(metrics(y_ind[m4], ic.argmax(1))), v=short(metrics(y_ind[m4], iv.argmax(1))),
                          ensemble=short(metrics(y_ind[m4], ens(ic, iv, w3).argmax(1)))))
    _, _, _, wl = dev(CL, VL)
    jc, yl = np.load(R(f"{V3}/{CL}/val_indep_logits.npy")), np.load(R(f"{V3}/{CL}/val_indep_labels.npy"))
    jv = np.load(R(f"{V3}/{VL}/val_indep_logits.npy"))
    lo["after"] = dict(c=short(metrics(yl, jc.argmax(1))), v=short(metrics(yl, jv.argmax(1))), ensemble=short(metrics(yl, ens(jc, jv, wl).argmax(1))),
                       n=int(len(yl)), w_c=[round(float(x), 4) for x in wl])
    res["leave_e04_out"] = lo
    # ---- final_v4 = all 모델 앙상블
    lc, lv, y, w = dev(C, V)
    p = ens(lc, lv, w)
    res["dev_new"] = dict(c=short(metrics(y, lc.argmax(1))), v=short(metrics(y, lv.argmax(1))), final_v4=short(metrics(y, p.argmax(1))),
                          final_v3=sel3["final_dev_new"])
    for d in (C, V):
        infer(f"{V3}/{d}", "seq")
    prob = combine_logits([load_set(f"{V3}/{d}", "seq")[0] for d in (C, V)], "soft", [w, 1 - w])
    t = temporal_select(prob, "argmax", 0.0, None)
    res["temporal"] = dict(selected=t["selected"], selected_result=t["selected_result"], no_stabilization=t["no_stabilization"])
    res["ext_auroc"] = {d: json.load(open(R(f"{V3}/{d}/metrics.json")))["ext"]["auroc"] for d in (C, V, CL, VL, C3, V3M)}
    res["final"] = dict(key="final_v4", members=[dict(exp=C, path=f"{V3}/{C}/best.pt", w=[float(x) for x in w]),
                                                  dict(exp=V, path=f"{V3}/{V}/best.pt", w=[float(1 - x) for x in w])],
                        method="soft", mode="argmax", normal_bias=0.0, thresholds=None, **t["selected"])
    dump = lambda o, fp: json.dump(o, fp, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if not os.path.exists(R(OUT)):
        with open(R(OUT), "w") as fp:
            dump(res, fp)
    # ---- 웹캠 모델 목록
    mp = os.path.join(ROOT, "..", "webcam", "models.json")
    M = json.load(open(R(mp)))
    if not any(m["key"] == "final_v4" for m in M):
        f = res["final"]
        new = [dict(key="final_v4", label="새 후보 (독립셋까지 학습: c.384 + v.384 앙상블)", members=[dict(path=m["path"], w=m["w"]) for m in f["members"]],
                    method="soft", normal_bias=0.0, mode="argmax", smooth_s=f["smooth_s"], min_on_s=f["min_on_s"], min_off_s=f["min_off_s"],
                    note="E08: 기존 독립 평가셋(e01~e05)을 학습에 사용. 새 영상으로 평가 전."),
               dict(key="c_v4", label="c. 384 (독립셋까지 학습)", members=[dict(path=f"{V3}/{C}/best.pt")], method="soft", normal_bias=0.0, mode="argmax",
                    smooth_s=f["smooth_s"], min_on_s=f["min_on_s"], min_off_s=f["min_off_s"]),
               dict(key="v_v4", label="v. 384 (독립셋까지 학습)", members=[dict(path=f"{V3}/{V}/best.pt")], method="soft", normal_bias=0.0, mode="argmax",
                    smooth_s=f["smooth_s"], min_on_s=f["min_on_s"], min_off_s=f["min_off_s"])]
        i = next(k for k, m in enumerate(M) if m["key"] == "final_v3") + 1
        M = M[:i] + new + M[i:]
        with open(R(mp), "w") as fp:
            json.dump(M, fp, ensure_ascii=False, indent=2)

    def line(tag, m):
        print(f"  {tag:22s} F1 {m['macro_f1']:.3f} FPR {m['fpr']:.3f} FNR {m['fnr']:.3f} recall " + " ".join(f"{m['recall'][c]:.2f}" for c in ALL_CLASSES))
    print("e04 (추가 전)"); [line(k, v) for k, v in lo["before"].items()]
    print("e04 (e04 제외 학습 후)"); [line(k, v) for k, v in lo["after"].items() if isinstance(v, dict)]
    print("dev_new"); [line(k, v) for k, v in res["dev_new"].items()]
    print("ext AUROC", {k: round(v, 3) for k, v in res["ext_auroc"].items()})
    for k in ("no_stabilization", "selected_result"):
        s = res["temporal"][k]["segments"]
        print(k, s["detected"], "/", s["n_actual"], "false", s["false_events"], "pred", s["n_predicted"])
    print("temporal", t["selected"])


if __name__ == "__main__":
    main()

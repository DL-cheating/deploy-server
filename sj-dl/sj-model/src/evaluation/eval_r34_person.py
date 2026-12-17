"""독립평가셋 3 · 4라운드: 새 인물별 탐지 · 구분 (PROTOCOL.md '보조 지표'). eval_r34.py eval 이 저장한 로짓을 쓴다.

    ../.venv/bin/python src/evaluation/eval_r34_person.py
"""
import sys
import json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R  # noqa: E402
import eval_t1 as E
from common_v3 import decide, softmax_np
from eval_r34 import NAME

V3, C = E.V3, E.ALL_CLASSES
OUT = f"{V3}/{NAME}_eval/person.json"
FAM = [("E02b", "final_v3", "E02b_c_384", "E02b_v_384", json.load(open(R(f"{V3}/SELECTION.json")))["ensemble"]["w_c"]),
       ("E08", "final_v4", "E08_c_384_all", "E08_v_384_all", json.load(open(R(f"{V3}/SELECTION_v4.json")))["final"]["members"][0]["w"]),
       ("E10", "E10", "E10_c_384_ext2", "E10_v_384_ext2", None), ("E11", "E11", "E11_c_384_t1note", "E11_v_384_t1note", None),
       ("E12", "E12", "E12_c_384_t1v5", "E12_v_384_t1v5", None)]


def auc(s, pos):
    a, b = s[pos], s[~pos]
    return float(((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean())) if len(a) and len(b) else None


def models():
    """이름 -> (예측, 경고 점수 = 1 - 정상 확률)"""
    out = {}
    q = softmax_np(E.infer(f"{V3}/R_N16", NAME, "models/v2/N16_convnext_ft_s5_crop224_r4/best.pt"))
    out["final_v2"] = np.asarray(decide(q, "argmax", 1.3)), 1 - q[:, 0]
    for f, ens, c, v, w in FAM:
        lc, lv = E.infer(f"{V3}/{c}", NAME), E.infer(f"{V3}/{v}", NAME)
        if w is None:
            dc, dy = E.load_set(f"{V3}/{c}", "dev_new")
            w = E.class_weights(dc, E.load_set(f"{V3}/{v}", "dev_new")[0], dy)
        w = np.array(w)
        mix = E.combine_logits([lc, lv], "soft", [w, 1 - w])
        for n, l in ((f + " c.", lc), (f + " v.", lv)):
            out[n] = l.argmax(1), 1 - softmax_np(l)[:, 0]
        out[ens] = mix.argmax(1), 1 - mix[:, 0] / mix.sum(1)
        assert (mix >= 0).all(), "앙상블 출력이 확률이 아님"
    return out


def main():
    rows = E.read_index(NAME)
    y = np.array([5 if r["label"] == "under_desk" else C.index(r["label"]) for r in rows])
    who, vid = np.array([r["student_id"] for r in rows]), np.array([r["video"] for r in rows])
    t = np.array([float(r["time_s"]) for r in rows])
    ev = np.full(len(y), -1); n = 0      # 장면: 같은 사람 · 라벨, 1.5초 이내로 이어진 크롭
    for k in sorted(set(zip(vid, who, y))):
        if k[2] == 0:
            continue
        q = np.where((vid == k[0]) & (who == k[1]) & (y == k[2]))[0]
        q = q[np.argsort(t[q])]
        for j, i in enumerate(q):
            n += j == 0 or t[i] - t[q[j - 1]] > 1.5
            ev[i] = n - 1
    res = {}
    for name, (p, s) in models().items():
        al, hit = p > 0, y > 0
        named = (y > 0) & (y < 5)
        typ = {C[k]: [int((p[y == k] == k).sum()), int((y == k).sum())] for k in range(1, 5) if (y == k).any()}
        per = {}
        for w in "ABCDE":
            m = who == w
            d, f = float(al[m & hit].mean()), float(al[m & ~hit].mean())
            per[w] = dict(detect=d, fpr=f, gap=d - f, auc=auc(s[m], hit[m]), type_ok=[int((p == y)[m & named].sum()), int((m & named).sum())])
        caught = [al[ev == e].mean() >= 0.5 for e in range(n)]
        evy = [y[ev == e][0] for e in range(n)]
        res[name] = dict(detect=float(al[hit].mean()), fpr=float(al[~hit].mean()), auc=auc(s, hit), type_recall_mean=float(np.mean([a / b for a, b in typ.values()])),
                         type_given_alert=float((p == y)[named & al].mean()) if (named & al).any() else None, type=typ, person=per,
                         events={(C + ["under_desk"])[k]: [int(sum(c for c, e in zip(caught, evy) if e == k)), evy.count(k)] for k in range(1, 6) if k in evy},
                         confusion=[[int(((y == a) & (p == b)).sum()) for b in range(5)] for a in range(6)])
    json.dump(res, open(R(OUT), "w"), ensure_ascii=False, indent=1)
    for name, d in res.items():
        g = [x["gap"] for x in d["person"].values()]
        print(f"{name:9s} 탐지 {d['detect']:.2f} 오탐 {d['fpr']:.2f} AUROC {d['auc']:.2f} | 구분(종류평균) {d['type_recall_mean']:.2f} 경고중정답 {d['type_given_alert'] or 0:.2f} | 사람별 차이 최저 {min(g):+.2f} "
              + " ".join(f"{w}:{x['detect']:.2f}/{x['fpr']:.2f}/{x['auc']:.2f}" for w, x in d["person"].items()) + f" | 종류 {d['type']} | 장면 {d['events']}")


if __name__ == "__main__":
    assert os.path.exists(R(f"{V3}/{NAME}_eval/results.json")), "먼저 eval_r34.py eval"
    main()

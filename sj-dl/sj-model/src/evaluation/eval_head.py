"""고개 돌림 · 두리번만 판단하는 평가 (사용자 지시 2026-12-16). 규칙: models/v3/PROTOCOL.md '고개 돌림 전용 평가'. 학습에 쓰지 않는다.
모델은 그대로 5클래스이고, 출력이 looking_around 일 때만 경고로 본다(다른 클래스 출력은 경고 아님).

    ../.venv/bin/python src/evaluation/eval_head.py build | eval
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R  # noqa: E402
import eval_r34 as M

IDX = {"evr34h1": ("sj-data/eval_r34/segments_v5.csv", M.VID, M.SEAT), "evr2h1": ("sj-data/eval_r2/segments_v5.csv", M.R2[2], M.R2[3])}


def build():
    for n, a in IDX.items():
        M.build(n, *a)


def stat(y, p, s, who, vid, t):
    from eval_r34_person import auc
    d = dict(recall=float(p[y].mean()), fpr=float(p[~y].mean()), auc=auc(s, y), n=[int(p[y].sum()), int(y.sum()), int(p[~y].sum()), int((~y).sum())])
    d["bal"] = (d["recall"] + 1 - d["fpr"]) / 2
    ev = [0, 0]   # 장면: 같은 사람, 1초 이내로 이어진 두리번 크롭. 절반 이상 경고면 잡음
    for k in sorted(set(zip(vid[y], who[y]))):
        q = np.where(y & (vid == k[0]) & (who == k[1]))[0]; q = q[np.argsort(t[q])]
        for g in np.split(q, np.where(np.diff(t[q]) > 1.0)[0] + 1):
            ev[0] += int(p[g].mean() >= 0.5); ev[1] += 1
    d["events"] = ev
    return d


def evaluate():
    import eval_r34_person as H
    E, res = H.E, {}
    for idx in IDX:
        H.NAME = idx
        rows = E.read_index(idx)
        assert set(r["label"] for r in rows) == {"normal", "looking_around"}
        y = np.array([r["label"] == "looking_around" for r in rows]); who = np.array([r["student_id"] for r in rows])
        vid = np.array([r["video"] for r in rows]); t = np.array([float(r["time_s"]) for r in rows])
        for n, (p, s) in models(H, idx).items():
            for v in sorted(set(vid)):
                m = vid == v; res.setdefault(n, {})[v] = stat(y[m], p[m], s[m], who[m], vid[m], t[m])
            if idx == "evr34h1":
                res[n]["r3+r4"] = stat(y, p, s, who, vid, t)
                res[n]["person"] = {w: [int(p[y & (who == w)].sum()), int((y & (who == w)).sum()), int(p[~y & (who == w)].sum()), int((~y & (who == w)).sum())] for w in "ABCDE"}
    for d in res.values():
        d["S"] = (d["r3"]["bal"] + d["r4"]["bal"]) / 2
    os.makedirs(R(f"{H.V3}/evr34h1_eval"), exist_ok=True)
    json.dump(res, open(R(f"{H.V3}/evr34h1_eval/results.json"), "w"), ensure_ascii=False, indent=1)
    for n, d in sorted(res.items(), key=lambda kv: -kv[1]["S"]):
        print(f"{n:9s} S={d['S']:.3f} | " + " | ".join(f"{v} 재현 {d[v]['recall']:.2f} 오탐 {d[v]['fpr']:.2f} AUROC {d[v]['auc']:.2f} 장면 {d[v]['events']} {d[v]['n']}" for v in ("r3+r4", "r3", "r4", "r2")) + f" | 사람 {d['person']}")


def models(H, idx):
    """이름 -> (두리번 판정, 두리번 확률)"""
    from common_v3 import decide, softmax_np
    E, V3 = H.E, H.V3
    q = softmax_np(E.infer(f"{V3}/R_N16", idx, "models/v2/N16_convnext_ft_s5_crop224_r4/best.pt"))
    out = {"final_v2": (np.asarray(decide(q, "argmax", 1.3)) == 3, q[:, 3])}
    for f, ens, c, v, w in H.FAM:
        lc, lv = E.infer(f"{V3}/{c}", idx), E.infer(f"{V3}/{v}", idx)
        if w is None:
            dc, dy = E.load_set(f"{V3}/{c}", "dev_new")
            w = E.class_weights(dc, E.load_set(f"{V3}/{v}", "dev_new")[0], dy)
        w = np.array(w)
        for n, p in ((f + " c.", softmax_np(lc)), (f + " v.", softmax_np(lv)), (ens, E.combine_logits([lc, lv], "soft", [w, 1 - w]))):
            out[n] = p.argmax(1) == 3, p[:, 3]
        print("done", idx, f, flush=True)
    return out


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()

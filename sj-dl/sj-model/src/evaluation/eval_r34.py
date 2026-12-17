"""독립평가셋 3 · 4라운드 평가와 최종 모델 선정 (규칙: models/v3/PROTOCOL.md '최종 모델 선정'). 학습에 쓰지 않는다.

    ../.venv/bin/python src/evaluation/eval_r34.py build
    ../.venv/bin/python src/evaluation/eval_r34.py eval
"""
import csv, json, os, sys
from collections import Counter
import cv2
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R  # noqa: E402
import prepare_t1 as P

NAME = "evr34v7"   # v3 + "고개가 돌아가면 두리번", 정면 보기 정상, 책상 아래 손 제외 (예측을 본 뒤의 수정)
SEGS = "sj-data/eval_r34/segments_v7.csv"
P.CLASSES = P.CLASSES + ("under_desk",)   # 평가 전용 표시: 어떤 경고든 내면 맞힘
R2 = ("evr2v6", "sj-data/eval_r2/segments_v6.csv", dict(r2="../sj-data/독립평가셋/2라운드.mp4"),
      dict(r2=dict(s1=(575, 750, 230), s2=(815, 510, 170), s3=(945, 390, 125), s4=(1460, 540, 165), s5=(1570, 720, 210))))
VID = dict(r3="../sj-data/독립평가셋/3라운드.mp4", r4="../sj-data/독립평가셋/4라운드.mp4")
SEAT = dict(r3=dict(C=(590, 690, 200), A=(800, 520, 150), E=(925, 400, 110), D=(1415, 540, 160), B=(1545, 820, 230)),   # 중심 · 허용 거리(px)
            r4=dict(E=(790, 540, 140), D=(915, 380, 110), B=(1345, 400, 120), A=(1430, 530, 150), C=(1575, 800, 220)))


def build(NAME=NAME, SEGS=SEGS, VID=VID, SEAT=SEAT):
    from common_v3 import PersonDetector
    from prepare_v3 import save_crop
    out = f"sj-data/v3_cache/{NAME}_index.csv"
    assert not os.path.exists(R(out)), "이미 있음"
    segs = list(csv.DictReader(open(R(SEGS), encoding="utf-8")))
    det, rows, miss = PersonDetector(), [], Counter()
    os.makedirs(R(f"sj-data/v3_cache/{NAME}"), exist_ok=True)
    for v, seats in SEAT.items():
        for i, t, im in P.frames(VID[v], P.ALERT_FPS):
            grid = abs(t / 2 - round(t / 2)) < 0.05 + 1e-6
            want = {p: lab for p in seats if t >= 1.0 and (lab := P.label_at(segs, v, p, t)) and (lab[0] != "normal" or grid)}
            slow = abs(t - round(t)) < 0.1 + 1e-6   # 1 fps
            want = {p: lab for p, lab in want.items() if slow or not (lab[0] == "under_desk" or (lab[0] == "phone_use" and lab[1] == "medium"))}
            if not want:
                continue
            pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            boxes = det.boxes(pil)
            best = {}
            for b in boxes:   # 박스마다 가장 가까운 자리에만 배정 (앞 · 뒤 사람 혼동 방지)
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                d, p = min((np.hypot(cx - x, cy - y) / r, q) for q, (x, y, r) in seats.items())
                if d < 1 and b[3] - b[1] > 0.6 * seats[p][2] and (p not in best or d < best[p][0]):
                    best[p] = (d, b)
            for p, lab in want.items():
                if p not in best:
                    miss[(v, p, lab[0])] += 1
                    continue
                b = best[p][1]
                f = f"sj-data/v3_cache/{NAME}/{v}_{p}_f{i:05d}.jpg"
                rb = save_crop(pil, b[:4], f)
                rows.append(dict(path=f, label=lab[0], student_id=p, confidence=lab[1], video=v, seat=p, frame=i, time_s=round(t, 2),
                                 x0=rb[0], y0=rb[1], x1=rb[2], y1=rb[3], box_h=b[3] - b[1], cue=lab[2]["cue"] if lab[2] else ""))
        print(v, len(rows), flush=True)
    with open(R(out), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("missed", dict(miss)); print(Counter((r["video"], r["label"]) for r in rows)); print(Counter((r["video"], r["student_id"], r["label"]) for r in rows))


def evaluate():
    import eval_t1 as E
    from common_v3 import decide, softmax_np
    V3, C = E.V3, E.ALL_CLASSES
    sel3 = json.load(open(R(f"{V3}/SELECTION.json")))["ensemble"]["w_c"]
    sel4 = json.load(open(R(f"{V3}/SELECTION_v4.json")))["final"]["members"][0]["w"]
    fam = [("E02b", "final_v3", "E02b_c_384", "E02b_v_384", sel3), ("E08", "final_v4", "E08_c_384_all", "E08_v_384_all", sel4),
           ("E10", "E10", "E10_c_384_ext2", "E10_v_384_ext2", None), ("E11", "E11", "E11_c_384_t1note", "E11_v_384_t1note", None),
           ("E12", "E12", "E12_c_384_t1v5", "E12_v_384_t1v5", None)]

    def preds(idx):
        out = {}
        lg = E.infer(f"{V3}/R_N16", idx, "models/v2/N16_convnext_ft_s5_crop224_r4/best.pt")
        out["final_v2"] = np.asarray(decide(softmax_np(lg), "argmax", 1.3))
        for f, ens, c, v, w in fam:
            lc, lv = E.infer(f"{V3}/{c}", idx), E.infer(f"{V3}/{v}", idx)
            if w is None:
                dc, dy = E.load_set(f"{V3}/{c}", "dev_new")
                w = E.class_weights(dc, E.load_set(f"{V3}/{v}", "dev_new")[0], dy)
            w = np.array(w)
            out[f + " c."], out[f + " v."] = lc.argmax(1), lv.argmax(1)
            out[ens] = E.combine_logits([lc, lv], "soft", [w, 1 - w]).argmax(1)
            print("done", idx, f, flush=True)
        return out

    def score(y, p):
        cm = np.zeros((6, 5), int)
        for a, b in zip(y, p):
            cm[a, b] += 1
        rec = [(cm[k, k] if k < 5 else cm[k, 1:].sum()) / cm[k].sum() if cm[k].sum() else None for k in range(6)]
        al = [r for r in rec[1:] if r is not None]
        fpr = 1 - rec[0]
        return dict(S=(np.mean(al) + 1 - fpr) / 2, alert_recall=float(np.mean(al)), fpr=float(fpr), fnr=float((p[y > 0] == 0).mean()),
                    macro=float(np.mean([r for r in rec if r is not None])), recall=rec, confusion=cm.tolist())
    res = {}
    for idx in (NAME, R2[0]):
        rows = E.read_index(idx)
        y = np.array([5 if r["label"] == "under_desk" else C.index(r["label"]) for r in rows]); vid = np.array([r["video"] for r in rows])
        low = np.array([r["confidence"] for r in rows]); who = np.array([r["student_id"] for r in rows])
        pr = preds(idx); pr["(전부 정상)"] = np.zeros(len(y), int)
        for n, p in pr.items():
            d = res.setdefault(n, {})
            for v in sorted(set(vid)):
                d[v] = score(y[vid == v], p[vid == v])
            if idx == NAME:
                d["all"] = score(y, p); d["S"] = (d["r3"]["S"] + d["r4"]["S"]) / 2
                d["visible"] = {f"{C[k]}_{c}": [int((p[q] == k).sum()), int(q.sum())] for k in (1, 4) for c in ("high", "medium", "low") if (q := (y == k) & (low == c)).any()}
                d["person"] = {s: {(C + ["under_desk"])[k]: [int((p[q] == k).sum() if k < 5 else (p[q] > 0).sum()), int(q.sum())] for k in range(6) if (q := (who == s) & (y == k)).any()} for s in "ABCDE"}
    os.makedirs(R(f"{V3}/{NAME}_eval"), exist_ok=True)
    json.dump(res, open(R(f"{V3}/{NAME}_eval/results.json"), "w"), ensure_ascii=False, indent=1, default=float)
    f = lambda r: "[" + " ".join("  - " if x is None else f"{x:.2f}" for x in r) + "]"
    for n, d in sorted(res.items(), key=lambda kv: -kv[1]["S"]):
        print(f"{n:12s} S={d['S']:.3f} | " + " | ".join(f"{v} S={d[v]['S']:.3f} 부정재현={d[v]['alert_recall']:.3f} FPR={d[v]['fpr']:.3f} FNR={d[v]['fnr']:.3f} {f(d[v]['recall'])}" for v in ("r3", "r4", "r2")))


if __name__ == "__main__":
    {"build": lambda: (build(), build(*R2)), "eval": evaluate}[sys.argv[1]]()

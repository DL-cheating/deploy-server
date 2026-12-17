"""독립평가셋 2라운드.mp4 (학습에 없는 5명) 평가. 이 영상은 절대 학습에 쓰지 않는다.

    ../.venv/bin/python src/evaluation/eval_r2.py build v1                    # segments_v1.csv → 크롭 + v3_cache/evr2v1_index.csv
    ../.venv/bin/python src/evaluation/eval_r2.py eval v1 [c_exp v_exp]       # 생략하면 final_v3
라벨 규칙 · 샘플링은 T1 과 같음(경고 5 fps, 정상 2초 간격, 경고 앞뒤 0.4초 제외).
"""
import csv, json, os, sys
from collections import Counter
import cv2
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R  # noqa: E402
import prepare_t1 as P

VIDEO = "../sj-data/독립평가셋/2라운드.mp4"
D = "sj-data/eval_r2"
SEAT = dict(s1=(575, 750, 230), s2=(815, 510, 170), s3=(945, 390, 125), s4=(1460, 540, 165), s5=(1570, 720, 210))  # 중심 · 허용 거리(px)


def build(ver):
    from common_v3 import PersonDetector
    from prepare_v3 import save_crop
    name = f"evr2{ver}"
    out = f"sj-data/v3_cache/{name}_index.csv"
    assert not os.path.exists(R(out)), "이미 있음"
    segs = list(csv.DictReader(open(R(f"{D}/segments_{ver}.csv"), encoding="utf-8")))
    os.makedirs(R(f"sj-data/v3_cache/{name}"), exist_ok=True)
    det, rows, miss = PersonDetector(), [], Counter()
    for i, t, im in P.frames(VIDEO, P.ALERT_FPS):
        grid = abs(t / 2 - round(t / 2)) < 0.05 + 1e-6
        want = {}
        for p in SEAT:
            lab = P.label_at(segs, "r2", p, t)
            if t >= 1.0 and lab and (lab[0] != "normal" or grid):
                want[p] = lab
        if not want:
            continue
        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        boxes = det.boxes(pil)
        for p, lab in want.items():
            cx, cy, r = SEAT[p]
            c = [(((b[0] + b[2]) / 2 - cx) ** 2 + ((b[1] + b[3]) / 2 - cy) ** 2, j) for j, b in enumerate(boxes) if b[3] - b[1] > r * 0.7]
            c = [x for x in c if x[0] < (r * 0.75) ** 2]
            if not c:
                miss[(p, lab[0])] += 1
                continue
            b = boxes[min(c)[1]]
            f = f"sj-data/v3_cache/{name}/{p}_f{i:05d}.jpg"
            rb = save_crop(pil, b[:4], f)
            rows.append(dict(path=f, label=lab[0], student_id=p, confidence=lab[1], video="evr2", seat=p, frame=i, time_s=round(t, 2),
                             x0=rb[0], y0=rb[1], x1=rb[2], y1=rb[3], box_h=b[3] - b[1], cue=lab[2]["cue"] if lab[2] else ""))
    with open(R(out), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "missed", dict(miss)); print(Counter((r["student_id"], r["label"]) for r in rows))


def evaluate(ver, pair):
    os.environ["T1_INDEX"] = f"evr2{ver}"
    import eval_t1 as E
    rows = E.read_index(E.IDX)
    y = np.array([E.ALL_CLASSES.index(r["label"]) for r in rows])
    who = np.array([r["student_id"] for r in rows])
    subs = {"all": np.ones(len(y), bool), **{p: who == p for p in SEAT}}
    c, v = pair or ("E02b_c_384", "E02b_v_384")
    lc, lv = E.infer(f"{E.V3}/{c}", E.IDX), E.infer(f"{E.V3}/{v}", E.IDX)
    if pair:
        dc, dy = E.load_set(f"{E.V3}/{c}", "dev_new")
        w = E.class_weights(dc, E.load_set(f"{E.V3}/{v}", "dev_new")[0], dy)
        name = c + "+" + v
    else:
        w, name = json.load(open(R(f"{E.V3}/SELECTION.json")))["ensemble"]["w_c"], "final_v3"
    w = np.array(w)
    for n, pr in ((c, lc.argmax(1)), (v, lv.argmax(1)), (name, E.combine_logits([lc, lv], "soft", [w, 1 - w]).argmax(1))):
        res = E.report(n, y, pr, rows, subs)
        print("   confusion(행=정답)", res["all"]["confusion"])
    np.save(R(f"{E.OUT}/{name}_pred.npy"), pr)


if __name__ == "__main__":
    build(sys.argv[2]) if sys.argv[1] == "build" else evaluate(sys.argv[2], sys.argv[3:5] if len(sys.argv) > 4 else None)

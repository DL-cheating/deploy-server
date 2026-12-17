"""v3 평가용 캐시 준비 (원본은 읽기만 함, 결과는 sj-data/v3_cache/ 에 새로 저장).

    ../.venv/bin/python src/preprocessing/prepare_v3.py ext     # 외부 교실(Roboflow Exam Normal Behavior) 라벨 박스 크롭 3,000개 (cheating 전부 + 정상 무작위)
    ../.venv/bin/python src/preprocessing/prepare_v3.py indep   # 독립 평가셋 3,046개 (기존 eval_independent.py 가 저장한 검출 박스 재사용)
    ../.venv/bin/python src/preprocessing/prepare_v3.py seq     # 신규 교실 val·test 짝(s3~s6)의 시간 순 크롭 전체 + 사람 박스 (연속 프레임 실험용)

캐시 이미지는 '사람 박스 + 기존 여백' 영역(= person 뷰)이고 index 에 그 안에서의 사람 박스 좌표를 적어 둔다.
upper / hands 뷰는 이 영역의 부분이므로 캐시에서 그대로 다시 잘라 쓸 수 있다.

용도 구분 (notes.md 8.1): ext = 다른 교실 일반화 확인(보조 선정 기준), seq = 연속 프레임 파라미터 선정,
indep = **최종 보고 전용 — 학습·가중치 선정·임계값 최적화에 쓰지 않는다.**
"""
import csv
import json
import os
import random
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
os.chdir(ROOT)
from common_v3 import VIEWS  # noqa: E402

CACHE = "sj-data/v3_cache"
SJDATA = os.path.normpath(os.path.join(ROOT, "..", "..", "sj-data", "output"))


def person_region(box, W, H):
    v = VIEWS["person"]
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return (max(0, int(x0 + v["x"][0] * w)), max(0, int(y0 + v["y"][0] * h)),
            min(W, int(x0 + v["x"][1] * w)), min(H, int(y0 + v["y"][1] * h)))


def save_crop(im, box, path):
    a, b, c, d = person_region(box, *im.size)
    im.crop((a, b, c, d)).save(R(path), quality=95)
    return [round(box[0] - a), round(box[1] - b), round(box[2] - a), round(box[3] - b)]


def write_csv(path, rows):
    with open(R(path), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ext():
    from eval_external_exam import gt_boxes, read_items
    out = f"{CACHE}/ext"
    os.makedirs(R(out), exist_ok=True)
    allb = []
    items = read_items()
    sizes = {}
    for fi, r in enumerate(items):
        with Image.open(R(r["img"])) as im:
            sizes[fi] = im.size
        for g in gt_boxes(r, *sizes[fi]):
            allb.append((fi, g))
    rng = random.Random(0)
    pos = [x for x in allb if x[1]["y"] == 1]
    neg = [x for x in allb if x[1]["y"] == 0]
    sel = pos + rng.sample(neg, 3000 - len(pos))
    sel.sort(key=lambda x: x[0])
    rows, cur, im = [], None, None
    for n, (fi, g) in enumerate(sel):
        if fi != cur:
            im, cur = Image.open(R(items[fi]["img"])).convert("RGB"), fi
        f = f"{out}/{n:05d}.jpg"
        rb = save_crop(im, g["box"], f)
        rows.append(dict(path=f, y=g["y"], video=items[fi]["video"], frame=items[fi]["frame"], x0=rb[0], y0=rb[1], x1=rb[2], y1=rb[3],
                         box_h=round(g["box"][3] - g["box"][1])))
    write_csv(f"{CACHE}/ext_index.csv", rows)
    print("ext", len(rows), "cheating", len(pos))


def indep():
    src = "sj-data/independent_eval"
    out = f"{CACHE}/indep"
    os.makedirs(R(out), exist_ok=True)
    with open(R(f"{src}/labels.csv"), encoding="utf-8-sig") as fp:
        lab = list(csv.DictReader(fp))
    boxes = json.load(open(R("models/v2/independent_eval/det_boxes.json")))
    assert len(lab) == len(boxes)
    rows, cur, im = [], None, None
    for i, (r, b) in enumerate(zip(lab, boxes)):
        if b is None:
            continue
        if r["frame_file"] != cur:
            im, cur = Image.open(R(f"{src}/{r['frame_file']}")).convert("RGB"), r["frame_file"]
        f = f"{out}/{i:05d}.jpg"
        rb = save_crop(im, b, f)
        rows.append(dict(path=f, row=i, label=r["label"], student_id=r["student_id"], confidence=r["confidence"], time_s=r["time_s"],
                         x0=rb[0], y0=rb[1], x1=rb[2], y1=rb[3], box_h=round(b[3] - b[1])))
    write_csv(f"{CACHE}/indep_index.csv", rows)
    print("indep", len(rows), "of", len(lab))


def seq():
    from common_v3 import PersonDetector
    det = PersonDetector()
    with open(R(f"{SJDATA}/labels/labels.csv"), encoding="utf-8-sig") as fp:
        lab = [r for r in csv.DictReader(fp)]
    split = {"s3": "val", "s4": "val", "s5": "test", "s6": "test"}
    rows = []
    for r in lab:
        vs = r["video_stem"].split("_")[2:]           # 영상에 나온 피험자 (s5 / s5,s6 ...)
        pair = {"s1": "P12", "s2": "P12", "s3": "P34", "s4": "P34", "s5": "P56", "s6": "P56", "s7": "P78", "s8": "P78"}[vs[0]]
        if pair not in ("P34", "P56"):
            continue
        p = os.path.join(SJDATA, r["crop_path"])
        im = Image.open(R(p)).convert("RGB")
        b = det.choose(det.boxes(im), *im.size, rule="center")   # 신규 학습 이미지와 같은 규칙(중앙에 가까운 큰 사람)
        rows.append(dict(path=p, split="val" if pair == "P34" else "test", video=r["video_stem"], side=r["side"], subject=r["subject_id"],
                         t=r["time_sec"], label=r["label"], status=r["status"], extra=r["extra_labels"],
                         x0=b[0] if b else "", y0=b[1] if b else "", x1=b[2] if b else "", y1=b[3] if b else "", found=int(b is not None)))
        if len(rows) % 100 == 0:
            print(len(rows), flush=True)
    os.makedirs(R(CACHE), exist_ok=True)
    write_csv(f"{CACHE}/seq_index.csv", rows)
    print("seq", len(rows))


if __name__ == "__main__":
    {"ext": ext, "indep": indep, "seq": seq}[sys.argv[1]]()

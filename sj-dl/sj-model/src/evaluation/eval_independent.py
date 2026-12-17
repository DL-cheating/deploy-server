"""독립 평가셋(sj-data/independent_eval) 평가 — 학습·모델 선정에 사용 금지.

데이터: 교실 고정 카메라 영상 1개, 새 인물 5명(e01~e05), 초당 2프레임, 사람별 라벨(5개 행동) + 학생 ID.
  labels.csv 1행 = (프레임, 학생). 라벨은 segments.csv(본인 기록 + 화면 판독)에서 생성. confidence=high 는 화면으로도 확인된 것.
방식: 배포 파이프라인과 동일 — 전체 프레임에서 사람 검출(Faster R-CNN R50-FPN v2, 긴 변 800) → 학생 자리 영역과 1:1 매칭
      → crop_person 여백 규칙으로 잘라 분류. 매칭 실패(검출 실패)는 따로 집계하고 점수에서 제외.
지표: 정상 오탐률(FPR)·경고 미탐률(FNR)·5클래스 macro-F1(passing 은 화면으로 확인된 표본이 적어 high 에서는 수치가 불안정)·학생별·행동 구간별.
      주 지표는 conf=high 부분집합(정상 전체 + 화면으로 확인된 경고).

    ../.venv/bin/python src/evaluation/eval_independent.py            # -> models/v2/independent_eval/
"""
import collections
import csv
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
os.chdir(ROOT)
from operating_point_v2 import apply_bias  # noqa: E402
from train_v1 import build_transforms  # noqa: E402
from train_v2 import ALL_CLASSES, DEV, crop_person, load_ckpt_v2, softmax  # noqa: E402

DATA = "sj-data/independent_eval"
OUT = "models/v2/independent_eval"
MODELS = {  # key: (checkpoint, normal_bias, 설명)
    "FINAL": ("models/v2/N16_convnext_ft_s5_crop224_r4/best.pt", 1.3, "최종 모델 = N16 + 판정 기준 b=1.3"),
    "N16": ("models/v2/N16_convnext_ft_s5_crop224_r4/best.pt", 0.0, "N16 가중치, b=0"),
    "N13": ("models/v2/N13_convnext_oldnew_crop224_r4/best.pt", 0.0, "c. 크롭·신규x4"),
    "N20": ("models/v2/N20_convnext_ft_s5_crop224_r4_seed7/best.pt", 0.0, "N16 설정 seed 7"),
    "N04": ("models/v2/N04_convnext_oldnew/best.pt", 0.0, "c. 기존+신규"),
    "N18": ("models/v2/N18_vit_ft_s5_crop224_r4/best.pt", 0.0, "v. FT"),
    "N00c": ("models/s5_convnext_t/best.pt", 0.0, "기존 Stage 5 c."),
}
MARGINS = (0.25, 0.12, 0.08)
EVAL4 = list(ALL_CLASSES)   # 5개 클래스 전부 (normal + 경고 4종)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def read_labels():
    with open(R(f"{DATA}/labels.csv"), encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


@torch.no_grad()
def run():
    import torchvision
    from torchvision.transforms.functional import to_tensor
    os.makedirs(R(OUT), exist_ok=True)
    ckpts = sorted({p for p, _, _ in MODELS.values()})
    nets = {}
    for p in ckpts:
        m, ck = load_ckpt_v2(p)
        assert ck["names"] == ALL_CLASSES
        nets[p] = (m, build_transforms(ck["img"], ck["resize"], "none")[1])
    wts = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    det = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=wts, box_score_thresh=0.5).eval().to(DEV)
    rows = read_labels()
    by_frame = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_frame[r["frame_file"]].append(i)
    logits = {p: np.full((len(rows), len(ALL_CLASSES)), np.nan, np.float32) for p in ckpts}
    dbox = [None] * len(rows)
    for n, (ff, idx) in enumerate(sorted(by_frame.items())):
        im = Image.open(R(f"{DATA}/{ff}")).convert("RGB")
        W, H = im.size
        s = min(1.0, 800 / max(W, H))
        o = det([to_tensor(im.resize((round(W * s), round(H * s))) if s < 1 else im).to(DEV)])[0]
        keep = (o["labels"] == 1) & (o["scores"] >= 0.5)
        dets = [tuple(v / s for v in b) for b in o["boxes"][keep].cpu().numpy().tolist()]
        seats = {i: tuple(float(rows[i][k]) for k in ("x1", "y1", "x2", "y2")) for i in idx}
        cand = sorted(((iou(sb, d), i, j) for i, sb in seats.items() for j, d in enumerate(dets)), reverse=True)
        ui, uj, crops, ok = set(), set(), [], []
        for v, i, j in cand:      # 자리 영역과 검출 박스 1:1 매칭 (IoU 큰 순, IoU>=0.2)
            if v < 0.2 or i in ui or j in uj:
                continue
            ui.add(i), uj.add(j)
            dbox[i] = dets[j]
            crops.append(crop_person(im, (*dets[j], 1), *MARGINS))
            ok.append(i)
        if ok:
            for p, (m, tf) in nets.items():
                logits[p][ok] = m(torch.stack([tf(c) for c in crops]).to(DEV)).float().cpu().numpy()
        if n % 100 == 0:
            print(f"{n}/{len(by_frame)} frames", flush=True)
    for p in ckpts:
        np.save(R(f"{OUT}/logits_{os.path.basename(os.path.dirname(p))}.npy"), logits[p])
    with open(R(f"{OUT}/det_boxes.json"), "w") as fp:
        json.dump([None if b is None else [round(v, 1) for v in b] for b in dbox], fp)


def metrics(y, pred):
    """y, pred: 클래스 인덱스 배열 (ALL_CLASSES 기준)."""
    nm, wr = y == 0, y != 0
    out = dict(n=int(len(y)), n_normal=int(nm.sum()), n_warning=int(wr.sum()),
               fpr=float((pred[nm] != 0).mean()) if nm.any() else None,
               fnr=float((pred[wr] == 0).mean()) if wr.any() else None,
               accuracy=float((pred == y).mean()) if len(y) else None)
    f1s, pc = [], {}
    for c in EVAL4:
        k = ALL_CLASSES.index(c)
        tp, fp, fn = ((pred == k) & (y == k)).sum(), ((pred == k) & (y != k)).sum(), ((pred != k) & (y == k)).sum()
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        pc[c] = dict(n=int((y == k).sum()), recall=float(tp / (tp + fn)) if tp + fn else None, f1=f1)
        if (y == k).any():
            f1s.append(f1)
    out["macro_f1_4"] = float(np.mean(f1s)) if f1s else None
    out["per_class"] = pc
    return out


def analyze():
    rows = read_labels()
    y = np.array([ALL_CLASSES.index(r["label"]) for r in rows])
    sid = np.array([r["student_id"] for r in rows])
    high = np.array([r["confidence"] == "high" for r in rows])
    t = np.array([float(r["time_s"]) for r in rows])
    not_pass = y != ALL_CLASSES.index("passing")
    # 행동 구간: 같은 학생·같은 라벨이 1초 이내 간격으로 이어진 묶음
    seg = np.zeros(len(rows), int)
    order = np.lexsort((t, sid))
    k = -1
    for a, b in zip([None] + list(order[:-1]), order):
        if a is None or sid[a] != sid[b] or y[a] != y[b] or t[b] - t[a] > 1.01:
            k += 1
        seg[b] = k
    res = {}
    for name, (p, b, desc) in MODELS.items():
        lg = np.load(R(f"{OUT}/logits_{os.path.basename(os.path.dirname(p))}.npy"))
        det = ~np.isnan(lg[:, 0])
        prob = np.zeros_like(lg)
        prob[det] = softmax(lg[det])
        if b:
            prob[det] = apply_bias(prob[det], b)
        pred = prob.argmax(1)
        base = det
        r = dict(desc=desc, normal_bias=b, detect_fail=float(1 - det.mean()),
                 all=metrics(y[base], pred[base]), high=metrics(y[base & high], pred[base & high]),
                 per_student={s: {kk: vv for kk, vv in metrics(y[base & (sid == s)], pred[base & (sid == s)]).items()
                                  if kk in ("n_normal", "n_warning", "fpr", "fnr")} for s in sorted(set(sid))},
                 confusion_high={ALL_CLASSES[i]: {ALL_CLASSES[j]: int(((y == i) & (pred == j) & base & high).sum())
                                                  for j in range(5)} for i in range(5)})
        # 구간 단위: 경고 구간에서 한 프레임이라도 경고로 판단하면 탐지 / 절반 이상이면 다수 탐지
        hit_any, hit_maj, n_seg = 0, 0, 0
        for s in np.unique(seg[det & (y != 0)]):
            mk = (seg == s) & det
            w = (pred[mk] != 0).mean()
            n_seg += 1
            hit_any += w > 0
            hit_maj += w >= 0.5
        r["warning_segments"] = dict(n=n_seg, detected_any=int(hit_any), detected_majority=int(hit_maj))
        res[name] = r
    with open(R(f"{OUT}/results.json"), "w") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)
    f = lambda v: "  -  " if v is None else f"{v:.3f}"
    print(f"표본 {len(rows)} (정상 {(y == 0).sum()}, 경고 {(y != 0).sum()}, 그중 high {((y != 0) & high).sum()})")
    print("model   det실패 | high: FPR   FNR   mF1(5) | all: FPR   FNR   mF1(5) | 구간(any/과반/전체) | recall(high) note pass look phone")
    for k, r in res.items():
        h, a, sg = r["high"], r["all"], r["warning_segments"]
        rc = [f(h["per_class"][c]["recall"]) for c in EVAL4[1:]]
        print(f"{k:6s}  {r['detect_fail']:.3f}  |      {f(h['fpr'])} {f(h['fnr'])} {f(h['macro_f1_4'])}  |"
              f"     {f(a['fpr'])} {f(a['fnr'])} {f(a['macro_f1_4'])}  |  {sg['detected_any']}/{sg['detected_majority']}/{sg['n']}"
              f"  | {' '.join(rc)}")
    print("\n학생별 FPR / FNR (전체 라벨)")
    for k, r in res.items():
        print(f"{k:6s} " + "  ".join(f"{s}:{f(v['fpr'])}/{f(v['fnr'])}" for s, v in r["per_student"].items()))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "analyze":
        run()
    analyze()

"""외부 교실 데이터셋(Roboflow 'Exam Normal Behavior' v1, YOLOv8 형식) 독립 평가 — 학습에는 사용하지 않음.

데이터: sj-data/Exam Normal Behavior.v1i.yolov8 (1)/{train,valid,test}/{images,labels}
  - 원본 영상 3개(IMG_3485·IMG_4719·IMG_9313)에서 뽑은 교실 전체 프레임 800장, 사람마다 박스 + 라벨
    (0 = cheating, 1 = not_cheating). Roboflow 의 train/valid/test 는 같은 영상의 프레임이 섞여 있어 무시하고 전체를 평가에만 씀.
  - 라벨은 이진 → 우리 5개 행동 출력은 '정상' vs '경고(쪽지·건네기·두리번·휴대폰)' 로 묶어 비교.
    not_cheating 을 경고로 판단 = 오탐(FP), cheating 을 정상으로 판단 = 미탐(FN).

크롭 방식 (둘 다 학습·추론과 같은 crop_person 여백 규칙):
  A. label  : 라벨 박스 + 여백 → 라벨이 있는 모든 사람 평가 (분류기만의 성능)
  B. detect : 우리 사람 검출기(Faster R-CNN R50-FPN v2, 긴 변 800 — predict_v2 와 동일)로 찾은 박스를 라벨 박스와 1:1 매칭
              (IoU ≥ 0.25 그리고 라벨 박스의 70% 이상이 검출 박스 안) → 실제 배포 파이프라인 성능 + 검출 실패율

판정 기준값 보정 (사전 규칙, 결과 보기 전에 고정): 영상 하나를 보정용으로 두고(leave-one-video-out),
  그 영상에서 정상 오탐률 ≤ 10% 를 만족하는 가장 작은 b (−1.0~3.0, 0.1 간격; 없으면 3.0)를 골라 나머지 두 영상에 적용.
  주의: 세 영상은 같은 반을 찍은 것으로 보여 같은 학생이 겹침 → 보정 결과는 낙관적일 수 있음.

    ../.venv/bin/python src/evaluation/eval_external_exam.py            # -> models/v2/external_exam/
"""
import collections
import csv
import json
import os
import re
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R, rlistdir  # noqa: E402
os.chdir(ROOT)
from operating_point_v2 import B_GRID, apply_bias  # noqa: E402
from train_v1 import build_transforms  # noqa: E402
from train_v2 import ALL_CLASSES, DEV, crop_person, load_ckpt_v2, softmax  # noqa: E402

DATA = "sj-data/Exam Normal Behavior.v1i.yolov8 (1)"
OUT = "models/v2/external_exam"
PAT = re.compile(r"^(?P<src>.+?)-(?P<fr>\d+)_jpg\.rf\.[0-9a-f]+\.jpg$")
MODELS = {  # key: (checkpoint, 설명)
    "N16": ("models/v2/N16_convnext_ft_s5_crop224_r4/best.pt", "최종 모델 가중치 (b 는 분석 때 적용)"),
    "N13": ("models/v2/N13_convnext_oldnew_crop224_r4/best.pt", "c. 크롭·신규x4 (비교 후보)"),
    "N20": ("models/v2/N20_convnext_ft_s5_crop224_r4_seed7/best.pt", "N16 설정 seed 7"),
    "N04": ("models/v2/N04_convnext_oldnew/best.pt", "EXP_04 c. 기존+신규"),
    "N18": ("models/v2/N18_vit_ft_s5_crop224_r4/best.pt", "v. FT (N19 앙상블 구성원)"),
    "N00c": ("models/s5_convnext_t/best.pt", "기존 Stage 5 c."),
}
MARGINS = (0.25, 0.12, 0.08)


def read_items():
    rows = []
    for sp in ("train", "valid", "test"):
        for f in sorted(rlistdir(f"{DATA}/{sp}/images")):
            m = PAT.match(f)
            rows.append(dict(video=m.group("src"), frame=int(m.group("fr")), rf_split=sp, img=f"{DATA}/{sp}/images/{f}",
                             lab=f"{DATA}/{sp}/labels/{f[:-4]}.txt"))
    rows.sort(key=lambda r: (r["video"], r["frame"]))
    return rows


def gt_boxes(r, W, H):
    out = []
    for line in open(R(r["lab"])).read().splitlines():
        if not line.strip():
            continue
        k, cx, cy, w, h = line.split()[:5]
        cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        out.append(dict(cls=int(k), y=1 if k == "0" else 0, box=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
    return out


def iou_iog(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa, bb = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter + 1e-9), inter / (aa + 1e-9)


@torch.no_grad()
def run():
    import torchvision
    from torchvision.transforms.functional import to_tensor
    os.makedirs(R(OUT), exist_ok=True)
    nets = {}
    for k, (p, _) in MODELS.items():
        m, ck = load_ckpt_v2(p)
        assert ck["names"] == ALL_CLASSES
        nets[k] = (m, build_transforms(ck["img"], ck["resize"], "none")[1])
    wts = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    det = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=wts, box_score_thresh=0.5).eval().to(DEV)
    meta, logits = [], {(k, mode): [] for k in nets for mode in ("label", "detect")}
    items = read_items()
    for n, r in enumerate(items):
        im = Image.open(R(r["img"])).convert("RGB")
        W, H = im.size
        gts = gt_boxes(r, W, H)
        s = min(1.0, 800 / max(W, H))
        o = det([to_tensor(im.resize((round(W * s), round(H * s))) if s < 1 else im).to(DEV)])[0]
        keep = (o["labels"] == 1) & (o["scores"] >= 0.5)
        dboxes = [tuple(v / s for v in b) for b in o["boxes"][keep].cpu().numpy().tolist()]
        # 1:1 매칭 (IoU 큰 순서, 조건 IoU>=0.25 & IoG>=0.7)
        cand = sorted(((iou_iog(g["box"], d), i, j) for i, g in enumerate(gts) for j, d in enumerate(dboxes)), reverse=True)
        used_g, used_d, match = set(), set(), {}
        for (iou, iog), i, j in cand:
            if iou < 0.25 or iog < 0.7 or i in used_g or j in used_d:
                continue
            used_g.add(i), used_d.add(j)
            match[i] = (j, iou)
        crops_l, crops_d, det_ok = [], [], []
        for i, g in enumerate(gts):
            crops_l.append(crop_person(im, (*g["box"], 1), *MARGINS))
            if i in match:
                crops_d.append(crop_person(im, (*dboxes[match[i][0]], 1), *MARGINS))
                det_ok.append(True)
            else:
                det_ok.append(False)
            x0, y0, x1, y1 = g["box"]
            meta.append(dict(video=r["video"], frame=r["frame"], rf_split=r["rf_split"], img=r["img"], W=W, H=H,
                             x0=round(x0, 1), y0=round(y0, 1), x1=round(x1, 1), y1=round(y1, 1), y=g["y"],
                             h_frac=round((y1 - y0) / H, 4), cx=round((x0 + x1) / 2 / W, 3), cy=round((y0 + y1) / 2 / H, 3),
                             detected=int(i in match), det_iou=round(match[i][1], 3) if i in match else "",
                             n_det=len(dboxes), n_gt=len(gts)))
        for k, (m, tf) in nets.items():
            xl = torch.stack([tf(c) for c in crops_l]).to(DEV)
            logits[(k, "label")].append(m(xl).float().cpu().numpy())
            full = np.full((len(gts), len(ALL_CLASSES)), np.nan, np.float32)
            if crops_d:
                xd = torch.stack([tf(c) for c in crops_d]).to(DEV)
                full[np.array(det_ok)] = m(xd).float().cpu().numpy()
            logits[(k, "detect")].append(full)
        if n % 50 == 0:
            print(f"{n}/{len(items)} frames, boxes so far {len(meta)}", flush=True)
    with open(R(f"{OUT}/boxes.csv"), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    for (k, mode), L in logits.items():
        np.save(R(f"{OUT}/logits_{k}_{mode}.npy"), np.concatenate(L))
    print("saved", len(meta), "boxes")


# ----------------------------------------------------------------------------- 분석
def binm(y, pw, pred_cls=None):
    """y: 1=cheating(경고), pw: 경고 확률(1-p_normal), 판정 = argmax 가 normal 이 아니면 경고."""
    from sklearn.metrics import roc_auc_score
    yhat = pred_cls != 0
    tp, fp = int(((y == 1) & yhat).sum()), int(((y == 0) & yhat).sum())
    fn, tn = int(((y == 1) & ~yhat).sum()), int(((y == 0) & ~yhat).sum())
    fpr, fnr = fp / max(1, fp + tn), fn / max(1, fn + tp)
    prec = tp / max(1, tp + fp)
    rec = 1 - fnr
    return dict(n=len(y), n_cheating=int(y.sum()), tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(y),
                balanced_accuracy=1 - (fpr + fnr) / 2, fpr=fpr, fnr=fnr, precision=prec, recall=rec,
                f1=2 * prec * rec / max(1e-9, prec + rec),
                auroc=float(roc_auc_score(y, pw)) if 0 < y.sum() < len(y) else None)


def probs(k, mode, b=0.0):
    p = softmax(np.load(R(f"{OUT}/logits_{k}_{mode}.npy")).astype(np.float64))
    return apply_bias(p, b) if b else p


def analyze():
    meta = list(csv.DictReader(open(R(f"{OUT}/boxes.csv"))))
    y = np.array([int(r["y"]) for r in meta])
    vid = np.array([r["video"] for r in meta])
    det = np.array([r["detected"] == "1" for r in meta])
    hf = np.array([float(r["h_frac"]) for r in meta])
    res = dict(n_boxes=len(y), n_cheating=int(y.sum()), videos={v: dict(n=int((vid == v).sum()), cheating=int(y[vid == v].sum()))
                                                               for v in np.unique(vid)},
               always_normal_accuracy=float(1 - y.mean()),
               detection=dict(recall=float(det.mean()), per_video={v: float(det[vid == v].mean()) for v in np.unique(vid)},
                              recall_cheating=float(det[y == 1].mean()), recall_not=float(det[y == 0].mean())))
    # ViT + ConvNeXt 앙상블(N19 고정 조합)도 같은 방식으로
    e = json.load(open(R("models/v2/N19_ens_ft_N16_N18/ensemble.json")))
    t, s = e["temperatures"], e["selected"]

    def ens_p(mode):
        lc = np.load(R(f"{OUT}/logits_N16_{mode}.npy")).astype(np.float64)
        lv = np.load(R(f"{OUT}/logits_N18_{mode}.npy")).astype(np.float64)
        return s["w_c"] * softmax(lc / t["c"]) + (1 - s["w_c"]) * softmax(lv / t["v"])

    cands = [("final", "최종 (N16 + b=1.3)", lambda mode: probs("N16", mode, 1.3)),
             ("N16", "N16 b=0", lambda mode: probs("N16", mode)),
             ("N13", "N13", lambda mode: probs("N13", mode)),
             ("N20", "N20 (N16 seed 7)", lambda mode: probs("N20", mode)),
             ("N04", "N04 (EXP_04)", lambda mode: probs("N04", mode)),
             ("N18", "N18 v.", lambda mode: probs("N18", mode)),
             ("N19", "N19 앙상블", ens_p),
             ("N00c", "N00 기존 c.", lambda mode: probs("N00c", mode))]
    hbins = np.quantile(hf, [1 / 3, 2 / 3])
    size = np.where(hf < hbins[0], "small", np.where(hf < hbins[1], "medium", "large"))
    res["size_bins_h_frac"] = [float(v) for v in hbins]
    res["models"] = {}
    for key, name, fn in cands:
        R = dict(name=name)
        for mode in ("label", "detect"):
            p = fn(mode)
            ok = ~np.isnan(p).any(1)
            pc = p.argmax(1)
            pw = 1 - p[:, 0]
            d = binm(y[ok], pw[ok], pc[ok])
            d["per_video"] = {v: binm(y[ok & (vid == v)], pw[ok & (vid == v)], pc[ok & (vid == v)]) for v in np.unique(vid)}
            d["per_size"] = {b: binm(y[ok & (size == b)], pw[ok & (size == b)], pc[ok & (size == b)]) for b in ("small", "medium", "large")}
            d["pred_class_given_cheating"] = dict(collections.Counter(ALL_CLASSES[c] for c in pc[ok & (y == 1)]))
            d["pred_class_given_not"] = dict(collections.Counter(ALL_CLASSES[c] for c in pc[ok & (y == 0)]))
            R[mode] = d
        res["models"][key] = R
    # 판정 기준값 leave-one-video-out (N16, N13; label 모드)
    res["lovo"] = {}
    for key in ("N16", "N13"):
        p0 = probs(key, "label")
        out = {}
        for v in np.unique(vid):
            cal = vid == v
            chosen = 3.0
            for b in B_GRID:
                pc = apply_bias(p0[cal], b).argmax(1)
                if binm(y[cal], 1 - p0[cal][:, 0], pc)["fpr"] <= 0.10:
                    chosen = b
                    break
            rest = ~cal
            pb = apply_bias(p0[rest], chosen)
            out[v] = dict(b=chosen, eval_on_other_videos=binm(y[rest], 1 - p0[rest][:, 0], pb.argmax(1)))
        res["lovo"][key] = out
    json.dump(res, open(R(f"{OUT}/metrics.json"), "w"), ensure_ascii=False, indent=1)
    return res


def report(res):
    print(f"boxes {res['n_boxes']} (cheating {res['n_cheating']}), 전부 정상이라고 답해도 정확도 {res['always_normal_accuracy']:.3f}")
    print(f"검출 재현율 {res['detection']['recall']:.3f} (cheating {res['detection']['recall_cheating']:.3f} / not {res['detection']['recall_not']:.3f}) per video {res['detection']['per_video']}")
    for mode in ("label", "detect"):
        print(f"\n[{mode}]  model | acc | bal.acc | 오탐률 FPR | 미탐률 FNR | precision | F1 | AUROC | TP FP FN TN")
        for k, R in res["models"].items():
            d = R[mode]
            print(f"  {R['name']:20s} | {d['accuracy']:.3f} | {d['balanced_accuracy']:.3f} | {d['fpr']:.3f} | {d['fnr']:.3f} | "
                  f"{d['precision']:.3f} | {d['f1']:.3f} | {d['auroc']:.3f} | {d['tp']} {d['fp']} {d['fn']} {d['tn']}")
    print("\nlovo:", json.dumps({k: {v: (o['b'], round(o['eval_on_other_videos']['fpr'], 3), round(o['eval_on_other_videos']['fnr'], 3)) for v, o in d.items()} for k, d in res["lovo"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    if "--analyze-only" not in sys.argv:
        run()
    report(analyze())


# ----------------------------------------------------------------------------- 시각 확인 (오분류 시트 + Grad-CAM)
def viz(key="N16", b=1.3, n=36, seed=0):
    """최종 모델(label 모드) 오탐·미탐·정탐 예시 시트와 Grad-CAM (근거가 라벨 박스 = 사람 안에 있는지)."""
    import random
    from PIL import ImageDraw
    from analyze_v2 import gradcam_maps, letterbox_rect
    meta = list(csv.DictReader(open(R(f"{OUT}/boxes.csv"))))
    p = probs(key, "label", b)
    pc = p.argmax(1)
    y = np.array([int(r["y"]) for r in meta])
    AB = {"normal": "NOR", "note": "NOTE", "passing": "PASS", "looking_around": "LOOK", "phone_use": "PHONE"}
    rng = random.Random(seed)
    cats = {"FN_cheating_as_normal": np.where((y == 1) & (pc == 0))[0], "FP_not_as_warning": np.where((y == 0) & (pc != 0))[0],
            "TP_cheating_as_warning": np.where((y == 1) & (pc != 0))[0]}
    cache = {}

    def crop_of(i):
        r = meta[i]
        if r["img"] not in cache:
            cache.clear()
            cache[r["img"]] = Image.open(R(r["img"])).convert("RGB")
        box = tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1"))
        return crop_person(cache[r["img"]], (*box, 1), *MARGINS), box
    T = 200
    for name, idx in cats.items():
        idx = sorted(rng.sample(list(idx), min(n, len(idx))), key=lambda i: (meta[i]["img"]))
        sh = Image.new("RGB", (6 * T, ((len(idx) + 5) // 6) * (T + 26) + 20), "white")
        d = ImageDraw.Draw(sh)
        d.text((4, 4), f"{key} b={b} label-crop / {name} ({len(cats[name])} total, {len(idx)} shown)", fill="black")
        for j, i in enumerate(idx):
            c, _ = crop_of(i)
            c.thumbnail((T, T))
            x, yy = (j % 6) * T, 20 + (j // 6) * (T + 26)
            sh.paste(c, (x, yy))
            d.text((x + 2, yy + T), f"GT {'CHEAT' if y[i] else 'NOT'} -> {AB[ALL_CLASSES[pc[i]]]} {p[i].max():.2f}", fill="black")
            d.text((x + 2, yy + T + 12), f"{meta[i]['video'][4:8]} f{meta[i]['frame']} h{float(meta[i]['h_frac']):.2f}", fill=(90, 90, 90))
        sh.save(R(f"{OUT}/sheet_{key}_{name}.jpg"), quality=85)
    # Grad-CAM: 무작위 300명, 근거 질량 중 라벨 박스 안 비율 ÷ 박스 면적 비율
    m, ck = load_ckpt_v2(MODELS[key][0])
    tf = build_transforms(ck["img"], ck["resize"], "none")[1]
    S = ck["img"]
    pick = sorted(rng.sample(range(len(meta)), 300), key=lambda i: meta[i]["img"])
    st, show = [], []
    for i in pick:
        c, box = crop_of(i)
        r = meta[i]
        W, H = int(r["W"]), int(r["H"])
        bw, bh = box[2] - box[0], box[3] - box[1]
        ox, oy = max(0, int(box[0] - MARGINS[0] * bw)), max(0, int(box[1] - MARGINS[1] * bh))
        with torch.enable_grad():
            cam, prob = gradcam_maps(m, tf(c).unsqueeze(0).to(DEV), m.stages[-1])
        cam = np.array(Image.fromarray((cam[0] * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)) / 255.0
        sc, px, py = letterbox_rect(c.size[0], c.size[1], S)
        valid = np.zeros((S, S), bool)
        valid[py:py + round(c.size[1] * sc), px:px + round(c.size[0] * sc)] = True
        mask = np.zeros((S, S), bool)
        bx0, by0 = int((box[0] - ox) * sc) + px, int((box[1] - oy) * sc) + py
        bx1, by1 = int((box[2] - ox) * sc) + px, int((box[3] - oy) * sc) + py
        mask[max(0, by0):by1, max(0, bx0):bx1] = True
        inside = float(cam[mask & valid].sum() / (cam[valid].sum() + 1e-8))
        area = float((mask & valid).sum() / valid.sum())
        st.append(dict(i=i, y=int(y[i]), inside=inside, area=area))
        if len(show) < 18 and (y[i] == 1 or len(show) < 9):
            show.append((c, cam, int(y[i]), int(prob.argmax()), sc, px, py))
    ins, ar = np.array([s["inside"] for s in st]), np.array([s["area"] for s in st])
    summ = dict(n=len(st), cam_in_person=float(ins.mean()), person_area=float(ar.mean()), concentration=float(ins.mean() / ar.mean()),
                concentration_cheating=float(ins[[s["y"] == 1 for s in st]].mean() / ar[[s["y"] == 1 for s in st]].mean())
                if any(s["y"] == 1 for s in st) else None)
    json.dump(summ, open(R(f"{OUT}/gradcam_{key}.json"), "w"), indent=1)
    import matplotlib
    cmap = matplotlib.colormaps["jet"]
    sh = Image.new("RGB", (6 * T, 3 * (T + 16) + 20), "white")
    d = ImageDraw.Draw(sh)
    d.text((4, 4), f"Grad-CAM {key} external classroom (label-crop)", fill="black")
    for j, (c, cam, yy, pr, sc, px, py) in enumerate(show):
        lb = Image.new("RGB", (S, S), (124, 116, 104))
        lb.paste(c.resize((round(c.size[0] * sc), round(c.size[1] * sc))), (px, py))
        ov = Image.blend(lb, Image.fromarray((cmap(cam)[..., :3] * 255).astype(np.uint8)), 0.45).resize((T, T))
        x0, y0 = (j % 6) * T, 20 + (j // 6) * (T + 16)
        sh.paste(ov, (x0, y0))
        d.text((x0 + 2, y0 + T), f"GT {'CHEAT' if yy else 'NOT'} -> {AB[ALL_CLASSES[pr]]} (b=0)", fill="black")
    sh.save(R(f"{OUT}/gradcam_{key}.jpg"), quality=85)
    print("gradcam", summ)


if __name__ == "__main__" and "--viz" in sys.argv:
    viz()

"""오분류 원인 분석 + Grad-CAM (v2).

    # c./v./앙상블 예측 비교 -> 범주별 목록(csv), 접촉 시트(jpg), 피험자별 정확도
    python src/evaluation/analyze_v2.py errors --c models/v2/N04_convnext_oldnew --v models/v2/N05_vit_oldnew \
        --ens models/v2/N06_ens_oldnew --split val_new --out models/v2/analysis/N06_val_new
    # Grad-CAM: 예측 근거 영역 시각화 + 근거가 사람 영역 안에 있는 비율(배경 의존 여부)
    python src/evaluation/analyze_v2.py gradcam --ckpt models/v2/N04_convnext_oldnew/best.pt --split val_new --out ...
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
from train_v2 import ALL_CLASSES, load_boxes, load_rows, softmax  # noqa: E402

AB = {"normal": "NOR", "note": "NOTE", "passing": "PASS", "looking_around": "LOOK", "phone_use": "PHONE"}


def ens_probs(ens_dir, c_dir, v_dir, split):
    from ensemble_v2 import combine
    p = os.path.join(ens_dir, f"{split}_probs.npy")
    if os.path.exists(R(p)):
        return np.load(R(p))
    e = json.load(open(R(os.path.join(ens_dir, "ensemble.json"))))
    s, t = e["selected"], e["temperatures"]
    lc = np.load(R(os.path.join(c_dir, f"{split}_logits.npy")))
    lv = np.load(R(os.path.join(v_dir, f"{split}_logits.npy")))
    return combine(lc, lv, s["method"], s["w_c"], t["c"], t["v"])


def sheet(rows, path, title, T=200, cols=6):
    if not rows:
        return
    rows = rows[:48]
    n = len(rows)
    R = (n + cols - 1) // cols
    im = Image.new("RGB", (cols * T, R * (T + 30) + 22), "white")
    d = ImageDraw.Draw(im)
    d.text((4, 4), title, fill="black")
    for i, r in enumerate(rows):
        a = Image.open(R(os.path.join(ROOT, r["path"]))).convert("RGB")
        a.thumbnail((T, T))
        x, y = (i % cols) * T, 22 + (i // cols) * (T + 30)
        im.paste(a, (x, y))
        d.text((x + 2, y + T), f"GT {AB[r['label']]} c:{AB[r['pred_c']]} v:{AB[r['pred_v']]} e:{AB[r['pred_e']]}", fill="black")
        d.text((x + 2, y + T + 12), os.path.basename(r["path"])[:34], fill=(90, 90, 90))
    im.save(R(path), quality=88)


def cmd_errors(a):
    os.makedirs(R(a.out), exist_ok=True)
    lc = np.load(R(os.path.join(a.c, f"{a.split}_logits.npy")))
    lv = np.load(R(os.path.join(a.v, f"{a.split}_logits.npy")))
    y = np.load(R(os.path.join(a.c, f"{a.split}_labels.npy")))
    paths = json.load(open(R(os.path.join(a.c, f"{a.split}_paths.json"))))
    assert paths == json.load(open(R(os.path.join(a.v, f"{a.split}_paths.json"))))
    pc, pv = softmax(lc), softmax(lv)
    pe = ens_probs(a.ens, a.c, a.v, a.split)
    yc, yv, ye = pc.argmax(1), pv.argmax(1), pe.argmax(1)
    meta = {}
    with open(R(os.path.join(ROOT, "sj-data", "new_splits.csv"))) as fp:
        for r in csv.DictReader(fp):
            meta[r["path"]] = r
    rows = []
    for i, p in enumerate(paths):
        r = dict(path=p, label=ALL_CLASSES[y[i]], pred_c=ALL_CLASSES[yc[i]], pred_v=ALL_CLASSES[yv[i]], pred_e=ALL_CLASSES[ye[i]],
                 p_c=round(float(pc[i, yc[i]]), 3), p_v=round(float(pv[i, yv[i]]), 3), p_e=round(float(pe[i, ye[i]]), 3),
                 subject=meta.get(p, {}).get("subject", ""), video=meta.get(p, {}).get("video", ""))
        cc, cv, ce = yc[i] == y[i], yv[i] == y[i], ye[i] == y[i]
        cats = []
        if cc and not cv:
            cats.append("c_only_correct")
        if cv and not cc:
            cats.append("v_only_correct")
        if not cc and not cv:
            cats.append("both_wrong")
        if ce and (not cc or not cv):
            cats.append("ensemble_fixed")
        if not ce and (cc or cv):
            cats.append("ensemble_broke")
        if y[i] == 0 and ye[i] != 0:
            cats.append("ens_false_positive_normal_as_warning")
        if y[i] != 0 and ye[i] == 0:
            cats.append("ens_false_negative_warning_as_normal")
        r["categories"] = "|".join(cats)
        rows.append(r)
    with open(R(os.path.join(a.out, "predictions.csv")), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = ["c_only_correct", "v_only_correct", "both_wrong", "ensemble_fixed", "ensemble_broke",
            "ens_false_positive_normal_as_warning", "ens_false_negative_warning_as_normal"]
    summ = dict(split=a.split, n=len(rows), counts={k: sum(k in r["categories"] for r in rows) for k in cats})
    # 혼동 쌍 (앙상블)
    summ["ensemble_confusions"] = dict(collections.Counter(f"{r['label']}->{r['pred_e']}" for r in rows if r["label"] != r["pred_e"]).most_common())
    # 피험자별 (신규 데이터) — 특정 인물 의존 확인
    by = collections.defaultdict(list)
    for r in rows:
        if r["subject"]:
            by[r["subject"]].append(r)
    summ["per_subject"] = {s: dict(n=len(v), acc_e=round(np.mean([r["label"] == r["pred_e"] for r in v]), 3),
                                   acc_c=round(np.mean([r["label"] == r["pred_c"] for r in v]), 3),
                                   acc_v=round(np.mean([r["label"] == r["pred_v"] for r in v]), 3),
                                   normal_fpr_e=(round(np.mean([r["pred_e"] != "normal" for r in v if r["label"] == "normal"]), 3)
                                                 if any(r["label"] == "normal" for r in v) else None))
                           for s, v in sorted(by.items())}
    by = collections.defaultdict(list)
    for r in rows:
        if r["video"]:
            by[r["video"][:4]].append(r)
    summ["per_clip_type"] = {s: dict(n=len(v), acc_e=round(np.mean([r["label"] == r["pred_e"] for r in v]), 3))
                             for s, v in sorted(by.items())}
    with open(R(os.path.join(a.out, "summary.json")), "w") as fp:
        json.dump(summ, fp, ensure_ascii=False, indent=1)
    for k in cats:
        sheet([r for r in rows if k in r["categories"]], os.path.join(a.out, f"{k}.jpg"), f"{a.split} / {k}")
    print(json.dumps(summ, ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------- Grad-CAM
def gradcam_maps(model, x, target_layer, cls=None, prefix=0):
    import torch
    store = {}
    h = target_layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    model.zero_grad(set_to_none=True)
    out = model(x)
    h.remove()
    act = store["a"]
    k = out.argmax(1) if cls is None else cls
    score = out.gather(1, k.view(-1, 1)).sum()
    g = torch.autograd.grad(score, act)[0]
    if act.dim() == 3:  # ViT tokens (B, N, C) -> (B, C, g, g)
        act, g = act[:, prefix:], g[:, prefix:]
        n = int(round(act.shape[1] ** 0.5))
        act = act.transpose(1, 2).reshape(act.shape[0], -1, n, n)
        g = g.transpose(1, 2).reshape(g.shape[0], -1, n, n)
    w = g.mean((2, 3), keepdim=True)
    cam = torch.relu((w * act).sum(1))
    cam = cam / (cam.flatten(1).max(1)[0].view(-1, 1, 1) + 1e-8)
    return cam.detach().cpu().numpy(), out.detach().softmax(1).cpu().numpy()


def letterbox_rect(w, h, S):
    s = S / max(w, h)
    nw, nh = round(w * s), round(h * s)
    return s, (S - nw) // 2, (S - nh) // 2


def cmd_gradcam(a):
    import torch
    from train_v1 import build_transforms
    from train_v2 import DEV, crop_person, load_ckpt_v2
    os.makedirs(R(a.out), exist_ok=True)
    model, ck = load_ckpt_v2(a.ckpt)
    S = ck["img"]
    crop = ck.get("crop", "none")
    margins = ck.get("margins", [0.25, 0.12, 0.08])
    boxes = load_boxes()
    _, tf = build_transforms(S, "letterbox", "none")
    if "vit" in ck["model"]:
        layer, prefix = model.blocks[-1].norm1, getattr(model, "num_prefix_tokens", 1)
    else:
        layer, prefix = model.stages[-1], 0
    src, split = a.split.split("_")[1], a.split.split("_")[0]
    items = load_rows(src, split)
    stats, rows = [], []
    for p, y, s in items:
        im0 = Image.open(R(os.path.join(ROOT, p))).convert("RGB")
        box = boxes.get(p)
        im = crop_person(im0, box, *margins) if (crop == "person" and box) else im0
        # 사람 박스 좌표를 입력 이미지(크롭) 좌표로 변환
        ox = oy = 0
        if crop == "person" and box and box[4]:
            bw, bh = box[2] - box[0], box[3] - box[1]
            ox, oy = max(0, int(box[0] - margins[0] * bw)), max(0, int(box[1] - margins[1] * bh))
        x = tf(im).unsqueeze(0).to(DEV)
        x.requires_grad_(False)
        with torch.enable_grad():
            cam, prob = gradcam_maps(model, x, layer, prefix=prefix)
        cam = np.array(Image.fromarray((cam[0] * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)) / 255.0
        sc, px, py = letterbox_rect(im.size[0], im.size[1], S)
        valid = np.zeros((S, S), bool)
        valid[py:py + round(im.size[1] * sc), px:px + round(im.size[0] * sc)] = True
        inside = None
        if box and box[4]:
            bx0, by0 = int((box[0] - ox) * sc) + px, int((box[1] - oy) * sc) + py
            bx1, by1 = int((box[2] - ox) * sc) + px, int((box[3] - oy) * sc) + py
            mask = np.zeros((S, S), bool)
            mask[max(0, by0):max(0, by1), max(0, bx0):max(0, bx1)] = True
            mass = cam[valid].sum() + 1e-8
            inside = float(cam[mask & valid].sum() / mass)
            area = float((mask & valid).sum() / valid.sum())
            stats.append(dict(path=p, label=ALL_CLASSES[y], pred=ALL_CLASSES[int(prob.argmax())], cam_in_person=inside, person_area=area))
        rows.append((p, y, int(prob.argmax()), float(prob.max()), cam, im))
    # 요약: CAM 질량 중 사람 박스 안 비율 vs 박스 면적 비율 (비율 > 1 이면 사람에 집중)
    summ = dict(ckpt=os.path.relpath(a.ckpt, ROOT), split=a.split, n=len(stats))
    if stats:
        ci = np.array([s["cam_in_person"] for s in stats])
        ar = np.array([s["person_area"] for s in stats])
        summ.update(cam_in_person_mean=float(ci.mean()), person_area_mean=float(ar.mean()),
                    concentration_ratio=float(ci.mean() / ar.mean()),
                    cam_in_person_correct=float(np.mean([s["cam_in_person"] for s in stats if s["label"] == s["pred"]] or [np.nan])),
                    cam_in_person_wrong=float(np.mean([s["cam_in_person"] for s in stats if s["label"] != s["pred"]] or [np.nan])))
    with open(R(os.path.join(a.out, f"gradcam_{a.tag}.json")), "w") as fp:
        json.dump(dict(summary=summ, per_image=stats), fp, ensure_ascii=False, indent=1)
    # 시트: 클래스별 정답 2장 + 오답 최대 12장
    import matplotlib
    cmap = matplotlib.colormaps["jet"]
    pick = []
    for k in range(len(ALL_CLASSES)):
        pick += [r for r in rows if r[1] == k and r[2] == k][:2]
    pick += [r for r in rows if r[1] != r[2]][:12]
    T, cols = 200, 6
    R = (len(pick) + cols - 1) // cols
    sh = Image.new("RGB", (cols * T, R * (T + 16) + 20), "white")
    d = ImageDraw.Draw(sh)
    d.text((4, 4), f"Grad-CAM {a.tag} {a.split} (top: correct examples, then errors)", fill="black")
    for i, (p, y, pr, pm, cam, im) in enumerate(pick):
        lb = Image.new("RGB", (S, S), (124, 116, 104))
        sc, px, py = letterbox_rect(im.size[0], im.size[1], S)
        lb.paste(im.resize((round(im.size[0] * sc), round(im.size[1] * sc))), (px, py))
        heat = Image.fromarray((cmap(cam)[..., :3] * 255).astype(np.uint8))
        ov = Image.blend(lb, heat, 0.45).resize((T, T))
        x0, y0 = (i % cols) * T, 20 + (i // cols) * (T + 16)
        sh.paste(ov, (x0, y0))
        d.text((x0 + 2, y0 + T), f"GT {AB[ALL_CLASSES[y]]} -> {AB[ALL_CLASSES[pr]]} {pm:.2f}", fill="black" if y == pr else (200, 0, 0))
    sh.save(R(os.path.join(a.out, f"gradcam_{a.tag}.jpg")), quality=88)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["errors", "gradcam"])
    ap.add_argument("--c")
    ap.add_argument("--v")
    ap.add_argument("--ens")
    ap.add_argument("--ckpt")
    ap.add_argument("--tag", default="model")
    ap.add_argument("--split", default="val_new")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_errors(a) if a.cmd == "errors" else cmd_gradcam(a)

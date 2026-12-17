"""신규 데이터셋(new_images) 기반 개선 실험 - 학습/평가 (v2).

기존 train.py / splits.csv / models/<기존 실험> 은 수정하지 않는다. 결과는 models/v2/<exp>/ 에 저장.
기존 train.py 의 모델 생성 · 증강 · 지표 함수를 그대로 재사용해 기존 학습 설정과 동일한 조건을 유지한다.

데이터:
    old  = sj-data/splits.csv      (기존 다출처 이미지, 그룹 단위 분할)
    new  = sj-data/new_splits.csv  (신규 교실 영상 프레임, 피험자 짝 단위 분할: train P12·P78 / val P34 / test P56)
검증: 매 epoch val_new(선정 기준)와 val_old(유지 성능)를 모두 계산. test 는 --evaluate 에서만 사용.

예시 (sj-model/ 에서):
    python src/training/train_v2.py --exp N01_convnext_new --model convnext_tiny.fb_in22k_ft_in1k --data new
    python src/training/train_v2.py --exp N04_convnext_oldnew --model convnext_tiny.fb_in22k_ft_in1k --data old+new
    python src/training/train_v2.py --evaluate models/v2/N01_convnext_new/best.pt --on val_new,test_new,test_old
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
from train_v1 import (ALL_CLASSES, DEV, MEAN, STD, FocalLoss, build_model, build_transforms,  # noqa: E402
                   compute_metrics, head_params, init_from_checkpoint, model_cost, seed_all)

OUT_ROOT = os.path.join(ROOT, "models", "v2")


# ----------------------------------------------------------------------------- data
def load_rows(source, split):
    f = {"old": "splits.csv", "new": "new_splits.csv"}[source]
    with open(R(os.path.join(ROOT, "sj-data", f))) as fp:
        return [(r["path"], ALL_CLASSES.index(r["label"]), source) for r in csv.DictReader(fp)
                if r["split"] == split and r["label"] in ALL_CLASSES]


def load_boxes():
    p = os.path.join(ROOT, "sj-data", "person_boxes.csv")
    if not os.path.exists(R(p)):
        return {}
    with open(R(p)) as fp:
        return {r["path"]: (int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"]), int(r["found"]))
                for r in csv.DictReader(fp)}


def crop_person(im, box, mx=0.25, mt=0.12, mb=0.08):
    """사람 박스 + 여백(좌우 mx·w, 위 mt·h, 아래 mb·h)으로 크롭. 박스가 없으면 원본 그대로.
    학습과 추론(predict_v2.py)이 같은 함수를 사용해 프레이밍을 통일한다."""
    if box is None or not box[4]:
        return im
    x0, y0, x1, y1 = box[:4]
    w, h = x1 - x0, y1 - y0
    W, H = im.size
    a, b = max(0, int(x0 - mx * w)), max(0, int(y0 - mt * h))
    c, d = min(W, int(x1 + mx * w)), min(H, int(y1 + mb * h))
    if c - a < 16 or d - b < 16:
        return im
    return im.crop((a, b, c, d))


class DS2(Dataset):
    """items: (rel_path, label, source). crop: 'none' | 'person'. crop_scope: 'new' | 'all'."""
    _cache = {}

    def __init__(self, items, tf, crop="none", crop_scope="all", boxes=None, cache_side=512, margins=(0.25, 0.12, 0.08),
                 perturb=None):
        self.items, self.tf, self.crop, self.scope = items, tf, crop, crop_scope
        self.boxes, self.cache_side, self.margins, self.perturb = boxes or {}, cache_side, margins, perturb

    def load(self, p, src):
        use_crop = self.crop == "person" and (self.scope == "all" or src == "new")
        key = (p, use_crop, self.margins if use_crop else None, self.cache_side)
        im = DS2._cache.get(key)
        if im is None:
            im = Image.open(R(os.path.join(ROOT, p))).convert("RGB")
            if use_crop:
                im = crop_person(im, self.boxes.get(p), *self.margins)
            if max(im.size) > self.cache_side:
                s = self.cache_side / max(im.size)
                im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)
            DS2._cache[key] = im
        return im

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y, src = self.items[i]
        im = self.load(p, src)
        if self.perturb:
            im = apply_perturb(im, self.perturb, seed=i)
        return self.tf(im), y


def apply_perturb(im, kind, seed=0):
    """일반화 검증용 합성 변형 (평가에서만 사용)."""
    rng = random.Random(seed)
    W, H = im.size
    if kind.startswith("lowres"):  # lowres0.25: 해상도를 1/4 로 줄였다가 복원
        s = float(kind[6:])
        return im.resize((max(8, int(W * s)), max(8, int(H * s))), Image.BILINEAR).resize((W, H), Image.BILINEAR)
    if kind.startswith("bright"):
        return ImageEnhance.Brightness(im).enhance(float(kind[6:]))
    if kind.startswith("contrast"):
        return ImageEnhance.Contrast(im).enhance(float(kind[8:]))
    if kind.startswith("far"):  # far0.6: 피사체를 0.6 배로 축소해 같은 캔버스에 배치 (먼 거리 촬영 근사)
        s = float(kind[3:])
        bg = Image.new("RGB", (W, H), tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0)))
        sm = im.resize((max(8, int(W * s)), max(8, int(H * s))), Image.BICUBIC)
        bg.paste(sm, ((W - sm.size[0]) // 2, (H - sm.size[1]) // 2))
        return bg
    if kind.startswith("occl"):  # occl0.2: 이미지 면적 20% 의 회색 사각형으로 임의 위치 가림
        a = float(kind[4:])
        w, h = int(W * math.sqrt(a)), int(H * math.sqrt(a))
        x, y = rng.randint(0, W - w), rng.randint(0, H - h)
        im = im.copy()
        im.paste((128, 128, 128), (x, y, x + w, y + h))
        return im
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(2.0))
    if kind.startswith("jpeg"):
        import io
        b = io.BytesIO()
        im.save(b, "JPEG", quality=int(kind[4:]))
        return Image.open(R(b)).convert("RGB")
    raise ValueError(kind)


# ----------------------------------------------------------------------------- metrics
def metrics_v2(y, prob, names=ALL_CLASSES):
    """train.compute_metrics + weighted F1 / macro·weighted precision·recall / 경고 탐지율."""
    from sklearn.metrics import f1_score, precision_score, recall_score
    m = compute_metrics(y, prob, names)
    pred = prob.argmax(1)
    L = list(range(len(names)))
    m["weighted_f1"] = float(f1_score(y, pred, average="weighted", labels=L, zero_division=0))
    m["macro_precision"] = float(precision_score(y, pred, average="macro", labels=L, zero_division=0))
    m["macro_recall"] = float(recall_score(y, pred, average="macro", labels=L, zero_division=0))
    m["weighted_precision"] = float(precision_score(y, pred, average="weighted", labels=L, zero_division=0))
    m["weighted_recall"] = float(recall_score(y, pred, average="weighted", labels=L, zero_division=0))
    if m["fnr_warning_as_normal"] is not None:
        m["warning_detection_rate"] = 1 - m["fnr_warning_as_normal"]
    return m


@torch.no_grad()
def predict_logits(model, loader):
    model.eval()
    ls, ys = [], []
    for x, y in loader:
        ls.append(model(x.to(DEV)).float().cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ls)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def cost_v2(model, img, ckpt_path=None):
    c = model_cost(model, img)
    c["fps_mps"] = 1000 / c["latency_ms_mps"] if c.get("latency_ms_mps") else None
    c["fps_cpu"] = 1000 / c["latency_ms_cpu"] if c.get("latency_ms_cpu") else None
    c["size_mb_fp32"] = c["params_m"] * 4
    if ckpt_path and os.path.exists(R(ckpt_path)):
        c["checkpoint_mb"] = os.path.getsize(R(ckpt_path)) / 2**20
    return c


# ----------------------------------------------------------------------------- train
def build_items(a, split):
    items = []
    if "old" in a.data.split("+"):
        items += load_rows("old", split)
    if "new" in a.data.split("+"):
        rows = load_rows("new", split)
        items += rows * (a.new_repeat if split == "train" else 1)
    return items


def make_loader(items, tf, a, boxes, train=False, sampler=None, perturb=None):
    ds = DS2(items, tf, a.crop, a.crop_scope, boxes, cache_side=max(512, int(a.img * 1.3)),
             margins=tuple(a.margins), perturb=perturb)
    return DataLoader(ds, batch_size=a.bs if train else 64, shuffle=train and sampler is None, sampler=sampler,
                      num_workers=a.workers, drop_last=train, persistent_workers=a.workers > 0)


def train(a):
    seed_all(a.seed)
    names = ALL_CLASSES
    nc = len(names)
    boxes = load_boxes() if a.crop == "person" else {}
    if a.crop == "person":
        assert boxes, "sj-data/person_boxes.csv 필요 (python src/preprocessing/prepare_new_data.py boxes)"
    tr = build_items(a, "train")
    va_new, va_old = load_rows("new", "val"), load_rows("old", "val")
    tf_tr, tf_ev = build_transforms(a.img, "letterbox", a.aug)
    ytr = np.array([y for _, y, _ in tr])
    counts = np.bincount(ytr, minlength=nc)
    print(f"[{a.exp}] data={a.data} train={counts.tolist()} (new x{a.new_repeat}) val_new={len(va_new)} val_old={len(va_old)}"
          f" crop={a.crop}/{a.crop_scope} img={a.img}", flush=True)
    sampler = None
    if a.balance == "sampler":
        w = (1.0 / counts)[ytr]
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(ytr), replacement=True)
    dl_tr = make_loader(tr, tf_tr, a, boxes, train=True, sampler=sampler)
    dl_vn = make_loader(va_new, tf_ev, a, boxes)
    dl_vo = make_loader(va_old, tf_ev, a, boxes)

    if a.drop_path > 0:  # stochastic depth (train.build_model 에는 없는 옵션이라 여기서 직접 생성, 나머지 인자는 동일)
        import timm
        kw = dict(pretrained=True, num_classes=nc, drop_rate=a.drop, drop_path_rate=a.drop_path)
        if "vit" in a.model:
            kw["img_size"] = a.img
        model = timm.create_model(a.model, **kw)
    else:
        model = build_model(a.model, nc, pretrained=True, drop=a.drop, img=a.img)
    init_info = None
    if a.init_from:
        ck_model = torch.load(R(a.init_from), map_location="cpu", weights_only=False)["model"]
        assert ck_model == a.model, f"init-from architecture mismatch: {ck_model} vs {a.model}"
        init_info = init_from_checkpoint(model, a.init_from, names)
        print(f"  init from {a.init_from}: {init_info}", flush=True)
    model = model.to(DEV)
    hid = head_params(model)
    head = [p for p in model.parameters() if id(p) in hid]
    body = [p for p in model.parameters() if id(p) not in hid]
    groups = [dict(params=body, lr=a.lr), dict(params=head, lr=a.lr * a.head_lr_mult)]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    spe = len(dl_tr) // a.accum  # optimizer step / epoch (기울기 누적 시 실효 배치 = bs × accum)
    steps = a.epochs * spe
    warm = max(1, int(a.warmup * spe))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    cw = None
    if a.balance == "weight":
        cw = torch.tensor(counts.sum() / (nc * np.maximum(counts, 1)), dtype=torch.float32, device=DEV)
    crit = FocalLoss(2.0, cw, a.ls) if a.loss == "focal" else nn.CrossEntropyLoss(weight=cw, label_smoothing=a.ls)

    ema = None
    if a.ema > 0:  # 가중치 지수이동평균: 평가/저장은 EMA 가중치로 (epoch 간 흔들림 완화)
        from timm.utils import ModelEmaV3
        ema = ModelEmaV3(model, decay=a.ema, use_warmup=True)  # 초반엔 decay 를 낮게 시작
    out = os.path.join(OUT_ROOT, a.exp)
    os.makedirs(R(out), exist_ok=True)
    os.makedirs(os.path.dirname(R(os.path.join(out, "best.pt"))), exist_ok=True)   # 가중치는 weights/ 에 따로 저장
    best, hist, bad = None, [], 0
    gstep = 0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tl, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(dl_tr):
            x, y = x.to(DEV), y.to(DEV)
            loss = crit(model(x), y)
            (loss / a.accum).backward()
            if (i + 1) % a.accum == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                if ema is not None:
                    ema.update(model, step=gstep)
            tl += loss.item() * x.size(0)
            n += x.size(0)
        evm = ema.module if ema is not None else model
        yn, ln = predict_logits(evm, dl_vn)
        mn = metrics_v2(yn, softmax(ln))
        yo, lo = predict_logits(evm, dl_vo)
        mo = metrics_v2(yo, softmax(lo))
        score = mn["macro_f1"] + 1e-3 * (mn["auroc_normal_vs_warning"] or 0)
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, val_new_macro_f1=mn["macro_f1"], val_new_fpr=mn["fpr_normal_as_warning"],
                         val_new_fnr=mn["fnr_warning_as_normal"], val_new_acc=mn["accuracy"],
                         val_old_macro_f1=mo["macro_f1"], val_old_fpr=mo["fpr_normal_as_warning"], time=time.time() - t0))
        print(f"  ep{ep + 1:02d} loss={tl / n:.4f} | new f1={mn['macro_f1']:.4f} acc={mn['accuracy']:.3f} fpr={mn['fpr_normal_as_warning']:.3f} "
              f"fnr={mn['fnr_warning_as_normal']:.3f} | old f1={mo['macro_f1']:.4f} fpr={mo['fpr_normal_as_warning']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if best is None or score > best[0]:
            best, bad = (score, ep + 1), 0
            torch.save(evm.state_dict(), R(os.path.join(out, "best_state.pt")))
        else:
            bad += 1
            if a.patience and bad >= a.patience:
                print("  early stop", flush=True)
                break
    train_time = time.time() - t0
    model.load_state_dict(torch.load(R(os.path.join(out, "best_state.pt")), map_location=DEV))
    ckpt = dict(state_dict=model.state_dict(), model=a.model, names=names, task="multiclass", classes=names,
                img=a.img, resize="letterbox", mean=MEAN, std=STD, threshold=None,
                crop=a.crop, crop_scope=a.crop_scope, margins=list(a.margins), version="v2", exp=a.exp)
    torch.save(ckpt, R(os.path.join(out, "best.pt")))
    os.remove(R(os.path.join(out, "best_state.pt")))
    res = dict(args=vars(a), names=names, init_info=init_info, best_epoch=best[1], train_time_s=train_time,
               train_counts=counts.tolist(), history=hist)
    for tag, dl in (("val_new", dl_vn), ("val_old", dl_vo)):
        y, lg = predict_logits(model, dl)
        res[tag] = metrics_v2(y, softmax(lg))
        np.save(R(os.path.join(out, f"{tag}_logits.npy")), lg)
        np.save(R(os.path.join(out, f"{tag}_labels.npy")), y)
        with open(R(os.path.join(out, f"{tag}_paths.json")), "w") as fp:
            json.dump([p for p, _, _ in dl.dataset.items], fp)
    res["cost"] = cost_v2(model, a.img, os.path.join(out, "best.pt"))
    with open(R(os.path.join(out, "metrics.json")), "w") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)
    vn, vo, c = res["val_new"], res["val_old"], res["cost"]
    row = dict(exp=a.exp, model=a.model, data=a.data, new_repeat=a.new_repeat, init_from=a.init_from or "", img=a.img,
               crop=f"{a.crop}/{a.crop_scope}" if a.crop != "none" else "none", aug=a.aug, loss=a.loss, ls=a.ls,
               balance=a.balance, drop_path=a.drop_path, ema=a.ema, lr=a.lr, epochs=a.epochs, bs=a.bs * a.accum, wd=a.wd, seed=a.seed, best_epoch=best[1],
               vn_acc=round(vn["accuracy"], 4), vn_macro_f1=round(vn["macro_f1"], 4), vn_weighted_f1=round(vn["weighted_f1"], 4),
               vn_fpr=round(vn["fpr_normal_as_warning"], 4), vn_fnr=round(vn["fnr_warning_as_normal"], 4),
               vn_auroc=round(vn["auroc_normal_vs_warning"] or 0, 4),
               vo_acc=round(vo["accuracy"], 4), vo_macro_f1=round(vo["macro_f1"], 4),
               vo_fpr=round(vo["fpr_normal_as_warning"], 4), vo_fnr=round(vo["fnr_warning_as_normal"], 4),
               params_m=round(c["params_m"], 2), ms_mps=round(c.get("latency_ms_mps", 0), 1),
               ms_cpu=round(c["latency_ms_cpu"], 1), train_s=round(train_time))
    log = os.path.join(OUT_ROOT, "experiments_v2.csv")
    old_rows, fields = [], list(row)
    if os.path.exists(R(log)):  # 열이 추가돼도 기존 행과 어긋나지 않도록 합집합 헤더로 다시 쓴다 (기존 값 유지)
        with open(R(log)) as fp:
            rd = csv.DictReader(fp)
            old_rows = list(rd)
            fields = list(rd.fieldnames) + [k for k in row if k not in rd.fieldnames]
    with open(R(log), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(old_rows + [row])
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return res


# ----------------------------------------------------------------------------- evaluation
def load_ckpt_v2(path):
    ck = torch.load(R(path), map_location="cpu", weights_only=False)
    m = build_model(ck["model"], len(ck["names"]), pretrained=False, drop=0.0, img=ck["img"])
    m.load_state_dict(ck["state_dict"])
    return m.to(DEV).eval(), ck


def evaluate(a):
    """체크포인트를 지정 데이터에서 평가. 기존 모델(models/s5_*)도 결과는 --out-dir 에 저장 (기존 폴더 미수정)."""
    model, ck = load_ckpt_v2(a.evaluate)
    assert ck["names"] == ALL_CLASSES, ck["names"]
    out = a.out_dir or os.path.dirname(a.evaluate)
    os.makedirs(R(out), exist_ok=True)
    crop = a.force_crop or ck.get("crop", "none")
    ns = argparse.Namespace(crop=crop, crop_scope=ck.get("crop_scope", "all"), margins=ck.get("margins", [0.25, 0.12, 0.08]),
                            img=ck["img"], bs=64, workers=a.workers)
    boxes = load_boxes() if crop == "person" else {}
    _, tf_ev = build_transforms(ck["img"], ck["resize"], "none")
    res_path = os.path.join(out, "eval.json")
    allres = json.load(open(R(res_path))) if os.path.exists(R(res_path)) else {}
    for which in a.on.split(","):
        src, split = which.split("_")[1], which.split("_")[0]
        items = load_rows(src, split)
        for pert in (a.perturb.split(",") if a.perturb else [None]):
            tag = which + (f"__{pert}" if pert else "") + (f"__crop-{crop}" if a.force_crop else "")
            y, lg = predict_logits(model, make_loader(items, tf_ev, ns, boxes, perturb=pert))
            allres[tag] = metrics_v2(y, softmax(lg))
            np.save(R(os.path.join(out, f"{tag}_logits.npy")), lg)
            np.save(R(os.path.join(out, f"{tag}_labels.npy")), y)
            with open(R(os.path.join(out, f"{tag}_paths.json")), "w") as fp:
                json.dump([p for p, _, _ in items], fp)
            r = allres[tag]
            print(f"{tag:40s} acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} wF1={r['weighted_f1']:.4f} "
                  f"FPR={r['fpr_normal_as_warning']:.3f} FNR={r['fnr_warning_as_normal']:.3f}", flush=True)
    if a.cost:
        allres["cost"] = cost_v2(model, ck["img"], a.evaluate)
    allres["checkpoint"] = os.path.relpath(a.evaluate, ROOT)
    with open(R(res_path), "w") as fp:
        json.dump(allres, fp, ensure_ascii=False, indent=1)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=None)
    ap.add_argument("--model", default="convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--data", default="new", choices=["new", "old+new", "old"])
    ap.add_argument("--new-repeat", type=int, default=1, help="train 에서 신규 이미지 반복 횟수 (오버샘플링)")
    ap.add_argument("--crop", default="none", choices=["none", "person"])
    ap.add_argument("--crop-scope", default="all", choices=["all", "new"])
    ap.add_argument("--margins", type=float, nargs=3, default=[0.25, 0.12, 0.08])
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--aug", default="strong", choices=["none", "light", "strong"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="기울기 누적 횟수 (메모리 부족 시 bs 16 x accum 2 = 실효 32)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--drop-path", type=float, default=0.0, help="stochastic depth 비율")
    ap.add_argument("--ema", type=float, default=0.0, help="가중치 EMA decay (0 = 사용 안 함)")
    ap.add_argument("--warmup", type=float, default=1.0, help="warmup epoch 수")
    ap.add_argument("--loss", default="ce", choices=["ce", "focal"])
    ap.add_argument("--ls", type=float, default=0.0)
    ap.add_argument("--balance", default="none", choices=["none", "sampler", "weight"])
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--init-from", default=None, help="기존 체크포인트로 초기화 (별도 Fine-tuning 실험)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--evaluate", default=None)
    ap.add_argument("--on", default="val_new,val_old")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--perturb", default=None)
    ap.add_argument("--force-crop", default=None, choices=[None, "none", "person"])
    ap.add_argument("--cost", action="store_true")
    a = ap.parse_args()
    if a.exp is None and not a.evaluate:
        a.exp = f"{a.model.split('.')[0]}_{a.data}_{a.img}"
    return a


if __name__ == "__main__":
    args = parse()
    if args.evaluate:
        evaluate(args)
    else:
        train(args)

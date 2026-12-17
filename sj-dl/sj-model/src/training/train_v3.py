"""성능 개선 실험 (v3) 학습/평가 — 기존 train.py · train_v2.py 는 수정하지 않고 함수를 재사용한다. 결과는 models/v3/<exp>/.

기준 조건(= 기존 최종 모델 N16 / N18 의 학습 조건, 단 epoch 12 → 6):
    기존+신규 데이터, 신규 x4, 사람 크롭, 224 letterbox, strong aug, CE, AdamW, lr 1e-4(ViT 5e-5), head x10, cosine+warmup 1ep,
    기존 Stage 5 가중치에서 시작, batch 32, seed 42.  체크포인트는 val_new macro-F1 최고 epoch (기존과 같음).
한 번에 한 변수만 바꾼다:
    --view person|upper|hands|dual      EXP 01 크롭 방식
    --img 224|384|448 [--upscale-from 224]   EXP 02 해상도 (upscale-from = 224 수준으로 줄였다가 확대하는 '단순 확대' 대조)
    --balance weight|sampler, --loss focal   EXP 03 불균형 처리
    --extra-train P56                    신규 test 짝을 학습에 추가 (최종 조합 단계 전용; 이때 test_new 는 평가하지 않음)

평가 세트: val_new(P34) · test_new(P56) · val_old · test_old · ext(다른 교실, 이진).  독립 평가셋은 여기서 평가하지 않는다 (eval_v3.py indep, 선정 고정 후).

    ../.venv/bin/python src/training/train_v3.py --exp E00_c_base_s42 --model convnext_tiny.fb_in22k_ft_in1k --init-from models/s5_convnext_t/best.pt
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
from common_v3 import DUAL_VIEWS, DualView, crop_view, limit_side, load_ckpt  # noqa: E402
from train_v1 import (ALL_CLASSES, DEV, MEAN, STD, FocalLoss, build_model, build_transforms, head_params,  # noqa: E402
                   init_from_checkpoint, seed_all)
from train_v2 import load_boxes, load_rows, metrics_v2, softmax  # noqa: E402

OUT_ROOT = os.path.join(ROOT, "models", "v3")
CACHE = os.path.join(ROOT, "sj-data", "v3_cache")
MARGINS = (0.25, 0.12, 0.08)


# ----------------------------------------------------------------------------- data
def split_items(source, split, boxes, pairs=None):
    """→ [(abs_path, y, box)]. pairs 를 주면 신규 데이터에서 그 짝만 (split 무시)."""
    if pairs:
        with open(R(os.path.join(ROOT, "sj-data", "new_splits.csv"))) as fp:
            rows = [(r["path"], ALL_CLASSES.index(r["label"]), "new") for r in csv.DictReader(fp) if r["pair"] in pairs]
    else:
        rows = load_rows(source, split)
    return [(os.path.join(ROOT, p), y, boxes.get(p)) for p, y, _ in rows]


def cache_items(name):
    """ext → y: 1=cheating(경고) 0=정상 / indep → y: 5개 클래스 인덱스."""
    with open(R(os.path.join(CACHE, f"{name}_index.csv")), encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    out = []
    for r in rows:
        y = int(r["y"]) if name == "ext" else ALL_CLASSES.index(r["label"])
        out.append((os.path.join(ROOT, r["path"]), y, (int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"]), 1)))
    return out, rows


class DS3(Dataset):
    _cache = {}

    def __init__(self, items, tf, view="person", upscale_from=None, cache_side=512):
        self.items, self.tf, self.view, self.up, self.cache_side = items, tf, view, upscale_from, cache_side
        self.views = DUAL_VIEWS if view == "dual" else (view,)

    def load(self, p, box, v):
        key = (p, v, self.up, self.cache_side)
        im = DS3._cache.get(key)
        if im is None:
            im = crop_view(Image.open(R(p)).convert("RGB"), box, v, MARGINS)
            im = limit_side(im, self.up)
            if max(im.size) > self.cache_side:
                s = self.cache_side / max(im.size)
                im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)
            DS3._cache[key] = im
        return im

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y, box = self.items[i]
        t = [self.tf(self.load(p, box, v)) for v in self.views]
        return (torch.stack(t) if self.view == "dual" else t[0]), y


def loader(items, tf, a, train=False, sampler=None):
    ds = DS3(items, tf, a.view, a.upscale_from, cache_side=max(512, int(a.img * 1.3)))
    return DataLoader(ds, batch_size=a.bs if train else a.eval_bs, shuffle=train and sampler is None, sampler=sampler,
                      num_workers=a.workers, drop_last=train, persistent_workers=a.workers > 0)


@torch.no_grad()
def predict_logits(model, dl):
    model.eval()
    ls, ys = [], []
    for x, y in dl:
        ls.append(model(x.to(DEV)).float().cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ls)


def ext_metrics(y, prob):
    """다른 교실(이진 라벨): 5개 행동 출력을 정상 vs 경고로 묶어 비교."""
    from sklearn.metrics import roc_auc_score
    warn = prob.argmax(1) != 0
    fpr, fnr = float(warn[y == 0].mean()), float((~warn[y == 1]).mean())
    return dict(n=int(len(y)), auroc=float(roc_auc_score(y, 1 - prob[:, 0])), fpr=fpr, fnr=fnr, balanced_accuracy=1 - (fpr + fnr) / 2)


# ----------------------------------------------------------------------------- model
def make_model(a, nc):
    if a.view == "dual":
        model = DualView(a.model, nc, pretrained=True, drop=a.drop, img=a.img)
        info = None
        if a.init_from:
            ck = torch.load(R(a.init_from), map_location="cpu", weights_only=False)
            assert ck["model"] == a.model and ck["names"] == ALL_CLASSES
            info = model.init_from_single(ck["state_dict"])
        return model, info
    model = build_model(a.model, nc, pretrained=True, drop=a.drop, img=a.img)
    info = None
    if a.init_from:
        ck = torch.load(R(a.init_from), map_location="cpu", weights_only=False)
        assert ck["model"] == a.model, f"{ck['model']} vs {a.model}"
        if ck["img"] != a.img and "vit" in a.model:  # ViT 해상도 변경: 위치 임베딩 보간
            from timm.layers import resample_abs_pos_embed
            sd = ck["state_dict"]
            g = a.img // 16
            sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], (g, g), num_prefix_tokens=1)
            model.load_state_dict(sd)
            info = dict(full="all", pos_embed_resampled=True)
        else:
            info = init_from_checkpoint(model, a.init_from, ALL_CLASSES)
    return model, info


# ----------------------------------------------------------------------------- train
def train(a):
    seed_all(a.seed)
    names, nc = ALL_CLASSES, len(ALL_CLASSES)
    boxes = load_boxes()
    tr_new = split_items("new", "train", boxes)
    extra = split_items("new", None, boxes, pairs=a.extra_train.split(",")) if a.extra_train else []
    tr = split_items("old", "train", boxes) + (tr_new + extra) * a.new_repeat
    drop_y = [ALL_CLASSES.index(c) for c in a.drop_train_labels.split(",")] if a.drop_train_labels else []
    if drop_y:  # E11~: 기존(인터넷 + 기존 교실) 학습 데이터에서 지정 클래스를 뺀다 (예: note → T1 쪽지로 전면 교체, 2026-12-14 사용자 지시)
        n0 = len(tr)
        tr = [x for x in tr if x[1] not in drop_y]
        print(f"  drop-train-labels {a.drop_train_labels}: {n0} -> {len(tr)}", flush=True)
    ind_val = []
    if a.indep_train:  # E08~: 기존 독립 평가셋(e01~e05)을 학습에 사용 (2026-12-14 사용자 결정). 이후 이 세트는 평가용이 아님.
        it, rows = cache_items("indep")
        keep, seen = set(a.indep_train.split(",")), {}
        for x, r in zip(it, rows):
            if r["student_id"] in keep:
                if r["label"] == "normal":  # 2 fps 연속 프레임 → 정상은 stride 로 솎아 냄
                    seen[r["student_id"]] = seen.get(r["student_id"], 0) + 1
                    if seen[r["student_id"]] % a.indep_normal_stride:
                        continue
                tr.append(x)
            elif a.indep_val and r["student_id"] in a.indep_val.split(","):
                ind_val.append(x)
    t1_val = []
    if a.t1_train:  # E09~: T1 추가 촬영본(2026-12-14, 교실 카메라 · 4명) 을 학습에 사용. 영상 단위로 나눔.
        it, rows = cache_items(a.t1_index)
        keep, hold, seen = set(a.t1_train.split(",")), set((a.t1_val or "").split(",")), 0
        for x, r in zip(it, rows):
            if r["video"] in keep:
                if r["label"] == "normal":
                    seen += 1
                    if seen % a.t1_normal_stride:
                        continue
                    tr.append(x)
                else:
                    tr.extend([x] * a.t1_repeat)
            elif r["video"] in hold:
                t1_val.append(x)
    if a.more_index:  # E10~: 검수한 외부 데이터 크롭 (예: ext2 = CheatingDetection + Student Cheating). 경고 행동 x more_repeat, 정상 x1.
        it, rows = cache_items(a.more_index)
        for x, r in zip(it, rows):
            tr.extend([x] * (1 if r["label"] == "normal" else a.more_repeat))
    sets = dict(val_new=split_items("new", "val", boxes), val_old=split_items("old", "val", boxes),
                test_old=split_items("old", "test", boxes))
    if not a.extra_train:
        sets["test_new"] = split_items("new", "test", boxes)
    if ind_val:
        sets["val_indep"] = ind_val
    if t1_val:
        sets["val_t1"] = t1_val
    ext_items, _ = cache_items("ext")
    if a.smoke:  # 코드 점검용 (결과 기록 안 함)
        tr, ext_items, sets = tr[::60], ext_items[::100], {k: v[::8] for k, v in sets.items()}
    tf_tr, tf_ev = build_transforms(a.img, "letterbox", a.aug)
    ytr = np.array([y for _, y, _ in tr])
    counts = np.bincount(ytr, minlength=nc)
    print(f"[{a.exp}] train={counts.tolist()} (new x{a.new_repeat}, extra={a.extra_train or '-'}) view={a.view} img={a.img} "
          f"up={a.upscale_from} loss={a.loss} balance={a.balance} seed={a.seed}", flush=True)
    sampler = None
    if a.balance == "sampler":
        sampler = WeightedRandomSampler(torch.tensor((1.0 / counts)[ytr], dtype=torch.double), len(ytr), replacement=True)
    dl_tr = loader(tr, tf_tr, a, train=True, sampler=sampler)
    dls = {k: loader(v, tf_ev, a) for k, v in sets.items()}
    dl_ext = loader(ext_items, tf_ev, a)

    model, init_info = make_model(a, nc)
    print(f"  init: {init_info}", flush=True)
    model = model.to(DEV)
    hid = head_params(model)
    groups = [dict(params=[p for p in model.parameters() if id(p) not in hid], lr=a.lr),
              dict(params=[p for p in model.parameters() if id(p) in hid], lr=a.lr * a.head_lr_mult)]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    spe = len(dl_tr) // a.accum
    steps, warm = a.epochs * spe, max(1, int(a.warmup * spe))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    cw = None
    if a.balance == "weight":
        cw = torch.tensor(counts.sum() / (nc * np.maximum(counts, 1)), dtype=torch.float32, device=DEV)
    crit = FocalLoss(2.0, cw, 0.0) if a.loss == "focal" else nn.CrossEntropyLoss(weight=cw)

    out = os.path.join(OUT_ROOT, a.exp)
    os.makedirs(R(out), exist_ok=True)
    os.makedirs(os.path.dirname(R(os.path.join(out, "best.pt"))), exist_ok=True)   # 가중치는 weights/ 에 따로 저장
    best, hist, t0 = None, [], time.time()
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
            tl += loss.item() * x.size(0)
            n += x.size(0)
        yn, ln = predict_logits(model, dls["val_new"])
        mn = metrics_v2(yn, softmax(ln))
        yo, lo = predict_logits(model, dls["val_old"])
        mo = metrics_v2(yo, softmax(lo))
        score = mn["macro_f1"] + 1e-3 * (mn["auroc_normal_vs_warning"] or 0)
        if drop_y:  # 뺀 클래스의 기존 방식 검증 이미지는 체크포인트 선정에서도 뺀다 (PROTOCOL E11)
            mk = ~np.isin(yn, drop_y)
            ms = metrics_v2(yn[mk], softmax(ln)[mk])
            kept = [c for k, c in enumerate(ALL_CLASSES) if k not in drop_y]
            sel_f1 = float(np.mean([ms["per_class"][c]["f1"] for c in kept]))
            score = sel_f1 + 1e-3 * (ms["auroc_normal_vs_warning"] or 0)
            print(f"       select(val_new, {a.drop_train_labels} 제외) f1={sel_f1:.4f} fpr={ms['fpr_normal_as_warning']:.3f} fnr={ms['fnr_warning_as_normal']:.3f}", flush=True)
        if "val_indep" in dls:  # 참고용 출력 (체크포인트 선정에는 쓰지 않음)
            yi, li = predict_logits(model, dls["val_indep"])
            mi = metrics_v2(yi, softmax(li))
            print(f"       val_indep f1={mi['macro_f1']:.4f} fpr={mi['fpr_normal_as_warning']:.3f} fnr={mi['fnr_warning_as_normal']:.3f}", flush=True)
        if "val_t1" in dls:  # 참고용 출력 (체크포인트 선정에는 쓰지 않음)
            yi, li = predict_logits(model, dls["val_t1"])
            pi = li.argmax(1)
            rc = [round(float((pi[yi == k] == k).mean()), 2) if (yi == k).any() else None for k in range(nc)]
            print(f"       val_t1 recall={rc} fpr={float((pi[yi == 0] > 0).mean()):.3f}", flush=True)
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, val_new_macro_f1=mn["macro_f1"], val_new_fpr=mn["fpr_normal_as_warning"],
                         val_new_fnr=mn["fnr_warning_as_normal"], val_old_macro_f1=mo["macro_f1"], time=time.time() - t0))
        print(f"  ep{ep + 1:02d} loss={tl / n:.4f} | new f1={mn['macro_f1']:.4f} fpr={mn['fpr_normal_as_warning']:.3f} "
              f"fnr={mn['fnr_warning_as_normal']:.3f} | old f1={mo['macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if best is None or score > best[0]:
            best = (score, ep + 1)
            torch.save(model.state_dict(), R(os.path.join(out, "best_state.pt")))
    train_time = time.time() - t0
    model.load_state_dict(torch.load(R(os.path.join(out, "best_state.pt")), map_location=DEV))
    ckpt = dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, model=a.model, names=names, task="multiclass",
                classes=names, img=a.img, resize="letterbox", mean=MEAN, std=STD, threshold=None, crop="person", crop_scope="all",
                margins=list(MARGINS), view=a.view, upscale_from=a.upscale_from, version="v3", exp=a.exp)
    torch.save(ckpt, R(os.path.join(out, "best.pt")))
    os.remove(R(os.path.join(out, "best_state.pt")))
    res = dict(args=vars(a), init_info=init_info, best_epoch=best[1], train_time_s=train_time, train_counts=counts.tolist(), history=hist)
    for tag, dl in dls.items():
        y, lg = predict_logits(model, dl)
        res[tag] = metrics_v2(y, softmax(lg))
        np.save(R(os.path.join(out, f"{tag}_logits.npy")), lg)
        np.save(R(os.path.join(out, f"{tag}_labels.npy")), y)
    if "test_new" in dls:  # dev_new = val_new + test_new (신규 교실 4명, 271장) — 설정 선정용
        y = np.concatenate([np.load(R(os.path.join(out, f"{t}_labels.npy"))) for t in ("val_new", "test_new")])
        lg = np.concatenate([np.load(R(os.path.join(out, f"{t}_logits.npy"))) for t in ("val_new", "test_new")])
        res["dev_new"] = metrics_v2(y, softmax(lg))
    y, lg = predict_logits(model, dl_ext)
    np.save(R(os.path.join(out, "ext_logits.npy")), lg)
    np.save(R(os.path.join(out, "ext_labels.npy")), y)
    res["ext"] = ext_metrics(y, softmax(lg))
    # 추론 속도 (batch 1, MPS)
    x = torch.randn(1, *((2, 3) if a.view == "dual" else (3,)), a.img, a.img, device=DEV)
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(x)
        ts = []
        for _ in range(20):
            t = time.perf_counter()
            model(x).cpu()
            ts.append((time.perf_counter() - t) * 1000)
    res["latency_ms_mps"] = float(np.median(ts))
    res["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
    with open(R(os.path.join(out, "metrics.json")), "w") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)

    def g(tag, k):
        return round(res[tag][k], 4) if tag in res and res[tag].get(k) is not None else ""
    row = dict(exp=a.exp, model=a.model.split(".")[0], view=a.view, img=a.img, upscale_from=a.upscale_from or "", loss=a.loss,
               balance=a.balance, extra_train=(a.extra_train or "") + (f"indep:{a.indep_train}" if a.indep_train else "") + (f"{a.t1_index}:{a.t1_train}" if a.t1_train else "") + (f"+{a.more_index}" if a.more_index else "") + (f"-old:{a.drop_train_labels}" if a.drop_train_labels else ""), epochs=a.epochs, seed=a.seed, best_epoch=best[1],
               vn_f1=g("val_new", "macro_f1"), vn_fpr=g("val_new", "fpr_normal_as_warning"), vn_fnr=g("val_new", "fnr_warning_as_normal"),
               tn_f1=g("test_new", "macro_f1"), tn_fpr=g("test_new", "fpr_normal_as_warning"), tn_fnr=g("test_new", "fnr_warning_as_normal"),
               dev_f1=g("dev_new", "macro_f1"), dev_recall=g("dev_new", "macro_recall"), dev_fpr=g("dev_new", "fpr_normal_as_warning"),
               dev_fnr=g("dev_new", "fnr_warning_as_normal"), dev_auroc=g("dev_new", "auroc_normal_vs_warning"),
               vo_f1=g("val_old", "macro_f1"), to_f1=g("test_old", "macro_f1"),
               ext_auroc=round(res["ext"]["auroc"], 4), ext_fpr=round(res["ext"]["fpr"], 4), ext_fnr=round(res["ext"]["fnr"], 4),
               ms_mps=round(res["latency_ms_mps"], 1), train_s=round(train_time))
    if a.smoke:
        print(json.dumps(row, ensure_ascii=False))
        return
    log = os.path.join(OUT_ROOT, "experiments_v3.csv")
    rows = []
    if os.path.exists(R(log)):
        with open(R(log)) as fp:
            rows = [r for r in csv.DictReader(fp) if r["exp"] != a.exp]
    with open(R(log), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(row), restval="")
        w.writeheader()
        w.writerows(rows + [row])
    print(json.dumps(row, ensure_ascii=False), flush=True)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--view", default="person", choices=["person", "upper", "hands", "dual"])
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--upscale-from", type=int, default=None)
    ap.add_argument("--loss", default="ce", choices=["ce", "focal"])
    ap.add_argument("--balance", default="none", choices=["none", "sampler", "weight"])
    ap.add_argument("--extra-train", default=None)
    ap.add_argument("--new-repeat", type=int, default=4)
    ap.add_argument("--indep-train", default=None, help="학습에 넣을 독립셋 학생 (예: e01,e02,e03,e05)")
    ap.add_argument("--indep-val", default=None, help="학습에서 빼고 참고 평가할 독립셋 학생 (예: e04)")
    ap.add_argument("--indep-normal-stride", type=int, default=2)
    ap.add_argument("--t1-train", default=None, help="학습에 넣을 T1 영상 (예: r0b,r1,r2,r6)")
    ap.add_argument("--t1-index", default="t1", help="T1 인덱스 이름 (t1 = 최초 라벨, t1v2 = 사용자 정답으로 고친 라벨)")
    ap.add_argument("--t1-val", default=None, help="학습에서 빼고 참고 평가할 T1 영상 (예: r3)")
    ap.add_argument("--t1-repeat", type=int, default=4, help="T1 경고 행동 크롭 반복 횟수 (신규 데이터 new-repeat 와 같은 값)")
    ap.add_argument("--t1-normal-stride", type=int, default=2)
    ap.add_argument("--more-index", default=None, help="추가 학습 인덱스 이름 (sj-data/v3_cache/<이름>_index.csv, 예: ext2)")
    ap.add_argument("--more-repeat", type=int, default=4)
    ap.add_argument("--drop-train-labels", default=None, help="기존(old·new) 학습 데이터에서 뺄 클래스 (예: note). 선정용 val_new 에서도 같은 클래스를 뺀다")
    ap.add_argument("--aug", default="strong")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--warmup", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    train(parse())

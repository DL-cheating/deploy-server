"""이미지 기반 시험 응시자 행동 인식 - 학습/평가 스크립트.

예시 (sj-model/ 에서 실행):
    # Stage 1: 정상(normal) vs 부정행위 의심(suspicious) 이진 분류
    python src/training/train_v1.py --task binary --model resnet50.a1_in1k --exp s1_resnet50
    # 학습된 체크포인트를 test / 외부 영상셋에서 최종 평가 (모델 선정 이후에만 사용)
    python src/training/train_v1.py --evaluate models/s1_resnet50/best.pt --on test,video

데이터 분할은 prepare_data.py 가 만든 sj-data/splits.csv (그룹 단위, 누수 방지)를 사용.
모델 선정은 val 지표로만 하고, test 는 최종 평가에서만 본다.
"""
import sys
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
ALL_CLASSES = ["normal", "note", "passing", "looking_around", "phone_use"]
WARNING_CLASSES = ALL_CLASSES[1:]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- data
def task_classes(task, classes):
    """task 별 출력 클래스. binary: normal vs suspicious(그 외 전부)."""
    if task == "binary":
        return ["normal", "suspicious"]
    return classes


def map_label(task, label, classes):
    if task == "binary":
        return 0 if label == "normal" else 1
    return classes.index(label)


def load_split(split, classes):
    with open(R(os.path.join(ROOT, "sj-data", "splits.csv"))) as fp:
        rows = [r for r in csv.DictReader(fp) if r["split"] == split and r["label"] in classes]
    return [(os.path.join(ROOT, r["path"]), r["label"]) for r in rows]


def load_video(classes=None):
    """외부 영상 인물 크롭. activity 는 클립 단위 라벨(프레임 단위 아님)."""
    p = os.path.join(ROOT, "sj-data", "video_manifest.csv")
    if not os.path.exists(R(p)):
        return []
    with open(R(p)) as fp:
        return [r for r in csv.DictReader(fp)]


class Letterbox:
    """종횡비 유지 + 패딩 (사람 크롭은 세로로 긴 경우가 많음)."""

    def __init__(self, size, fill=(124, 116, 104)):
        self.size, self.fill = size, fill

    def __call__(self, im):
        w, h = im.size
        s = self.size / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        out = Image.new("RGB", (self.size, self.size), self.fill)
        out.paste(im, ((self.size - im.size[0]) // 2, (self.size - im.size[1]) // 2))
        return out


class RandomDownscale:
    """저해상도 지름길 학습 방지: 모든 클래스에 무작위 다운스케일-업스케일."""

    def __init__(self, p=0.3, min_side=(40, 120)):
        self.p, self.min_side = p, min_side

    def __call__(self, im):
        if random.random() > self.p:
            return im
        w, h = im.size
        t = random.randint(*self.min_side)
        s = t / min(w, h)
        if s >= 1:
            return im
        return im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)


def build_transforms(img, resize, aug):
    base = Letterbox(img) if resize == "letterbox" else T.Resize((img, img), interpolation=T.InterpolationMode.BICUBIC)
    norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
    ev = T.Compose([base] + norm)
    if aug == "none":
        tr = T.Compose([base] + norm)
    elif aug == "light":
        tr = T.Compose([base, T.RandomHorizontalFlip()] + norm)
    else:  # strong
        pre = [RandomDownscale(0.3), T.RandomGrayscale(0.15)]
        if resize == "letterbox":
            geo = [Letterbox(int(img * 1.15)), T.RandomResizedCrop(img, scale=(0.6, 1.0), ratio=(0.8, 1.25))]
        else:
            geo = [T.RandomResizedCrop(img, scale=(0.5, 1.0), ratio=(0.6, 1.4))]
        tr = T.Compose(pre + geo + [
            T.RandomHorizontalFlip(),
            T.RandomApply([T.RandomRotation(12)], p=0.3),
            T.ColorJitter(0.3, 0.3, 0.3, 0.05),
            T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.15),
        ] + norm + [T.RandomErasing(p=0.25, scale=(0.02, 0.15))])
    return tr, ev


class ImgDS(Dataset):
    _cache = {}

    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def load(self, p):
        im = ImgDS._cache.get(p)
        if im is None:
            im = Image.open(R(p)).convert("RGB")
            if max(im.size) > 512:  # 메모리 절약용 캐시 축소 (입력 해상도보다 충분히 큼)
                s = 512 / max(im.size)
                im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)
            ImgDS._cache[p] = im
        return im

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(self.load(p)), y


# ----------------------------------------------------------------------------- models
class SimpleCNN(nn.Module):
    """사전학습 없는 기준선 CNN."""

    def __init__(self, nc):
        super().__init__()
        ch = [3, 32, 64, 128, 256, 384]
        layers = []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                       nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                       nn.MaxPool2d(2)]
        self.f = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(ch[-1], nc))

    def forward(self, x):
        return self.head(self.f(x))


def build_model(name, nc, pretrained=True, drop=0.2, img=224):
    if name == "simplecnn":
        return SimpleCNN(nc)
    import timm
    kw = dict(pretrained=pretrained, num_classes=nc, drop_rate=drop)
    if any(k in name for k in ("vit", "swin", "deit", "eva")):
        kw["img_size"] = img
    return timm.create_model(name, **kw)


def init_from_checkpoint(model, path, new_names):
    """누적 학습: 이전 Stage 체크포인트로 초기화.
    shape 가 같은 파라미터는 그대로 복사, 분류기(출력 차원=클래스 수)는 클래스 이름이 같은 행만 복사하고
    새 클래스 행은 새 모델의 초기값 유지. 반환: 복사/부분복사/미복사 개수."""
    ck = torch.load(R(path), map_location="cpu", weights_only=False)
    old_names, old = ck["names"], ck["state_dict"]
    sd = model.state_dict()
    full = part = skip = 0
    for k, v in sd.items():
        if k not in old:
            skip += 1
            continue
        o = old[k]
        if o.shape == v.shape and not (v.dim() >= 1 and v.shape[0] == len(new_names) and old_names != new_names
                                       and o.shape[0] == len(old_names) and k in _head_keys(model)):
            sd[k] = o.clone()
            full += 1
        elif o.dim() >= 1 and o.shape[0] == len(old_names) and v.shape[0] == len(new_names) and o.shape[1:] == v.shape[1:]:
            nv = v.clone()
            for i, n in enumerate(new_names):
                if n in old_names:
                    nv[i] = o[old_names.index(n)]
            sd[k] = nv
            part += 1
        else:
            skip += 1
    model.load_state_dict(sd)
    return dict(full=full, partial_head=part, skipped=skip, from_names=old_names)


def _head_keys(model):
    ids = head_params(model)
    return {n for n, p in model.named_parameters() if id(p) in ids}


def head_params(model):
    """분류기(head) 파라미터 이름 집합 (linear probe / 차등 학습률용)."""
    if hasattr(model, "get_classifier"):
        clf = model.get_classifier()
        ids = {id(p) for p in clf.parameters()}
    else:
        ids = {id(p) for p in model.head.parameters()}
    return ids


# ----------------------------------------------------------------------------- loss
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, ls=0.0):
        super().__init__()
        self.g, self.w, self.ls = gamma, weight, ls

    def forward(self, logits, y):
        ce = F.cross_entropy(logits, y, weight=self.w, reduction="none", label_smoothing=self.ls)
        pt = torch.exp(-F.cross_entropy(logits, y, reduction="none"))
        return ((1 - pt) ** self.g * ce).mean()


# ----------------------------------------------------------------------------- metrics
def compute_metrics(y, prob, names, thr=None):
    """y: (N,), prob: (N,K). names[0] == 'normal' 로 가정 (오탐/미탐 정의).
    thr: binary 일 때 suspicious 판정 임계값 (None -> argmax)."""
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
    y = np.asarray(y)
    if thr is not None and len(names) == 2:
        pred = (prob[:, 1] >= thr).astype(int)
    else:
        pred = prob.argmax(1)
    K = len(names)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(K)), zero_division=0)
    cm = confusion_matrix(y, pred, labels=list(range(K)))
    is_norm, pred_norm = (y == 0), (pred == 0)
    m = dict(
        n=int(len(y)), accuracy=float((pred == y).mean()),
        macro_f1=float(f1_score(y, pred, average="macro", labels=list(range(K)), zero_division=0)),
        per_class={names[k]: dict(precision=float(p[k]), recall=float(r[k]), f1=float(f[k]), support=int(s[k]))
                   for k in range(K)},
        confusion_matrix=cm.tolist(),
        # 오탐률: 정상 이미지를 경고 행동으로 판단한 비율 / 미탐률: 경고 행동 이미지를 정상으로 판단한 비율
        fpr_normal_as_warning=float((~pred_norm[is_norm]).mean()) if is_norm.any() else None,
        fnr_warning_as_normal=float(pred_norm[~is_norm].mean()) if (~is_norm).any() else None,
    )
    try:
        warn_score = 1 - prob[:, 0]
        m["auroc_normal_vs_warning"] = float(roc_auc_score((~is_norm).astype(int), warn_score))
    except ValueError:
        m["auroc_normal_vs_warning"] = None
    if thr is not None:
        m["threshold"] = float(thr)
    return m


def tune_threshold(y, prob, max_fpr=None):
    """val 에서 suspicious 임계값 결정: macro-F1 최대 (max_fpr 지정 시 정상 오탐률 제약)."""
    from sklearn.metrics import f1_score
    y = np.asarray(y)
    best = (-1, 0.5)
    for t in np.linspace(0.05, 0.95, 91):
        pred = (prob[:, 1] >= t).astype(int)
        fpr = pred[y == 0].mean()
        if max_fpr is not None and fpr > max_fpr:
            continue
        f = f1_score(y, pred, average="macro")
        if f > best[0]:
            best = (f, float(t))
    return best[1]


@torch.no_grad()
def predict_probs(model, loader, tta=False):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        x = x.to(DEV)
        lo = model(x)
        if tta:
            lo = (lo + model(torch.flip(x, dims=[3]))) / 2
        ps.append(F.softmax(lo.float(), 1).cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def model_cost(model, img):
    """파라미터 수, GFLOPs, 이미지 1장 추론 시간(ms, MPS/CPU)."""
    from torch.utils.flop_counter import FlopCounterMode
    model = model.eval()
    params = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, 3, img, img)
    m_cpu = model.to("cpu")
    try:
        with FlopCounterMode(display=False) as fc:
            m_cpu(x)
        gflops = fc.get_total_flops() / 2e9  # MACs 기준이 아닌 FLOPs/2 = GMACs
    except Exception:
        gflops = None
    res = dict(params_m=params / 1e6, gmacs=gflops)
    for dev in (["mps"] if DEV == "mps" else []) + ["cpu"]:
        m = model.to(dev)
        xx = x.to(dev)
        with torch.no_grad():
            for _ in range(5):
                m(xx)
            if dev == "mps":
                torch.mps.synchronize()
            ts = []
            for _ in range(20):
                t = time.perf_counter()
                m(xx)
                if dev == "mps":
                    torch.mps.synchronize()
                ts.append((time.perf_counter() - t) * 1000)
        res[f"latency_ms_{dev}"] = float(np.median(ts))
    model.to(DEV)
    return res


# ----------------------------------------------------------------------------- train
def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def train(a):
    seed_all(a.seed)
    classes = a.classes.split(",")
    names = task_classes(a.task, classes)
    nc = len(names)
    tr_items = [(p, map_label(a.task, l, classes)) for p, l in load_split("train", classes)]
    va_items = [(p, map_label(a.task, l, classes)) for p, l in load_split("val", classes)]
    tf_tr, tf_ev = build_transforms(a.img, a.resize, a.aug)
    ytr = np.array([y for _, y in tr_items])
    counts = np.bincount(ytr, minlength=nc)
    print(f"[{a.exp}] classes={names} train={counts.tolist()} val={np.bincount([y for _, y in va_items], minlength=nc).tolist()}")

    sampler = None
    if a.balance == "sampler":
        w = (1.0 / counts)[ytr]
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(ytr), replacement=True)
    nw = a.workers
    dl_tr = DataLoader(ImgDS(tr_items, tf_tr), batch_size=a.bs, shuffle=sampler is None, sampler=sampler,
                       num_workers=nw, drop_last=True, persistent_workers=nw > 0)
    dl_va = DataLoader(ImgDS(va_items, tf_ev), batch_size=64, num_workers=nw, persistent_workers=nw > 0)

    model = build_model(a.model, nc, pretrained=not a.scratch, drop=a.drop, img=a.img)
    init_info = None
    if a.init_from:
        ck_model = torch.load(R(a.init_from), map_location="cpu", weights_only=False)["model"]
        assert ck_model == a.model, f"init-from architecture mismatch: {ck_model} vs {a.model}"
        init_info = init_from_checkpoint(model, a.init_from, names)
        print(f"  init from {a.init_from}: {init_info}")
    model = model.to(DEV)
    hid = head_params(model) if a.model != "simplecnn" else set()
    if a.freeze:
        for p in model.parameters():
            if id(p) not in hid:
                p.requires_grad = False
    head = [p for p in model.parameters() if id(p) in hid and p.requires_grad]
    body = [p for p in model.parameters() if id(p) not in hid and p.requires_grad]
    groups = [dict(params=body, lr=a.lr)] if body else []
    groups.append(dict(params=head, lr=a.lr * a.head_lr_mult))
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    steps = a.epochs * len(dl_tr)
    warm = len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    cw = None
    if a.balance == "weight":
        cw = torch.tensor(counts.sum() / (nc * counts), dtype=torch.float32, device=DEV)
    if a.loss == "focal":
        crit = FocalLoss(2.0, cw, a.ls)
    else:
        crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=a.ls)

    out = os.path.join(ROOT, "models", a.exp)
    os.makedirs(R(out), exist_ok=True)
    os.makedirs(os.path.dirname(R(os.path.join(out, "best.pt"))), exist_ok=True)   # 가중치는 weights/ 에 따로 저장
    best, hist, bad = None, [], 0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tl, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(DEV), y.to(DEV)
            if a.mixup > 0 and random.random() < 0.5:
                lam = np.random.beta(a.mixup, a.mixup)
                idx = torch.randperm(x.size(0), device=DEV)
                x = lam * x + (1 - lam) * x[idx]
                lo = model(x)
                loss = lam * crit(lo, y) + (1 - lam) * crit(lo, y[idx])
            else:
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tl += loss.item() * x.size(0)
            n += x.size(0)
        yv, pv = predict_probs(model, dl_va)
        mv = compute_metrics(yv, pv, names)
        score = mv["macro_f1"] + 1e-3 * (mv["auroc_normal_vs_warning"] or 0)
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, val_macro_f1=mv["macro_f1"], val_acc=mv["accuracy"],
                         val_auroc=mv["auroc_normal_vs_warning"], val_fpr=mv["fpr_normal_as_warning"],
                         time=time.time() - t0))
        print(f"  ep{ep + 1:02d} loss={tl / n:.4f} val_f1={mv['macro_f1']:.4f} acc={mv['accuracy']:.4f} "
              f"auroc={mv['auroc_normal_vs_warning']:.4f} fpr={mv['fpr_normal_as_warning']:.3f} ({time.time() - t0:.0f}s)")
        if best is None or score > best[0]:
            best, bad = (score, ep + 1), 0
            torch.save(model.state_dict(), R(os.path.join(out, "best_state.pt")))
        else:
            bad += 1
            if a.patience and bad >= a.patience:
                print("  early stop")
                break

    model.load_state_dict(torch.load(R(os.path.join(out, "best_state.pt")), map_location=DEV))
    yv, pv = predict_probs(model, dl_va)
    _, pv_tta = predict_probs(model, dl_va, tta=True)
    res = dict(args=vars(a), names=names, init_info=init_info, best_epoch=best[1], train_time_s=time.time() - t0, history=hist,
               val=compute_metrics(yv, pv, names), val_tta=compute_metrics(yv, pv_tta, names))
    if nc == 2:
        thr = tune_threshold(yv, pv)
        res["val_threshold"] = thr
        res["val_at_threshold"] = compute_metrics(yv, pv, names, thr)
    res["cost"] = model_cost(model, a.img)
    ckpt = dict(state_dict=model.state_dict(), model=a.model, names=names, task=a.task, classes=classes,
                img=a.img, resize=a.resize, mean=MEAN, std=STD, threshold=res.get("val_threshold"))
    torch.save(ckpt, R(os.path.join(out, "best.pt")))
    os.remove(R(os.path.join(out, "best_state.pt")))
    np.save(R(os.path.join(out, "val_probs.npy")), pv)
    np.save(R(os.path.join(out, "val_labels.npy")), yv)
    with open(R(os.path.join(out, "metrics.json")), "w") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)
    v = res["val"]
    row = dict(exp=a.exp, task=a.task, classes="|".join(names), init_from=a.init_from or "", model=a.model, img=a.img, resize=a.resize, aug=a.aug, loss=a.loss,
               balance=a.balance, freeze=a.freeze, lr=a.lr, epochs=a.epochs, seed=a.seed, best_epoch=best[1],
               val_acc=round(v["accuracy"], 4), val_macro_f1=round(v["macro_f1"], 4),
               val_auroc=round(v["auroc_normal_vs_warning"] or 0, 4), val_fpr=round(v["fpr_normal_as_warning"], 4),
               val_fnr=round(v["fnr_warning_as_normal"], 4), val_tta_f1=round(res["val_tta"]["macro_f1"], 4),
               params_m=round(res["cost"]["params_m"], 2), gmacs=round(res["cost"]["gmacs"] or 0, 2),
               ms_mps=round(res["cost"].get("latency_ms_mps", 0), 1), ms_cpu=round(res["cost"]["latency_ms_cpu"], 1),
               train_s=round(res["train_time_s"]))
    log = os.path.join(ROOT, "models", "experiments.csv")
    new = not os.path.exists(R(log))
    with open(R(log), "a", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, ensure_ascii=False))
    return res


# ----------------------------------------------------------------------------- final evaluation
def load_ckpt(path):
    ck = torch.load(R(path), map_location="cpu", weights_only=False)
    m = build_model(ck["model"], len(ck["names"]), pretrained=False, drop=0.0, img=ck["img"])
    m.load_state_dict(ck["state_dict"])
    return m.to(DEV).eval(), ck


def evaluate(a):
    model, ck = load_ckpt(a.evaluate)
    names, classes = ck["names"], ck["classes"]
    _, tf_ev = build_transforms(ck["img"], ck["resize"], "none")
    out = {}
    for which in a.on.split(","):
        if which in ("val", "test"):
            items = [(p, map_label(ck["task"], l, classes)) for p, l in load_split(which, classes)]
            y, pr = predict_probs(model, DataLoader(ImgDS(items, tf_ev), batch_size=64))
            out[which] = compute_metrics(y, pr, names)
            if ck.get("threshold") is not None:
                out[which + "_at_val_threshold"] = compute_metrics(y, pr, names, ck["threshold"])
            np.save(R(os.path.join(os.path.dirname(a.evaluate), f"{which}_probs.npy")), pr)
            np.save(R(os.path.join(os.path.dirname(a.evaluate), f"{which}_labels.npy")), y)
            with open(R(os.path.join(os.path.dirname(a.evaluate), f"{which}_paths.json")), "w") as fp:
                json.dump([p for p, _ in items], fp)
        elif which == "video":
            rows = load_video()
            items = [(os.path.join(ROOT, r["path"]), 0) for r in rows]
            _, pr = predict_probs(model, DataLoader(ImgDS(items, tf_ev), batch_size=64))
            thr = ck.get("threshold") or 0.5
            warn = (1 - pr[:, 0]) if len(names) > 2 else pr[:, 1]
            flag = warn >= (thr if len(names) == 2 else 0.5)
            agg = {}
            for r, f_, w_ in zip(rows, flag, warn):
                k = r["activity"]
                agg.setdefault(k, []).append((f_, w_))
            out["video_flag_rate_by_clip_activity"] = {
                k: dict(n=len(v), flag_rate=float(np.mean([f for f, _ in v])),
                        mean_warning_prob=float(np.mean([w for _, w in v]))) for k, v in agg.items()}
            np.save(R(os.path.join(os.path.dirname(a.evaluate), "video_probs.npy")), pr)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    with open(R(os.path.join(os.path.dirname(a.evaluate), "final_eval.json")), "w") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)


@torch.no_grad()
def oneclass(a):
    """정상 이미지만으로 학습하는 one-class 이상탐지 (사전학습 특징 + kNN / Mahalanobis).
    이진 분류와 동일한 val 셋에서 평가해 '정상만 학습' 접근의 한계를 확인한다."""
    import timm
    from sklearn.metrics import roc_auc_score
    classes = a.classes.split(",")
    names = ["normal", "suspicious"]
    m = timm.create_model(a.model, pretrained=True, num_classes=0).to(DEV).eval()
    _, tf_ev = build_transforms(a.img, a.resize, "none")

    def feats(split):
        items = [(p, map_label("binary", l, classes)) for p, l in load_split(split, classes)]
        ys, fs = [], []
        for x, y in DataLoader(ImgDS(items, tf_ev), batch_size=64, num_workers=a.workers):
            f = m(x.to(DEV))
            fs.append(F.normalize(f, dim=1).cpu().numpy())
            ys.append(y.numpy())
        return np.concatenate(ys), np.concatenate(fs)

    ytr, ftr = feats("train")
    yva, fva = feats("val")
    fn = ftr[ytr == 0]  # 정상만 사용
    out = {}
    # kNN 거리 (k=5)
    sim = fva @ fn.T
    knn = 1 - np.sort(sim, 1)[:, -5:].mean(1)
    # Mahalanobis (shrinkage 공분산)
    from sklearn.covariance import LedoitWolf
    lw = LedoitWolf().fit(fn)
    maha = lw.mahalanobis(fva)
    for k, s in (("knn5", knn), ("mahalanobis", maha)):
        s01 = (s - s.min()) / (s.max() - s.min() + 1e-9)
        prob = np.stack([1 - s01, s01], 1)
        thr = tune_threshold(yva, prob)
        r = compute_metrics(yva, prob, names, thr)
        r["auroc_normal_vs_warning"] = float(roc_auc_score(yva, s))
        r["note"] = "threshold 를 val 에서 맞춤 -> 낙관적 추정치"
        out[k] = r
        print(k, f"auroc={r['auroc_normal_vs_warning']:.4f} macroF1@valthr={r['macro_f1']:.4f} "
                 f"fpr={r['fpr_normal_as_warning']:.3f} fnr={r['fnr_warning_as_normal']:.3f}")
    od = os.path.join(ROOT, "models", a.exp)
    os.makedirs(R(od), exist_ok=True)
    with open(R(os.path.join(od, "metrics.json")), "w") as fp:
        json.dump(dict(args=vars(a), val=out), fp, ensure_ascii=False, indent=1)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="binary", choices=["binary", "multiclass"])
    ap.add_argument("--classes", default="normal,note,looking_around,phone_use")
    ap.add_argument("--model", default="resnet50.a1_in1k")
    ap.add_argument("--exp", default=None)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--resize", default="letterbox", choices=["letterbox", "squash"])
    ap.add_argument("--aug", default="strong", choices=["none", "light", "strong"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--loss", default="ce", choices=["ce", "focal"])
    ap.add_argument("--ls", type=float, default=0.0, help="label smoothing")
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--balance", default="none", choices=["none", "sampler", "weight"])
    ap.add_argument("--freeze", action="store_true", help="backbone 고정 (linear probe)")
    ap.add_argument("--scratch", action="store_true", help="사전학습 가중치 미사용")
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--init-from", default=None, help="이전 Stage 체크포인트 (누적 학습 warm start)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--evaluate", default=None, help="체크포인트 경로 -> 평가만 수행")
    ap.add_argument("--on", default="test,video")
    ap.add_argument("--oneclass", action="store_true", help="정상만 사용하는 one-class 이상탐지 실험")
    a = ap.parse_args()
    if a.exp is None:
        a.exp = f"{a.task}_{a.model.split('.')[0]}_{a.img}"
    return a


if __name__ == "__main__":
    args = parse()
    if args.evaluate:
        evaluate(args)
    elif args.oneclass:
        oneclass(args)
    else:
        train(args)

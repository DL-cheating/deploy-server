"""데이터 분석/정제 + 누수 방지 분할 + 영상 프레임 인물 크롭 생성.

사용법 (sj-model/ 에서 실행):
    python prepare_data.py split          # sj-data/splits.csv, sj-data/data_report.json 생성
    python prepare_data.py video          # sj-data/video_frames/ 인물 크롭 + video_manifest.csv 생성

모든 경로는 이 파일 기준 상대 경로.
"""
import collections
import csv
import json
import os
import re
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(ROOT, "sj-data", "images")
VIDEO_DIR = os.path.join(ROOT, "sj-data", "sj-image", "Dataset_cheating")
CLASSES = ["normal", "note", "passing", "looking_around", "phone_use"]
SEED = 42

# 라벨 충돌로 판단할 phash 해밍 거리 (클래스가 다른데 거의 동일한 이미지)
CONFLICT_THR = 4
# 같은 그룹으로 묶을 phash 거리 (근접 중복 / 같은 장면 연속 프레임)
GROUP_THR = 8
# 이 크기 이상의 그룹(같은 촬영 세션)은 평가 분할 편향을 막기 위해 train 에 고정
BIG_GROUP = 60


def rel(p):
    return os.path.relpath(p, ROOT)


def stem_key(fname):
    """파일명에서 원본(영상/연속촬영/증강 복제) 단위 키 추출. 숫자만 남는 이름은 None (모호)."""
    s = fname.lower()
    s = re.sub(r"\.(jpg|jpeg|png)$", "", s)
    s = re.sub(r"\.rf\.[0-9a-f]+$", "", s)
    s = re.sub(r"^rf(train|valid|test)_", "", s)
    for pat in (r"(\d+_.*?__[a-z]{2}_\d+)__t",  # 03_looking_around__la_005__t000..
                r"(.*?mov)[-_]\d+",              # img_3485_mov-0254
                r"(.*?burst)\d+",
                r"(.*?mp4)[-_]"):
        m = re.match(pat, s)
        if m:
            return m.group(1)
    s = re.sub(r"(-copy|_\d)+(_jpg)?$", "", s)
    s = re.sub(r"(_jpg|_png|_jpeg)+$", "", s)
    if re.fullmatch(r"\d+", s):
        return None
    return s


def manual_exclude(cls, fname):
    """라벨링 기준상 제외 (notes.md '정상 행동 학습 기준' 참고)."""
    f = fname.lower()
    if cls == "normal" and "earphone" in f:
        return "normal 폴더 내 이어폰 사용 의심 (5개 클래스 체계 밖의 부정행위 -> 모호)"
    return None


def cmd_split():
    import imagehash
    from sklearn.model_selection import StratifiedGroupKFold

    rows = []
    for c in CLASSES:
        d = os.path.join(IMG_DIR, c)
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            p = os.path.join(d, f)
            try:
                im = Image.open(p).convert("RGB")
            except Exception as e:  # 손상 파일
                rows.append(dict(path=rel(p), label=c, w=0, h=0, hash=None, excluded=f"읽기 실패 {e}"))
                continue
            ex = manual_exclude(c, f)
            if min(im.size) < 32:
                ex = ex or "저해상도 (짧은 변 < 32px)"
            rows.append(dict(path=rel(p), label=c, w=im.size[0], h=im.size[1],
                             hash=imagehash.phash(im, hash_size=8), excluded=ex))

    ok = [i for i, r in enumerate(rows) if r["hash"] is not None]
    H = np.array([rows[i]["hash"].hash.flatten() for i in ok], dtype=np.uint8)
    D = (H[:, None, :] != H[None, :, :]).sum(-1)

    # 1) 클래스 간 거의 동일 이미지 -> 라벨 충돌, 양쪽 모두 제외
    a, b = np.where(np.triu(D <= CONFLICT_THR, 1))
    conflicts = []
    for i, j in zip(a, b):
        ri, rj = rows[ok[i]], rows[ok[j]]
        if ri["label"] != rj["label"]:
            conflicts.append((ri["path"], rj["path"], int(D[i, j])))
            for r in (ri, rj):
                r["excluded"] = r["excluded"] or "클래스 간 라벨 충돌 (거의 동일 이미지가 다른 클래스에 존재)"

    # 2) 완전 중복 (같은 클래스, 거리 0) -> 1장만 남김
    a, b = np.where(np.triu(D == 0, 1))
    for i, j in zip(a, b):
        ri, rj = rows[ok[i]], rows[ok[j]]
        if ri["label"] == rj["label"] and not ri["excluded"] and not rj["excluded"]:
            rj["excluded"] = f"완전 중복 ({os.path.basename(ri['path'])})"

    # 3) 그룹: 파일명 원본 키 + phash 근접 중복 union-find
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    bykey = collections.defaultdict(list)
    for i, r in enumerate(rows):
        k = stem_key(os.path.basename(r["path"]))
        if k:
            bykey[k].append(i)
    for v in bykey.values():
        for j in v[1:]:
            union(v[0], j)
    a, b = np.where(np.triu(D <= GROUP_THR, 1))
    for i, j in zip(a, b):
        union(ok[i], ok[j])
    for i, r in enumerate(rows):
        r["group"] = find(i)

    keep = [r for r in rows if not r["excluded"]]
    gsize = collections.Counter(r["group"] for r in keep)
    for r in keep:
        r["split"] = "train" if gsize[r["group"]] >= BIG_GROUP else None
    rest = [r for r in keep if r["split"] is None]
    y = np.array([CLASSES.index(r["label"]) for r in rest])
    g = np.array([r["group"] for r in rest])
    # 7-fold -> fold0=test, fold1=val, 나머지 train (big group 포함 약 70/15/15)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(np.zeros(len(rest)), y, g))
    for k, (_, idx) in enumerate(folds):
        for i in idx:
            rest[i]["split"] = "test" if k == 0 else "val" if k == 1 else "train"

    # 그룹 누수 검증
    gs = collections.defaultdict(set)
    for r in keep:
        gs[r["group"]].add(r["split"])
    assert all(len(v) == 1 for v in gs.values()), "group leakage"

    out = os.path.join(ROOT, "sj-data", "splits.csv")
    with open(out, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["path", "label", "group", "split", "w", "h"])
        for r in keep:
            w.writerow([r["path"], r["label"], r["group"], r["split"], r["w"], r["h"]])

    tab = collections.defaultdict(collections.Counter)
    for r in keep:
        tab[r["label"]][r["split"]] += 1
    excl = collections.Counter((r["label"], r["excluded"].split(" (")[0]) for r in rows if r["excluded"])
    sizes = np.array([[r["w"], r["h"]] for r in keep])
    report = dict(
        total_files=len(rows), kept=len(keep),
        per_class_split={c: dict(tab[c]) for c in CLASSES},
        excluded={f"{k[0]} | {k[1]}": v for k, v in excl.items()},
        n_groups=len(gsize), largest_groups=sorted(gsize.values(), reverse=True)[:10],
        cross_class_conflict_pairs=len(conflicts),
        conflict_examples=conflicts[:40],
        size_median_wh=np.median(sizes, 0).tolist(), size_min_wh=sizes.min(0).tolist(),
        size_max_wh=sizes.max(0).tolist(),
        small_images_lt64=int(((sizes < 64).any(1)).sum()),
        excluded_files=[(r["path"], r["excluded"]) for r in rows if r["excluded"]],
    )
    with open(os.path.join(ROOT, "sj-data", "data_report.json"), "w") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("excluded_files", "conflict_examples")},
                     ensure_ascii=False, indent=1))


# 영상 활동 코드 (프레임 육안 확인 + README 순서): 각 영상은 2명이 나란히 촬영됨
VIDEO_ACT = {"c1": "phone_use", "c2": "passing", "c3": "looking_around", "c4": "note", "c5": "normal"}


def cmd_video(step=6):
    """영상 -> step 프레임 간격 -> 사람 검출 -> 앞줄 2명(가장 큰 박스) 좌/우 크롭 저장."""
    import cv2
    import torch
    import torchvision

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    det = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=w).eval().to(dev)
    out_dir = os.path.join(ROOT, "sj-data", "video_frames")
    os.makedirs(out_dir, exist_ok=True)
    man = []
    for vf in sorted(os.listdir(VIDEO_DIR)):
        if not vf.lower().endswith((".mov", ".avi", ".mp4")):
            continue
        name = os.path.splitext(vf)[0]
        act = VIDEO_ACT[name.split("_")[1]]
        cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, vf))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for fi in range(0, n, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            small = cv2.resize(rgb, (960, 540))
            x = torch.from_numpy(small).permute(2, 0, 1).float().div(255).to(dev)
            with torch.no_grad():
                o = det([x])[0]
            boxes = [(b * 2).cpu().numpy() for b, l, s in zip(o["boxes"], o["labels"], o["scores"])
                     if l.item() == 1 and s.item() > 0.6]
            boxes = sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:2]
            boxes = sorted(boxes, key=lambda b: b[0])
            if len(boxes) != 2:
                continue
            for side, b in zip(("L", "R"), boxes):
                x1, y1, x2, y2 = b
                pw, ph = (x2 - x1) * 0.08, (y2 - y1) * 0.05
                x1, y1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
                x2, y2 = min(1920, int(x2 + pw)), min(1080, int(y2 + ph))
                fn = f"{name}_{side}_{fi:05d}.jpg"
                Image.fromarray(rgb[y1:y2, x1:x2]).save(os.path.join(out_dir, fn), quality=92)
                man.append([rel(os.path.join(out_dir, fn)), name, act, side, fi])
        print(name, act, len(man))
    with open(os.path.join(ROOT, "sj-data", "video_manifest.csv"), "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["path", "video", "activity", "side", "frame"])
        w.writerows(man)


if __name__ == "__main__":
    {"split": cmd_split, "video": cmd_video}[sys.argv[1]]()

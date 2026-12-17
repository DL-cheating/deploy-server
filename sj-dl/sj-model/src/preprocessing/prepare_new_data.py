"""신규 이미지 데이터셋(sj-data/new_images) 분석 · 분할 · 인물 박스 생성.

기존 데이터(sj-data/images, splits.csv)와 기존 코드(prepare_data.py)는 수정하지 않는다.
원본 이미지는 읽기만 하며, 라벨 변경/삭제/이동을 하지 않는다.

사용법 (sj-model/ 에서 실행):
    python src/preprocessing/prepare_new_data.py analyze   # sj-data/new_data_report.json, sj-data/new_review/*.csv
    python src/preprocessing/prepare_new_data.py split     # sj-data/new_splits.csv (피험자 짝 단위 분할, seed 고정)
    python src/preprocessing/prepare_new_data.py boxes     # sj-data/person_boxes.csv (신규+기존 이미지 인물 박스, 크롭 실험용)

신규 이미지 파일명 형식:
    <label>__v_<clip>_<video subjects>__f<frame>_t<ms>ms__<L|R>_<subject>.png
    예) passing__v_c2_s1_s2__f00066_t002753ms__R_s2.png
원본 영상(sj-image/Dataset_cheating)은 한 화면에 짝(s1·s2, s3·s4, s5·s6, s7·s8)이 함께 찍혀 있으므로
같은 영상의 이미지가 서로 다른 분할에 들어가지 않도록 '짝' 단위로 분할한다.
"""
import collections
import csv
import json
import os
import random
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R, rlistdir  # noqa: E402
NEW_DIR = os.path.join(ROOT, "sj-data", "new_images")
REVIEW_DIR = os.path.join(ROOT, "sj-data", "new_review")
CLASSES = ["normal", "note", "passing", "looking_around", "phone_use"]
SEED = 42
PAIRS = {"s1": "P12", "s2": "P12", "s3": "P34", "s4": "P34", "s5": "P56", "s6": "P56", "s7": "P78", "s8": "P78"}
PAT = re.compile(r"^(?P<lab>[a-z_]+?)__(?P<video>v_(?P<clip>c\d)_[a-z0-9_]+?)__f(?P<frame>\d+)_t(?P<t>\d+)ms__"
                 r"(?P<side>[LR])_(?P<sub>s\d)\.png$")
CLIP_ACT = {"c1": "phone_use", "c2": "passing", "c3": "looking_around", "c4": "note", "c5": "normal"}


def rel(p):
    return os.path.relpath(p, ROOT)


def scan():
    rows, bad = [], []
    for c in CLASSES:
        d = os.path.join(NEW_DIR, c)
        for f in sorted(rlistdir(d)):
            if f.startswith("."):
                continue
            m = PAT.match(f)
            if not m:
                bad.append(os.path.join(c, f))
                continue
            r = m.groupdict()
            r.update(folder=c, file=f, path=rel(os.path.join(d, f)), pair=PAIRS[r["sub"]],
                     frame=int(r["frame"]), t=int(r["t"]))
            rows.append(r)
    return rows, bad


def cmd_analyze():
    import imagehash
    os.makedirs(R(REVIEW_DIR), exist_ok=True)
    rows, bad = scan()
    rep = dict(total_files=len(rows) + len(bad), unparsed=bad)
    # --- 손상 / 해상도 / 색상 모드
    corrupt = []
    for r in rows:
        try:
            im = Image.open(R(os.path.join(ROOT, r["path"])))
            im.load()
            r["w"], r["h"], r["mode"] = im.size[0], im.size[1], im.mode
            g = np.asarray(im.convert("RGB"), dtype=np.int16)
            r["gray"] = bool(np.abs(g[..., 0] - g[..., 1]).max() < 8 and np.abs(g[..., 1] - g[..., 2]).max() < 8)
            r["phash"] = imagehash.phash(im.convert("RGB"))
        except Exception as e:  # noqa: BLE001
            corrupt.append(dict(path=r["path"], error=str(e)))
            r["corrupt"] = True
    ok = [r for r in rows if not r.get("corrupt")]
    rep["corrupt"] = corrupt
    rep["label_folder_mismatch"] = [r["path"] for r in rows if r["lab"] != r["folder"]]
    C = collections.Counter
    rep["per_class"] = {c: sum(r["folder"] == c for r in ok) for c in CLASSES}
    rep["imbalance_max_over_min"] = max(rep["per_class"].values()) / max(1, min(rep["per_class"].values()))
    rep["per_class_by_subject"] = {c: dict(sorted(C(r["sub"] for r in ok if r["folder"] == c).items())) for c in CLASSES}
    rep["per_class_by_pair"] = {c: dict(sorted(C(r["pair"] for r in ok if r["folder"] == c).items())) for c in CLASSES}
    rep["per_class_by_clip"] = {c: dict(sorted(C(r["clip"] for r in ok if r["folder"] == c).items())) for c in CLASSES}
    rep["videos"] = len({r["video"] for r in ok})
    rep["subjects"] = sorted({r["sub"] for r in ok})
    ws, hs = np.array([r["w"] for r in ok]), np.array([r["h"] for r in ok])
    rep["size"] = dict(w_median=float(np.median(ws)), w_min=int(ws.min()), w_max=int(ws.max()),
                       h_median=float(np.median(hs)), h_min=int(hs.min()), h_max=int(hs.max()),
                       per_class={c: dict(w_median=float(np.median([r["w"] for r in ok if r["folder"] == c])),
                                          h_median=float(np.median([r["h"] for r in ok if r["folder"] == c])))
                                  for c in CLASSES})
    rep["modes"] = dict(C(r["mode"] for r in ok))
    rep["grayscale"] = sum(r["gray"] for r in ok)

    # --- 중복 / 유사 (신규 내부)
    H = np.array([np.array(r["phash"].hash, dtype=bool).ravel() for r in ok])
    D = (H[:, None, :] != H[None, :, :]).sum(-1)
    iu = np.triu_indices(len(ok), 1)
    dist = D[iu]
    rep["new_pairs_by_phash"] = {f"<={t}": int((dist <= t).sum()) for t in (0, 4, 8)}
    cross = []
    for i, j in zip(*iu):
        if D[i, j] <= 4 and ok[i]["folder"] != ok[j]["folder"]:
            cross.append(dict(a=ok[i]["path"], b=ok[j]["path"], dist=int(D[i, j]),
                              same_video_side=ok[i]["video"] == ok[j]["video"] and ok[i]["side"] == ok[j]["side"]))
    rep["new_cross_class_near_dup_le4"] = len(cross)
    same_pair_dup = sum(1 for i, j in zip(*iu) if D[i, j] <= 4 and ok[i]["pair"] != ok[j]["pair"])
    rep["new_near_dup_le4_across_pairs"] = int(same_pair_dup)
    # 같은 (영상, 프레임, 좌/우)가 두 클래스에 있는지
    key = C((r["video"], r["frame"], r["side"]) for r in ok)
    rep["same_frame_in_multiple_files"] = [list(k) for k, v in key.items() if v > 1]

    # --- 기존 데이터와의 중복 확인
    old = []
    with open(R(os.path.join(ROOT, "sj-data", "splits.csv"))) as fp:
        for r in csv.DictReader(fp):
            old.append(r)
    OH = []
    for r in old:
        try:
            OH.append(np.array(imagehash.phash(Image.open(R(os.path.join(ROOT, r["path"]))).convert("RGB")).hash, dtype=bool).ravel())
        except Exception:  # noqa: BLE001
            OH.append(np.zeros(64, dtype=bool))
    OH = np.array(OH)
    DO = (H[:, None, :] != OH[None, :, :]).sum(-1)
    near = [(ok[i]["path"], old[j]["path"], old[j]["split"], int(DO[i, j])) for i, j in zip(*np.where(DO <= 8))]
    rep["new_vs_old_phash_le8"] = len(near)
    rep["new_vs_old_examples"] = near[:20]
    rep["new_vs_old_min_dist"] = int(DO.min())
    # 기존 외부 진단셋(video_frames)은 같은 원본 영상에서 만든 크롭 -> 신규 데이터와 원본 영상 공유
    vm = os.path.join(ROOT, "sj-data", "video_manifest.csv")
    if os.path.exists(R(vm)):
        with open(R(vm)) as fp:
            vids = {r["video"] for r in csv.DictReader(fp)}
        rep["shares_source_videos_with_old_video_diag_set"] = sorted({r["video"] for r in ok} & vids)

    # --- 라벨 의심 (휴리스틱): 같은 영상·같은 사람의 시간순 프레임에서 앞뒤 프레임과 모두 라벨이 다른 '고립' 프레임,
    #     원본 클립 활동과 다른 경고 행동 라벨, 다른 클래스와 거의 동일한 이미지
    sus = []
    seq = collections.defaultdict(list)
    for r in ok:
        seq[(r["video"], r["side"])].append(r)
    for k, lst in seq.items():
        lst.sort(key=lambda r: r["frame"])
        for i, r in enumerate(lst):
            prev = lst[i - 1] if i > 0 else None
            nxt = lst[i + 1] if i + 1 < len(lst) else None
            if prev and nxt and prev["folder"] == nxt["folder"] != r["folder"] \
                    and nxt["frame"] - prev["frame"] <= 48:
                sus.append(dict(path=r["path"], label=r["folder"], reason=f"isolated_label(neighbors={prev['folder']})"))
    for r in ok:
        if r["folder"] != "normal" and CLIP_ACT[r["clip"]] != r["folder"]:
            sus.append(dict(path=r["path"], label=r["folder"], reason=f"label_differs_from_clip_activity({CLIP_ACT[r['clip']]})"))
    # 전체 이미지 phash 는 같은 교실 배경이 대부분이라 클래스 간 유사 쌍이 과다 검출됨(정보용으로만 기록).
    # 라벨 충돌은 픽셀 단위 완전 중복(md5)으로만 판단한다.
    import hashlib
    md5 = collections.defaultdict(list)
    for r in ok:
        md5[hashlib.md5(open(R(os.path.join(ROOT, r["path"])), "rb").read()).hexdigest()].append(r)
    dups = [v for v in md5.values() if len(v) > 1]
    rep["exact_duplicate_groups_md5"] = [[r["path"] for r in v] for v in dups]
    for v in dups:
        if len({r["folder"] for r in v}) > 1:
            for r in v:
                sus.append(dict(path=r["path"], label=r["folder"], reason="exact_duplicate_in_other_class"))
    with open(R(os.path.join(REVIEW_DIR, "label_suspects_heuristic.csv")), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["path", "label", "reason"])
        w.writeheader()
        w.writerows(sus)
    rep["label_suspects_heuristic"] = len(sus)
    with open(R(os.path.join(REVIEW_DIR, "cross_class_near_dups.csv")), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["a", "b", "dist", "same_video_side"])
        w.writeheader()
        w.writerows(cross)
    with open(R(os.path.join(ROOT, "sj-data", "new_data_report.json")), "w") as fp:
        json.dump(rep, fp, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("new_vs_old_examples",)}, ensure_ascii=False, indent=1, default=str))


def cmd_split():
    """짝(pair) 단위 분할: seed 42 로 4개 짝을 섞어 [test, val, train, train] 배정."""
    rows, bad = scan()
    pairs = sorted({r["pair"] for r in rows})
    rng = random.Random(SEED)
    order = pairs[:]
    rng.shuffle(order)
    assign = {order[0]: "test", order[1]: "val", order[2]: "train", order[3]: "train"}
    out = os.path.join(ROOT, "sj-data", "new_splits.csv")
    fields = ["path", "label", "video", "clip", "subject", "pair", "side", "frame", "t_ms", "split"]
    with open(R(out), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(dict(path=r["path"], label=r["folder"], video=r["video"], clip=r["clip"], subject=r["sub"],
                            pair=r["pair"], side=r["side"], frame=r["frame"], t_ms=r["t"], split=assign[r["pair"]]))
    # 누수 검증: 영상/피험자가 두 분할에 걸치지 않음
    by_video = collections.defaultdict(set)
    by_sub = collections.defaultdict(set)
    for r in rows:
        by_video[r["video"]].add(assign[r["pair"]])
        by_sub[r["sub"]].add(assign[r["pair"]])
    assert all(len(v) == 1 for v in by_video.values()), "video leak"
    assert all(len(v) == 1 for v in by_sub.values()), "subject leak"
    tab = {s: {c: sum(1 for r in rows if assign[r["pair"]] == s and r["folder"] == c) for c in CLASSES}
           for s in ("train", "val", "test")}
    info = dict(seed=SEED, shuffled_pairs=order, assignment=assign, counts=tab)
    rp = os.path.join(ROOT, "sj-data", "new_data_report.json")
    rep = json.load(open(R(rp))) if os.path.exists(R(rp)) else {}
    rep["split"] = info
    with open(R(rp), "w") as fp:
        json.dump(rep, fp, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(info, indent=1))


def choose_person(boxes, scores, W, H, prefer_center):
    """사람 박스 중 1명 선택. 신규(반쪽 프레임 크롭)는 화면 중앙에 가까운 큰 사람, 기존은 가장 큰 사람."""
    best, bs = None, -1e9
    for b, s in zip(boxes, scores):
        area = (b[2] - b[0]) * (b[3] - b[1]) / (W * H)
        if prefer_center:
            cx = (b[0] + b[2]) / 2 / W
            sc = area - 1.5 * abs(cx - 0.5) * area + 0.05 * s
        else:
            sc = area + 0.05 * s
        if sc > bs:
            best, bs = b, sc
    return best


def cmd_boxes():
    """Faster R-CNN R50-FPN v2 (COCO) 로 사람 박스 검출 -> sj-data/person_boxes.csv.
    크롭 자체는 학습 시 박스 + 여백 규칙으로 즉석 생성 (원본 보존, 여백 실험 가능)."""
    import torch
    import torchvision
    from torchvision.transforms.functional import to_tensor
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    wts = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    det = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=wts, box_score_thresh=0.5).eval().to(dev)
    items = []
    with open(R(os.path.join(ROOT, "sj-data", "new_splits.csv"))) as fp:
        items += [(r["path"], True) for r in csv.DictReader(fp)]
    with open(R(os.path.join(ROOT, "sj-data", "splits.csv"))) as fp:
        items += [(r["path"], False) for r in csv.DictReader(fp)]
    out = os.path.join(ROOT, "sj-data", "person_boxes.csv")
    done = set()
    if os.path.exists(R(out)):
        with open(R(out)) as fp:
            done = {r["path"] for r in csv.DictReader(fp)}
    new_file = not os.path.exists(R(out))
    fp = open(R(out), "a", newline="")
    w = csv.DictWriter(fp, fieldnames=["path", "W", "H", "x0", "y0", "x1", "y1", "score", "n_person", "found"])
    if new_file:
        w.writeheader()
    n = 0
    with torch.no_grad():
        for p, is_new in items:
            if p in done:
                continue
            im = Image.open(R(os.path.join(ROOT, p))).convert("RGB")
            W, H = im.size
            s = min(1.0, 800 / max(W, H))
            ims = im.resize((round(W * s), round(H * s))) if s < 1 else im
            o = det([to_tensor(ims).to(dev)])[0]
            keep = (o["labels"] == 1) & (o["scores"] >= 0.5)
            bx = (o["boxes"][keep].cpu().numpy() / s).tolist()
            sc = o["scores"][keep].cpu().numpy().tolist()
            if bx:
                b = choose_person(bx, sc, W, H, is_new)
                k = bx.index(b)
                w.writerow(dict(path=p, W=W, H=H, x0=round(b[0]), y0=round(b[1]), x1=round(b[2]), y1=round(b[3]),
                                score=round(sc[k], 3), n_person=len(bx), found=1))
            else:
                w.writerow(dict(path=p, W=W, H=H, x0=0, y0=0, x1=W, y1=H, score=0, n_person=0, found=0))
            n += 1
            if n % 200 == 0:
                fp.flush()
                print(n, flush=True)
    fp.close()
    print("done", n)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"analyze": cmd_analyze, "split": cmd_split, "boxes": cmd_boxes}[cmd]()

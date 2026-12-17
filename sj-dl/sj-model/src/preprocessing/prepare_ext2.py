"""외부 데이터셋 2종 (Roboflow, 2026-12-14 사용자 다운로드) → 사람 크롭 + 5개 클래스 라벨. 원본은 읽기만 한다.

    ../.venv/bin/python src/preprocessing/prepare_ext2.py build     # 중복 제거 → 사람 검출 → 라벨 대응 → sj-data/v3_cache/ext2_raw/, ext2_raw_index.csv, sj-data/ext2/report.json
    ../.venv/bin/python src/preprocessing/prepare_ext2.py sheets    # 검수용 시트 sj-data/ext2/review/<label>_<n>.jpg (크롭마다 번호)
    ../.venv/bin/python src/preprocessing/prepare_ext2.py final     # sj-data/ext2/review_drop.csv(검수에서 뺀 번호 · 고친 라벨) 적용 → ext2_index.csv

- SC = 'student cheating.v2i.yolov8'  (970장 = 원본 328장 x 증강 3종: 좌우반전 · 회전. 640 stretch · adaptive equalization)
- CD = 'CheatingDetection.v1i.yolov8' (582장 = 원본 사진 53장의 확대 · 회전 · 색 변형본)
중복 제거: 같은 원본에서 나온 변형본은 1장만 남긴다(주석 박스가 가장 많은 것, 같으면 파일명 순). 그 뒤 dHash 로 원본 사이 · 기존 학습 이미지와의 근접 중복 확인.
라벨 대응: 주석 박스(머리 · 상체 · 물건)를 검출한 사람 박스에 붙인다. 5개 클래스에 없는 라벨(talking · cheating(종류 불명) · gadgets)이 붙은 사람은 제외.
"""
import collections
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R, rglob, rlistdir  # noqa: E402
os.chdir(ROOT)
OUT = "sj-data/ext2"
CACHE = "sj-data/v3_cache"
X, IGN = "exclude", "ignore"
DS = dict(
    SC=dict(dir="sj-data/student cheating.v2i.yolov8",
            names=['analog watch', 'cheating', 'looking around', 'looking into neighbors paper', 'no cheating', 'passing notes', 'smartwatch', 'talking',
                   'thinking', 'using chits', 'using_gadgets', 'using_mobile'],
            map={'analog watch': IGN, 'cheating': X, 'looking around': 'looking_around', 'looking into neighbors paper': 'looking_around',
                 'no cheating': 'normal', 'passing notes': 'passing', 'smartwatch': IGN, 'talking': X, 'thinking': 'normal', 'using chits': 'note',
                 'using_gadgets': X, 'using_mobile': 'phone_use'},
            key=lambda f: os.path.basename(f).split(".rf.")[0]),
    CD=dict(dir="sj-data/CheatingDetection.v1i.yolov8",
            names=['cheat_sheet', 'looking_at_neighbor', 'passing_note', 'suspicious_looking', 'talking_to_neighbor', 'thinking_before_writing',
                   'unauthorized_items', 'using_phone', 'writing_on_paper'],
            map={'cheat_sheet': 'note', 'looking_at_neighbor': 'looking_around', 'passing_note': 'passing', 'suspicious_looking': 'looking_around',
                 'talking_to_neighbor': X, 'thinking_before_writing': 'normal', 'unauthorized_items': IGN, 'using_phone': 'phone_use',
                 'writing_on_paper': 'normal'},
            key=lambda f: re.sub(r"_jpg_.*", "", os.path.basename(f)).replace("original_", "")),
)
PRIO = ["phone_use", "note", "passing", "looking_around", "normal"]
MIN_H = 80


def read_labels(f, names):
    out = []
    p = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    for l in open(R(p)):
        q = l.split()
        if not q:
            continue
        xs = list(map(float, q[1:]))
        if len(xs) == 4:
            b = (xs[0] - xs[2] / 2, xs[1] - xs[3] / 2, xs[0] + xs[2] / 2, xs[1] + xs[3] / 2)
        else:
            b = (min(xs[0::2]), min(xs[1::2]), max(xs[0::2]), max(xs[1::2]))
        out.append((names[int(q[0])], b))
    return out


def dhash(im, n=8):
    g = np.asarray(im.convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def pick_unique():
    """→ [(ds, group, file, labels)], report"""
    items, rep = [], {}
    for ds, c in DS.items():
        g = collections.defaultdict(list)
        for f in sorted(rglob(c["dir"] + "/*/images/*.jpg")):
            g[c["key"](f)].append(f)
        for k, fs in sorted(g.items()):
            best = max(fs, key=lambda f: (len(read_labels(f, c["names"])), -fs.index(f)))
            items.append((ds, k, best, read_labels(best, c["names"])))
        rep[ds] = dict(files=sum(len(v) for v in g.values()), source_groups=len(g), removed_as_variants=sum(len(v) - 1 for v in g.values()))
    # 원본 사이 근접 중복 (dHash 해밍 거리 ≤ 4)
    hs = [dhash(Image.open(R(it[2]))) for it in items]
    drop = set()
    for i in range(len(items)):
        if i in drop:
            continue
        for j in range(i + 1, len(items)):
            if j not in drop and int((hs[i] != hs[j]).sum()) <= 4:
                drop.add(j)
    rep["near_dup_between_sources_removed"] = len(drop)
    rep["near_dup_pairs"] = [(items[j][0], items[j][1]) for j in sorted(drop)][:50]
    keep = [it for k, it in enumerate(items) if k not in drop]
    # 기존 학습 · 평가 이미지와 근접 중복
    old = []
    for pat in ("sj-data/images/*/*", "sj-data/new_images/*/*", "sj-data/v3_cache/ext/*.jpg", "sj-data/Exam Normal Behavior.v1i.yolov8 (1)/*/images/*"):
        old += [f for f in rglob(pat) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    oh = np.array([dhash(Image.open(R(f))) for f in old])
    hit = []
    for it, h in zip(keep, [hs[k] for k in range(len(items)) if k not in drop]):
        d = (oh != h).sum(1)
        if d.min() <= 4:
            hit.append((it[2], old[int(d.argmin())], int(d.min())))
    rep["old_images_compared"] = len(old)
    rep["near_dup_with_existing"] = hit
    hitf = {h[0] for h in hit}
    keep = [it for it in keep if it[2] not in hitf]
    rep["images_after_dedup"] = dict(collections.Counter(it[0] for it in keep))
    return keep, rep


def assign(pboxes, anns, W, H, mp):
    """주석 → 사람 박스. → {person_idx: [(mapped, orig)]}, 붙이지 못한 주석 수"""
    got, miss = collections.defaultdict(list), 0
    for name, (x0, y0, x1, y1) in anns:
        m = mp[name]
        if m == IGN:
            continue
        a = (x0 * W, y0 * H, x1 * W, y1 * H)
        aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        cand = []
        for k, p in enumerate(pboxes):
            pw, ph = p[2] - p[0], p[3] - p[1]
            e = (p[0] - 0.15 * pw, p[1] - 0.1 * ph, p[2] + 0.15 * pw, p[3] + 0.15 * ph)   # 손에 든 물건이 박스 밖으로 조금 나가는 경우
            iw, ih = min(a[2], e[2]) - max(a[0], e[0]), min(a[3], e[3]) - max(a[1], e[1])
            cont = max(0, iw) * max(0, ih) / aa
            pa = pw * ph
            iw2, ih2 = min(a[2], p[2]) - max(a[0], p[0]), min(a[3], p[3]) - max(a[1], p[1])
            iou = max(0, iw2) * max(0, ih2) / (aa + pa - max(0, iw2) * max(0, ih2))
            if cont >= 0.6:
                cand.append((iou, -pa, k))
        if not cand:
            miss += 1
            continue
        got[max(cand)[2]].append((m, name))   # 주석과 가장 잘 겹치는(IoU) 사람, 같으면 작은 박스
    return got, miss


def build():
    from common_v3 import PersonDetector
    from prepare_v3 import save_crop
    assert not os.path.exists(R(f"{CACHE}/ext2_raw_index.csv")), "이미 있음 (덮어쓰지 않음)"
    os.makedirs(R(OUT), exist_ok=True)
    os.makedirs(R(f"{CACHE}/ext2_raw"), exist_ok=True)
    items, rep = pick_unique()
    print(json.dumps({k: v for k, v in rep.items() if k not in ("near_dup_pairs",)}, ensure_ascii=False)[:1500], flush=True)
    det = PersonDetector()
    rows, st = [], collections.Counter()
    for n, (ds, grp, f, anns) in enumerate(items):
        im = Image.open(R(f)).convert("RGB")
        W, H = im.size
        pb = [b for b in det.boxes(im)]
        got, miss = assign(pb, anns, W, H, DS[ds]["map"])
        st[f"{ds}_ann_unmatched"] += miss
        st[f"{ds}_ann"] += sum(1 for a in anns if DS[ds]["map"][a[0]] != IGN)
        for k, labs in got.items():
            b = pb[k]
            ms = {m for m, _ in labs}
            spec = [c for c in PRIO[:-1] if c in ms]
            if spec:
                lab = spec[0]
            elif X in ms:
                st[f"{ds}_person_excluded_label"] += 1
                continue
            else:
                lab = "normal"
            if b[3] - b[1] < MIN_H:
                st[f"{ds}_person_too_small"] += 1
                continue
            p = f"{CACHE}/ext2_raw/{len(rows):05d}.jpg"
            rb = save_crop(im, b[:4], p)
            rows.append(dict(path=p, label=lab, student_id=f"{ds}:{grp}", confidence="medium", source=ds, orig="|".join(sorted({o for _, o in labs})),
                             x0=rb[0], y0=rb[1], x1=rb[2], y1=rb[3], box_h=b[3] - b[1], file=f, n_labels=len(labs)))
        if n % 50 == 0:
            print(n, len(rows), flush=True)
    with open(R(f"{CACHE}/ext2_raw_index.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rep["assign"] = dict(st)
    rep["crops_raw"] = {ds: dict(collections.Counter(r["label"] for r in rows if r["source"] == ds)) for ds in DS}
    json.dump(rep, open(R(f"{OUT}/report.json"), "w"), ensure_ascii=False, indent=1)
    print(rep["assign"], rep["crops_raw"])


def read_raw():
    with open(R(f"{CACHE}/ext2_raw_index.csv"), encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def sheets():
    import cv2
    rows = read_raw()
    os.makedirs(R(f"{OUT}/review"), exist_ok=True)
    for ds in DS:
        for lab in PRIO:
            idx = [i for i, r in enumerate(rows) if r["source"] == ds and r["label"] == lab]
            for s in range(0, len(idx), 40):
                t = []
                for i in idx[s:s + 40]:
                    r = rows[i]
                    im = cv2.imread(R(r["path"]))
                    cv2.rectangle(im, (int(r["x0"]), int(r["y0"])), (int(r["x1"]), int(r["y1"])), (0, 255, 0), 1)
                    im = cv2.resize(im, (230, 230))
                    for col, th in (((0, 0, 0), 4), ((0, 255, 255), 2)):
                        cv2.putText(im, f"{i} {r['orig'][:18]}", (3, 16), 0, 0.45, col, th if th == 4 else 1)
                    t.append(im)
                while len(t) % 8:
                    t.append(np.zeros_like(t[0]))
                cv2.imwrite(R(f"{OUT}/review/{ds}_{lab}_{s // 40}.jpg"), np.vstack([np.hstack(t[k:k + 8]) for k in range(0, len(t), 8)]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    print(sorted(rlistdir(f"{OUT}/review")))


def final():
    assert not os.path.exists(R(f"{CACHE}/ext2_index.csv")), "이미 있음 (덮어쓰지 않음)"
    rows = read_raw()
    fix = {}
    with open(R(f"{OUT}/review_drop.csv"), encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            fix[int(r["idx"])] = r["action"]      # drop 또는 고친 라벨
    out = []
    for i, r in enumerate(rows):
        a = fix.get(i)
        if a == "drop":
            continue
        if a:
            r = dict(r, label=a, confidence="medium")
        out.append(r)
    with open(R(f"{CACHE}/ext2_index.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    c = collections.Counter((r["source"], r["label"]) for r in out)
    print(len(rows), "→", len(out), dict(c))
    rep = json.load(open(R(f"{OUT}/report.json")))
    rep["review"] = dict(dropped=sum(v == "drop" for v in fix.values()), relabeled=sum(v != "drop" for v in fix.values()))
    rep["crops_final"] = {ds: {l: c[(ds, l)] for l in PRIO} for ds in DS}
    json.dump(rep, open(R(f"{OUT}/report.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"build": build, "sheets": sheets, "final": final}[sys.argv[1]]()

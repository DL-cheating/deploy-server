#!/usr/bin/env python3
"""Quality check of the extracted crops (pipeline step 2).

Per crop it measures
  * sharpness      variance of the Laplacian (image resized to 512 px width) and its
                   ratio to the median of the same video/side sequence -> blur flags
  * exposure       mean brightness / contrast -> too dark / bright / flat flags
  * near-duplicate shift-aligned changed-area fraction against the last *kept* crop of
                   the same video/side sequence (pHash alone is useless here: the static
                   classroom dominates the hash, median Hamming distance between
                   consecutive crops is 0)
  * exact duplicate identical decoded pixels (md5)
  * border activity foreground (difference to the sequence median) touching the top /
                   outer border -> body part possibly cut
  * inner intrusion foreground in the inner (aisle-side) strip -> neighbour may be in view
  * existing data  optional: --existing-dir compares pHash against an existing dataset and
                   checks whether existing file names reference the same source videos

Nothing is deleted. Results go to <output>/qc/qc.csv and qc/summary.json; the removal
decision is taken in build_dataset.py together with the labels.

Example
  python quality_check.py --output output
  python quality_check.py --output output --existing-dir /path/to/old_train_data
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from dataset_common import hamming_hex, imread_unicode, phash_hex, read_csv, to_gray, write_csv

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def args_():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True, help="output root used by extract_person_frames.py")
    ap.add_argument("--blur-rel", type=float, default=0.45,
                    help="flag 'blur' if sharpness < this x sequence median (default 0.45)")
    ap.add_argument("--blur-abs", type=float, default=15.0,
                    help="flag 'blur_severe' if Laplacian variance < this (default 15)")
    ap.add_argument("--dup-changed", type=float, default=0.006,
                    help="near-duplicate if aligned changed-area fraction < this (default 0.006)")
    ap.add_argument("--dup-pixel-thr", type=float, default=20.0, help="pixel difference counted as change")
    ap.add_argument("--edge-thr", type=float, default=0.25, help="border foreground fraction to flag a cut")
    ap.add_argument("--inner-thr", type=float, default=0.20, help="inner-strip foreground fraction to flag intrusion")
    ap.add_argument("--existing-dir", help="existing training-data folder to compare against")
    ap.add_argument("--existing-hamming", type=int, default=6, help="pHash distance treated as a match")
    return ap.parse_args()


def sharpness(img):
    g = to_gray(img)
    w = 512
    g = cv2.resize(g, (w, int(g.shape[0] * w / g.shape[1])), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def small(img, size=(160, 140)):
    g = cv2.resize(to_gray(img), size, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)


def aligned_changed(a, b, thr):
    """changed-area fraction after removing a global translation between a and b."""
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    if abs(dx) > 6 or abs(dy) > 6:
        dx, dy = 0.0, 0.0
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    b2 = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    m = 3  # ignore the border band affected by the warp
    d = np.abs(a - b2)[m:-m, m:-m]
    return float((d > thr).mean())


def main():
    a = args_()
    out = Path(a.output)
    crops = read_csv(out / "metadata" / "crops.csv")
    seq = defaultdict(list)
    for r in crops:
        seq[(r["video_stem"], r["side"])].append(r)

    qc_rows = []
    md5_seen = {}
    for (stem, side), rs in sorted(seq.items()):
        rs.sort(key=lambda r: int(r["frame_idx"]))
        imgs = [imread_unicode(out / r["crop_path"]) for r in rs]
        sm = [small(im) for im in imgs]
        med_bg = np.median(np.stack(sm), axis=0)
        sharp = [sharpness(im) for im in imgs]
        sharp_med = float(np.median(sharp)) or 1.0
        ref_i = None
        for i, (r, im) in enumerate(zip(rs, imgs)):
            g = to_gray(im)
            row = {
                "crop_id": r["crop_id"],
                "sharpness": round(sharp[i], 2),
                "sharpness_rel": round(sharp[i] / sharp_med, 3),
                "brightness": round(float(g.mean()), 1),
                "contrast": round(float(g.std()), 1),
                "phash": phash_hex(im),
            }
            # exact duplicates (identical pixels)
            h = hashlib.md5(im.tobytes()).hexdigest()
            row["exact_dup_of"] = md5_seen.get(h, "")
            md5_seen.setdefault(h, r["crop_id"])
            # near duplicates vs last kept reference in this sequence
            if ref_i is None:
                row["changed_vs_ref"] = ""
                row["near_dup_of"] = ""
                ref_i = i
            else:
                ch = aligned_changed(sm[ref_i], sm[i], a.dup_pixel_thr)
                row["changed_vs_ref"] = round(ch, 5)
                if ch < a.dup_changed:
                    row["near_dup_of"] = rs[ref_i]["crop_id"]
                else:
                    row["near_dup_of"] = ""
                    ref_i = i
            # border activity / intrusion (foreground = difference to sequence median)
            fg = np.abs(sm[i] - med_bg) > 25
            H, W = fg.shape
            bt = max(2, int(0.05 * H))
            bw = max(2, int(0.05 * W))
            iw = max(2, int(0.12 * W))
            top = fg[:bt, :].mean()
            if side == "L":
                outer, inner = fg[:, :bw].mean(), fg[:, W - iw:].mean()
            else:
                outer, inner = fg[:, W - bw:].mean(), fg[:, :iw].mean()
            row["edge_fg_top"] = round(float(top), 4)
            row["edge_fg_outer"] = round(float(outer), 4)
            row["inner_fg"] = round(float(inner), 4)
            flags = []
            if row["sharpness"] < a.blur_abs:
                flags.append("blur_severe")
            elif row["sharpness_rel"] < a.blur_rel:
                flags.append("blur")
            if row["brightness"] < 35:
                flags.append("too_dark")
            if row["brightness"] > 225:
                flags.append("too_bright")
            if row["contrast"] < 12:
                flags.append("low_contrast")
            if top > a.edge_thr or outer > a.edge_thr:
                flags.append("possible_cut")
            if inner > a.inner_thr:
                flags.append("inner_intrusion")
            if row["exact_dup_of"]:
                flags.append("exact_dup")
            if row["near_dup_of"]:
                flags.append("near_dup")
            row["qc_flags"] = "|".join(flags)
            qc_rows.append(row)
        print(f"{stem} {side}: {len(rs)} crops, near-dup {sum(1 for q in qc_rows[-len(rs):] if q['near_dup_of'])}")

    # ---- optional comparison with an existing dataset ------------------------
    existing_summary = {"checked": False}
    if a.existing_dir:
        ex_dir = Path(a.existing_dir)
        ex_files = [p for p in ex_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
        stems = {r["video_stem"].lower() for r in crops}
        name_hits = [str(p) for p in ex_files if any(s in p.name.lower() for s in stems)]
        ex_hashes = []
        for p in ex_files:
            im = imread_unicode(p)
            if im is not None:
                ex_hashes.append((phash_hex(im), str(p)))
        for row in qc_rows:
            best = (65, "")
            for hx, p in ex_hashes:
                d = hamming_hex(row["phash"], hx)
                if d < best[0]:
                    best = (d, p)
            row["existing_min_hamming"] = best[0] if ex_hashes else ""
            row["existing_match"] = best[1] if ex_hashes and best[0] <= a.existing_hamming else ""
            if row["existing_match"]:
                row["qc_flags"] = "|".join(filter(None, [row["qc_flags"], "existing_match"]))
        existing_summary = {
            "checked": True, "dir": str(ex_dir), "n_existing_images": len(ex_files),
            "n_existing_names_referencing_source_videos": len(name_hits),
            "examples_name_hits": name_hits[:20],
            "n_crops_with_phash_match": sum(1 for r in qc_rows if r.get("existing_match")),
            "hamming_threshold": a.existing_hamming,
        }

    write_csv(out / "qc" / "qc.csv", qc_rows)
    counts = defaultdict(int)
    for r in qc_rows:
        for f in filter(None, r["qc_flags"].split("|")):
            counts[f] += 1
    summary = {
        "n_crops": len(qc_rows),
        "flag_counts": dict(counts),
        "thresholds": {k: getattr(a, k) for k in ["blur_rel", "blur_abs", "dup_changed", "dup_pixel_thr", "edge_thr", "inner_thr"]},
        "sharpness_percentiles": dict(zip(["p5", "p25", "p50", "p75", "p95"],
                                          np.round(np.percentile([r["sharpness"] for r in qc_rows], [5, 25, 50, 75, 95]), 1).tolist())),
        "existing_data": existing_summary,
    }
    (out / "qc" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

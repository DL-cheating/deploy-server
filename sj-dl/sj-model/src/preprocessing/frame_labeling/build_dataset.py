"""Assemble the final per-examinee image dataset from crops + QC + labels.

Inputs (all produced by the earlier steps, paths configurable):
  <output>/metadata/crops.csv   extract_person_frames.py
  <output>/qc/qc.csv            quality_check.py
  <output>/labels/labels.csv    labeling.py apply   (or --labels labels_reviewed.csv from review.html)

What it does
  1. keeps only confirmed images (status == labeled; 'multi' only with --include-multi)
  2. drops images whose QC flags are in --drop-flags (default: blur_severe, exact_dup, existing_match)
  3. removes near-duplicates label-aware: a frame that is a near-duplicate of an already kept
     frame of the same video/side *with the same label* is dropped (diversity > count)
  4. assigns splits by subject-pair group, so that no video AND no person is in two splits
  5. copies (or links) images to <dataset>/<split>/<label>/<label>__<original crop file name>
  6. writes manifest.csv, excluded.csv, folds.csv (leave-one-pair-out) and split_report.json
     with leakage checks and the video-vs-person split conflict analysis

Nothing outside --dataset-dir is written; source crops and videos are only read.

Examples
  python build_dataset.py --output output
  python build_dataset.py --output output --split "train=s1s2,s3s4;val=s5s6;test=s7s8" --link hardlink
  python build_dataset.py --output output --labels ~/Downloads/labels_reviewed.csv --dataset-dir output/dataset_v2
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from dataset_common import class_names, load_config, read_csv, write_csv

MARKER = ".built_by_build_dataset"
DEFAULT_SPLIT = "train=s1s2,s3s4;val=s5s6;test=s7s8"


def parse_split(spec: str, known_groups: list[str]) -> dict[str, str]:
    """'train=s1s2,s3s4;val=s5s6;test=s7s8' -> {s1s2: train, ...}; 'none' -> every group in 'all'."""
    if spec.strip().lower() in ("none", "all", ""):
        return {g: "all" for g in known_groups}
    out: dict[str, str] = {}
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        name, _, groups = part.partition("=")
        for g in filter(None, (x.strip() for x in groups.split(","))):
            if g in out:
                raise SystemExit(f"group {g} assigned to two splits ({out[g]}, {name})")
            out[g] = name.strip()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="output", help="pipeline output folder (default: output)")
    ap.add_argument("--config", default="crop_config.json")
    ap.add_argument("--labels", help="label CSV (default: <output>/labels/labels.csv); a review.html export works too")
    ap.add_argument("--dataset-dir", help="destination (default: <output>/dataset)")
    ap.add_argument("--split", default=DEFAULT_SPLIT,
                    help=f"split by subject-pair group, or 'none' (default: {DEFAULT_SPLIT})")
    ap.add_argument("--link", choices=["copy", "hardlink", "symlink", "none"], default="copy",
                    help="how images are placed in the dataset folder (none = manifest only)")
    ap.add_argument("--drop-flags", default="blur_severe,exact_dup,existing_match",
                    help="QC flags that exclude an image (comma separated)")
    ap.add_argument("--include-multi", action="store_true",
                    help="also include status=multi images under their primary label")
    ap.add_argument("--keep-near-dups", action="store_true", help="do not remove near-duplicates")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace a dataset folder previously created by this script")
    a = ap.parse_args()

    out = Path(a.output)
    cfg = load_config(a.config) if a.config and Path(a.config).exists() else {}
    classes = class_names(cfg)
    ds_dir = Path(a.dataset_dir) if a.dataset_dir else out / "dataset"
    labels_path = Path(a.labels) if a.labels else out / "labels" / "labels.csv"

    crops = read_csv(out / "metadata" / "crops.csv")
    qc = {r["crop_id"]: r for r in read_csv(out / "qc" / "qc.csv")}
    labels = {r["crop_id"]: r for r in read_csv(labels_path)}
    drop_flags = {f.strip() for f in a.drop_flags.split(",") if f.strip()}

    # subject -> pair group (config first, crops.csv as fallback)
    groups_cfg = {k: v for k, v in cfg.get("split_groups", {}).items() if not k.startswith("_")}
    subj2group = {s: g for g, ss in groups_cfg.items() for s in ss}
    for c in crops:
        subj2group.setdefault(c["subject_id"], c["pair_group"])
    known_groups = sorted(set(subj2group.values()) - {""})
    group2split = parse_split(a.split, known_groups)

    # groups present in each video (both seats)
    video_groups: dict[str, set] = defaultdict(set)
    video_subjects: dict[str, set] = defaultdict(set)
    for c in crops:
        video_groups[c["video_stem"]].add(subj2group.get(c["subject_id"], ""))
        video_subjects[c["video_stem"]].add(c["subject_id"])
    multi_group_videos = {v: sorted(g) for v, g in video_groups.items() if len(g) > 1}

    # ---- selection ----------------------------------------------------------
    crops_sorted = sorted(crops, key=lambda c: (c["video_stem"], c["side"], int(c["frame_idx"])))
    selected: dict[str, dict] = {}
    excluded: list[dict] = []

    def exclude(c, reason, lab=None):
        excluded.append({
            "crop_id": c["crop_id"], "crop_path": c["crop_path"], "video_stem": c["video_stem"],
            "side": c["side"], "subject_id": c["subject_id"], "time_sec": c["time_sec"],
            "label": (lab or {}).get("label", ""), "status": (lab or {}).get("status", ""),
            "reason": reason, "note": (lab or {}).get("note", ""),
        })

    for c in crops_sorted:
        cid = c["crop_id"]
        lab = labels.get(cid)
        q = qc.get(cid, {})
        flags = set(filter(None, q.get("qc_flags", "").split("|")))
        if lab is None or not lab.get("label"):
            exclude(c, "unlabeled", lab); continue
        status = lab.get("status", "")
        if status == "multi" and not a.include_multi:
            exclude(c, "multi_label", lab); continue
        if status not in ("labeled", "multi"):
            exclude(c, f"status_{status or 'empty'}", lab); continue
        if lab["label"] not in classes:
            exclude(c, f"unknown_label_{lab['label']}", lab); continue
        bad = sorted(flags & drop_flags)
        if bad:
            exclude(c, "qc_" + "+".join(bad), lab); continue
        ref = q.get("near_dup_of", "")
        if not a.keep_near_dups and ref and ref in selected and selected[ref]["label"] == lab["label"]:
            exclude(c, "near_duplicate_same_label", lab); continue
        if c["video_stem"] in multi_group_videos:
            exclude(c, "video_spans_several_groups", lab); continue
        g = subj2group.get(c["subject_id"], "")
        split = group2split.get(g)
        if not split:
            exclude(c, f"group_{g or 'unknown'}_not_in_split", lab); continue
        selected[cid] = {**c, "label": lab["label"], "status": status,
                         "extra_labels": lab.get("extra_labels", ""), "note": lab.get("note", ""),
                         "label_source": lab.get("label_source", ""), "split": split, "group": g,
                         "sharpness": q.get("sharpness", ""), "qc_flags": q.get("qc_flags", "")}

    # ---- write images -------------------------------------------------------
    if ds_dir.exists() and any(ds_dir.iterdir()):
        if not a.overwrite:
            raise SystemExit(f"{ds_dir} is not empty; use --overwrite (only folders created by this script) "
                             f"or --dataset-dir")
        if not (ds_dir / MARKER).exists():
            raise SystemExit(f"{ds_dir} was not created by build_dataset.py; refusing to overwrite")
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / MARKER).write_text("created by build_dataset.py\n")

    manifest = []
    for cid, r in selected.items():
        src = Path(r["crop_path"])
        if not src.is_absolute():
            src = (out / src) if (out / src).exists() else Path(r["crop_path"])
        rel = Path(r["split"]) / r["label"] / f"{r['label']}__{src.name}"
        dst = ds_dir / rel
        if a.link != "none":
            dst.parent.mkdir(parents=True, exist_ok=True)
            if a.link == "copy":
                shutil.copy2(src, dst)
            elif a.link == "hardlink":
                os.link(src, dst)
            else:
                os.symlink(src.resolve(), dst)
        manifest.append({
            "crop_id": cid, "split": r["split"], "label": r["label"], "dataset_path": str(rel),
            "source_crop": r["crop_path"], "source_frame": r.get("frame_path", ""), "video": r["video"],
            "video_stem": r["video_stem"], "video_code": r["video_code"], "video_class": r["video_class"],
            "frame_idx": r["frame_idx"], "time_sec": r["time_sec"], "side": r["side"],
            "subject_id": r["subject_id"], "pair_group": r["group"], "is_named_subject": r["is_named_subject"],
            "x1": r["x1"], "y1": r["y1"], "x2": r["x2"], "y2": r["y2"],
            "width": r["width"], "height": r["height"], "status": r["status"],
            "extra_labels": r["extra_labels"], "note": r["note"], "label_source": r["label_source"],
            "sharpness": r["sharpness"], "qc_flags": r["qc_flags"],
        })
    manifest.sort(key=lambda m: (m["split"], m["label"], m["video_stem"], m["side"], int(m["frame_idx"])))
    write_csv(ds_dir / "manifest.csv", manifest)
    write_csv(ds_dir / "excluded.csv", excluded)

    # ---- leakage checks -----------------------------------------------------
    split_videos, split_subjects = defaultdict(set), defaultdict(set)
    for m in manifest:
        split_videos[m["split"]].add(m["video_stem"])
        split_subjects[m["split"]].add(m["subject_id"])
    names = sorted(split_videos)
    overlaps = {"video": {}, "subject": {}}
    for i, s1 in enumerate(names):
        for s2 in names[i + 1:]:
            v = sorted(split_videos[s1] & split_videos[s2])
            p = sorted(split_subjects[s1] & split_subjects[s2])
            if v:
                overlaps["video"][f"{s1}&{s2}"] = v
            if p:
                overlaps["subject"][f"{s1}&{s2}"] = p
    # a person who is only the partner in a video is still visible (arm/hand during passing),
    # so also check every subject seated in each video
    seated_overlap = {}
    for i, s1 in enumerate(names):
        for s2 in names[i + 1:]:
            a1 = set().union(*(video_subjects[v] for v in split_videos[s1])) if split_videos[s1] else set()
            a2 = set().union(*(video_subjects[v] for v in split_videos[s2])) if split_videos[s2] else set()
            if a1 & a2:
                seated_overlap[f"{s1}&{s2}"] = sorted(a1 & a2)

    # ---- conflict analysis: video-level vs person-level split ----------------
    two_person_videos = sorted(v for v, s in video_subjects.items() if len(s - {""}) > 1)
    person_videos = defaultdict(set)
    for v, ss in video_subjects.items():
        for s in ss:
            person_videos[s].add(v)
    conflict = {
        "videos_with_two_examinees": len(two_person_videos),
        "videos_total": len(video_subjects),
        "explanation": (
            "Every video shows two examinees (left and right seat). Splitting by person alone would put "
            "the two seats of one video into different splits (same video in two splits); splitting by "
            "video alone would put the same person into several splits, because each person appears in "
            "many videos. Both rules hold only when the two people who always sit together are kept in "
            "the same split, so the split unit is the subject pair."),
        "pairs_found": {g: sorted(s for s, gg in subj2group.items() if gg == g and s) for g in known_groups},
        "videos_spanning_several_pairs": multi_group_videos,
        "consequence": (f"only {len(known_groups)} independent groups exist, so a fixed split has one pair "
                        f"(2 people) per val/test split; leave-one-pair-out cross-validation (folds.csv) "
                        f"gives a less noisy estimate"),
        "person_to_videos": {s: len(v) for s, v in sorted(person_videos.items()) if s},
    }

    # ---- counts ---------------------------------------------------------------
    def table(key):
        t = defaultdict(Counter)
        for m in manifest:
            t[m[key]][m["label"]] += 1
        return {k: dict(sorted(v.items())) for k, v in sorted(t.items())}

    split_class = table("split")
    report = {
        "params": {"labels": str(labels_path), "split": a.split, "group_to_split": group2split,
                   "drop_flags": sorted(drop_flags), "include_multi": a.include_multi,
                   "keep_near_dups": a.keep_near_dups, "link": a.link},
        "n_selected": len(manifest),
        "n_excluded": len(excluded),
        "excluded_by_reason": dict(Counter(e["reason"] for e in excluded).most_common()),
        "per_class": dict(sorted(Counter(m["label"] for m in manifest).items())),
        "per_split_class": split_class,
        "per_subject_class": table("subject_id"),
        "per_video": dict(sorted(Counter(m["video_stem"] for m in manifest).items())),
        "per_split_videos": {s: sorted(v) for s, v in split_videos.items()},
        "per_split_subjects": {s: sorted(v) for s, v in split_subjects.items()},
        "leakage": {"video_overlap": overlaps["video"], "subject_overlap": overlaps["subject"],
                    "seated_person_overlap": seated_overlap,
                    "ok": not (overlaps["video"] or overlaps["subject"] or seated_overlap)},
        "missing_classes_per_split": {s: [c for c in classes if not split_class.get(s, {}).get(c)]
                                      for s in names},
        "video_vs_person_conflict": conflict,
    }

    # ---- leave-one-pair-out folds (computed from the selected images) -------------
    folds = []
    for k, test_g in enumerate(known_groups):
        val_g = known_groups[(k + 1) % len(known_groups)] if len(known_groups) > 2 else ""
        for role, gs in (("test", [test_g]), ("val", [val_g] if val_g else []),
                         ("train", [g for g in known_groups if g not in (test_g, val_g)])):
            cnt = Counter(m["label"] for m in manifest if m["pair_group"] in gs)
            folds.append({"fold": k, "role": role, "pair_groups": "+".join(gs), "n": sum(cnt.values()),
                          **{c: cnt.get(c, 0) for c in classes}})
    write_csv(ds_dir / "folds.csv", folds)
    with open(ds_dir / "split_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ---- console summary ------------------------------------------------------
    print(f"selected {len(manifest)} / {len(crops)} crops -> {ds_dir}")
    print("excluded:", report["excluded_by_reason"])
    print(f"{'split':<8}" + "".join(f"{c:>16}" for c in classes) + f"{'total':>8}")
    for s in names:
        row = split_class.get(s, {})
        print(f"{s:<8}" + "".join(f"{row.get(c, 0):>16}" for c in classes) + f"{sum(row.values()):>8}")
    print("leakage ok:", report["leakage"]["ok"])
    if any(report["missing_classes_per_split"].values()):
        print("classes missing in a split:", {k: v for k, v in report["missing_classes_per_split"].items() if v})


if __name__ == "__main__":
    main()

"""Shared helpers for the exam-behaviour image dataset pipeline.

Used by extract_person_frames.py, quality_check.py, labeling.py,
build_dataset.py and make_report.py.
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv", ".m4v"}
SIDES = ("L", "R")

# Fallbacks used only if the config file does not define them.
DEFAULT_CLASS_MAP = {
    "c1": "phone_use",
    "c2": "passing",
    "c3": "looking_around",
    "c4": "note",
    "c5": "normal",
}


# ----------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------
def load_config(path: str | os.PathLike | None) -> dict:
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def class_map(cfg: dict) -> dict:
    return cfg.get("classes", DEFAULT_CLASS_MAP)


def class_names(cfg: dict) -> list[str]:
    return list(class_map(cfg).values())


# ----------------------------------------------------------------------------
# file-name parsing
# ----------------------------------------------------------------------------
_NAME_RE = re.compile(r"^v_(c\d+)_(.+)$", re.IGNORECASE)


def parse_video_name(name: str) -> dict:
    """v_c1_s1_s2.MOV -> {code: c1, subjects: [s1, s2], variant: ''}.

    v_c1_s1_v1.MOV -> {code: c1, subjects: [s1], variant: 'v1'}.
    Unknown patterns return code '' and empty subjects.
    """
    stem = Path(name).stem
    m = _NAME_RE.match(stem)
    if not m:
        return {"stem": stem, "code": "", "subjects": [], "variant": ""}
    code = m.group(1).lower()
    subjects, variant = [], ""
    for tok in m.group(2).split("_"):
        t = tok.lower()
        if re.fullmatch(r"s\d+", t):
            subjects.append(t)
        elif re.fullmatch(r"v\d+", t):
            variant = t
    return {"stem": stem, "code": code, "subjects": subjects, "variant": variant}


def subject_pair_group(subject: str) -> str:
    """s1/s2 -> 's1s2', s3/s4 -> 's3s4' (the dataset records subjects in fixed pairs)."""
    m = re.fullmatch(r"s(\d+)", subject or "")
    if not m:
        return ""
    n = int(m.group(1))
    a = n if n % 2 else n - 1
    return f"s{a}s{a + 1}"


def infer_side_subjects(name: str, cfg: dict) -> dict:
    """Subject id per seat side.

    Priority: explicit per-video "subjects" in config > rule (odd id = left,
    even id = right, verified visually for all 37 videos of this dataset).
    """
    vcfg = cfg.get("videos", {}).get(Path(name).name, {})
    if "subjects" in vcfg:
        return dict(vcfg["subjects"])
    info = parse_video_name(name)
    if not info["subjects"]:
        return {"L": "", "R": ""}
    n = int(info["subjects"][0][1:])
    odd = n if n % 2 else n - 1
    return {"L": f"s{odd}", "R": f"s{odd + 1}"}


def list_videos(inputs: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in inputs:
        p = Path(p)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in VIDEO_EXTS and not q.name.startswith("."))
        elif p.is_file():
            out.append(p)
    # de-duplicate, keep order
    seen, uniq = set(), []
    for q in out:
        if q.resolve() not in seen:
            seen.add(q.resolve())
            uniq.append(q)
    return uniq


# ----------------------------------------------------------------------------
# crop geometry
# ----------------------------------------------------------------------------
def compute_crop_boxes(video_name: str, cfg: dict, frame_w: int, frame_h: int) -> dict:
    """Return {'L': [x1,y1,x2,y2], 'R': [...]} in reference-frame coordinates.

    Priority per side:
      1. videos[<name>].crop_boxes[side]       explicit crop box
      2. videos[<name>].person_boxes + crop_policy  (default path)
      3. default_person_boxes + crop_policy      (unknown videos)
    A global "extra_margin_px" from crop_policy is applied to every box.
    """
    pol = cfg.get("crop_policy", {})
    outer = pol.get("outer_margin_px", 60)
    top = pol.get("top_margin_px", 70)
    bottom = pol.get("bottom_margin_px", 80)
    inner_mode = pol.get("inner_mode", "neighbor_edge")
    inner_gap = pol.get("inner_gap_px", 20)
    midline_overlap = pol.get("midline_overlap_px", 100)
    extra = pol.get("extra_margin_px", 0)

    vcfg = cfg.get("videos", {}).get(Path(video_name).name, {})
    persons = vcfg.get("person_boxes") or cfg.get("default_person_boxes")
    explicit = vcfg.get("crop_boxes", {})
    boxes = {}
    if persons:
        Lp, Rp = persons["L"], persons["R"]
        if inner_mode == "midline":
            mid = (Lp[2] + Rp[0]) / 2
            l_inner, r_inner = mid + midline_overlap, mid - midline_overlap
        elif inner_mode == "tight":
            l_inner, r_inner = Lp[2] + outer, Rp[0] - outer
        else:  # neighbor_edge: extend into the aisle up to the neighbour's body edge
            l_inner, r_inner = Rp[0] - inner_gap, Lp[2] + inner_gap
        boxes["L"] = [Lp[0] - outer, Lp[1] - top, l_inner, Lp[3] + bottom]
        boxes["R"] = [r_inner, Rp[1] - top, Rp[2] + outer, Rp[3] + bottom]
    for s in SIDES:
        if s in explicit:
            boxes[s] = list(explicit[s])
    for s in list(boxes):
        x1, y1, x2, y2 = boxes[s]
        x1, y1, x2, y2 = x1 - extra, y1 - extra, x2 + extra, y2 + extra
        x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
        x2, y2 = min(frame_w, int(round(x2))), min(frame_h, int(round(y2)))
        boxes[s] = [x1, y1, x2, y2]
    return boxes


def shift_box_inside(box, dx, dy, frame_w, frame_h):
    """Translate a box by (dx, dy) and push it back inside the frame without resizing."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    nx1 = int(round(x1 + dx))
    ny1 = int(round(y1 + dy))
    nx1 = min(max(0, nx1), frame_w - w)
    ny1 = min(max(0, ny1), frame_h - h)
    return [nx1, ny1, nx1 + w, ny1 + h]


# ----------------------------------------------------------------------------
# image hashing / similarity
# ----------------------------------------------------------------------------
def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def phash_hex(img) -> str:
    g = cv2.resize(to_gray(img), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    med = np.median(d[1:])
    bits = d > med
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return f"{v:016x}"


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def small_gray(img, size=64):
    return cv2.resize(to_gray(img), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


# ----------------------------------------------------------------------------
# csv helpers
# ----------------------------------------------------------------------------
def write_csv(path, rows: list[dict], fieldnames: list[str] | None = None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def imread_unicode(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img, params=None) -> bool:
    ext = Path(path).suffix
    ok, buf = cv2.imencode(ext, img, params or [])
    if ok:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        buf.tofile(str(path))
    return ok

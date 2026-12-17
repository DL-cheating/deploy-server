#!/usr/bin/env python3
"""Extract frames from exam-room videos and split them into one image per examinee.

Pipeline step 1 of 5 (extract -> quality_check -> labeling -> build_dataset -> make_report).

What it does
  * analyses every video (resolution, fps, duration, codec, camera shake, motion range)
  * samples frames every --interval seconds (per-class override in config, e.g. c2 = 0.25 s)
  * crops the left and right examinee with per-video coordinates from the config
    (no YOLO; boxes are translated per frame by the measured camera shift)
  * stores crops at native resolution (no resizing) + full frames (optional)
  * writes metadata (video, frame index, time, side, subject id, crop box, shift)
  * --preview renders crop-verification sheets without extracting everything

Original videos are only read, never modified.

Examples
  python extract_person_frames.py --input Dataset_cheating --output output --preview \
      --videos v_c2_s1_s2.MOV v_c5_s3_s4.MOV
  python extract_person_frames.py --input Dataset_cheating --output output
  python extract_person_frames.py --input Dataset_cheating --output out2 --interval 1.0 --crop-format jpg
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from dataset_common import (
    SIDES,
    class_map,
    compute_crop_boxes,
    imwrite_unicode,
    infer_side_subjects,
    list_videos,
    load_config,
    parse_video_name,
    shift_box_inside,
    subject_pair_group,
    write_csv,
)


# ----------------------------------------------------------------------------
def build_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="video files and/or folders")
    ap.add_argument("--output", required=True, help="output root folder (created if missing)")
    ap.add_argument("--config", default=str(Path(__file__).with_name("crop_config.json")))
    ap.add_argument("--videos", nargs="*", help="only process these file names (e.g. v_c2_s1_s2.MOV)")
    ap.add_argument("--interval", type=float, help="sampling interval in seconds (overrides config)")
    ap.add_argument("--no-interval-override", action="store_true",
                    help="ignore per-class interval overrides (use --interval for every video)")
    ap.add_argument("--start", type=float, help="first sample time in seconds")
    ap.add_argument("--crop-format", choices=["png", "jpg", "webp"], help="crop image format")
    ap.add_argument("--frame-format", choices=["png", "jpg", "webp"], help="full-frame image format")
    ap.add_argument("--jpeg-quality", type=int, help="JPEG/WebP quality 1-100")
    ap.add_argument("--png-compression", type=int, help="PNG compression 0-9 (lossless at any level)")
    ap.add_argument("--no-save-frames", action="store_true", help="do not store full frames")
    ap.add_argument("--no-stabilize", action="store_true", help="disable camera-shift compensation")
    ap.add_argument("--margin", type=int, help="extra margin in px added to every crop box")
    ap.add_argument("--inner-mode", choices=["neighbor_edge", "midline", "tight"], help="crop inner-edge policy")
    ap.add_argument("--preview", action="store_true", help="only render crop-verification sheets")
    ap.add_argument("--preview-times", type=float, nargs="*",
                    help="times (s) to show in preview; default: start, peak-motion, end")
    ap.add_argument("--analyze-only", action="store_true", help="only write metadata/videos.csv")
    return ap.parse_args()


def resolve_settings(args, cfg):
    s = dict(cfg.get("sampling", {}))
    o = dict(cfg.get("output", {}))
    st = dict(cfg.get("stabilization", {}))
    if args.interval is not None:
        s["interval_sec"] = args.interval
    if args.no_interval_override:
        s["interval_by_code"] = {}
    if args.start is not None:
        s["start_sec"] = args.start
    for k_arg, k_cfg in [("crop_format", "crop_format"), ("frame_format", "frame_format"),
                         ("jpeg_quality", "jpeg_quality"), ("png_compression", "png_compression")]:
        v = getattr(args, k_arg)
        if v is not None:
            o[k_cfg] = v
    if args.no_save_frames:
        o["save_frames"] = False
    if args.no_stabilize:
        st["enabled"] = False
    if args.margin is not None:
        cfg.setdefault("crop_policy", {})["extra_margin_px"] = args.margin
    if args.inner_mode:
        cfg.setdefault("crop_policy", {})["inner_mode"] = args.inner_mode
    s.setdefault("interval_sec", 0.5)
    s.setdefault("interval_by_code", {})
    s.setdefault("start_sec", 0.0)
    o.setdefault("crop_format", "png")
    o.setdefault("frame_format", "jpg")
    o.setdefault("jpeg_quality", 95)
    o.setdefault("png_compression", 3)
    o.setdefault("save_frames", True)
    st.setdefault("enabled", True)
    st.setdefault("reference", "middle")
    st.setdefault("downscale", 4)
    st.setdefault("max_shift_px", 120)
    return s, o, st


def encode_params(fmt, o):
    if fmt == "jpg":
        return [cv2.IMWRITE_JPEG_QUALITY, int(o["jpeg_quality"])]
    if fmt == "webp":
        return [cv2.IMWRITE_WEBP_QUALITY, int(o["jpeg_quality"])]
    return [cv2.IMWRITE_PNG_COMPRESSION, int(o["png_compression"])]


def fourcc_str(v):
    v = int(v)
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\x00")


# ----------------------------------------------------------------------------
def scan_video(path: Path, sample_idx: set[int], ds: int):
    """Single sequential decode.

    Returns (meta, frames{idx: bgr}, shifts_rel0{idx: (dx,dy,resp)}, motion_acc (ds-scaled, frame-0 coords)).
    Shifts are measured against frame 0 for every 2nd frame and every sampled frame.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "frame_count_header": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "codec": fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)),
    }
    W, H = meta["width"] // ds, meta["height"] // ds
    win = cv2.createHanningWindow((W, H), cv2.CV_32F)
    ref0 = None
    prev_aligned = None
    acc = np.zeros((H, W), np.float32)
    frames, shifts = {}, {}
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in sample_idx:
            frames[i] = f
        if i % 2 == 0 or i in sample_idx:
            g = cv2.cvtColor(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if ref0 is None:
                ref0 = g
            (dx, dy), resp = cv2.phaseCorrelate(ref0, g, win)
            shifts[i] = (dx * ds, dy * ds, resp)
            if i % 2 == 0:
                M = np.float32([[1, 0, -dx], [0, 1, -dy]])
                ga = cv2.GaussianBlur(cv2.warpAffine(g, M, (W, H), borderMode=cv2.BORDER_REPLICATE), (5, 5), 0)
                if prev_aligned is not None:
                    acc += (cv2.absdiff(ga, prev_aligned) > 14).astype(np.float32)
                prev_aligned = ga
        i += 1
    cap.release()
    meta["frame_count_decoded"] = i
    meta["duration_sec"] = i / meta["fps"] if meta["fps"] else 0.0
    b = max(2, W // 100)
    acc[:b] = 0; acc[-b:] = 0; acc[:, :b] = 0; acc[:, -b:] = 0
    return meta, frames, shifts, acc


def motion_coverage(acc, boxes_frame0, ds, frame_w):
    """Share of motion energy (own half of the frame) that falls inside each crop box."""
    H, W = acc.shape
    out = {}
    total = acc.sum()
    union = np.zeros_like(acc, bool)
    for s, (x1, y1, x2, y2) in boxes_frame0.items():
        m = np.zeros_like(acc, bool)
        m[max(0, y1 // ds):min(H, y2 // ds), max(0, x1 // ds):min(W, x2 // ds)] = True
        union |= m
        half = np.zeros_like(acc, bool)
        if s == "L":
            half[:, : (frame_w // 2) // ds] = True
        else:
            half[:, (frame_w // 2) // ds:] = True
        own = acc[half].sum()
        out[f"motion_in_crop_{s}"] = float(acc[half & m].sum() / own) if own > 0 else 1.0
    out["motion_in_any_crop"] = float(acc[union].sum() / total) if total > 0 else 1.0
    return out


def sample_indices(fps, n_frames, interval, start):
    idx, t = [], start
    while True:
        k = int(round(t * fps))
        if k >= n_frames:
            break
        if not idx or k != idx[-1]:
            idx.append(k)
        t += interval
    return idx


def draw_boxes(frame, boxes, color_map=None):
    vis = frame.copy()
    color_map = color_map or {"L": (0, 200, 255), "R": (255, 120, 0)}
    for s, (x1, y1, x2, y2) in boxes.items():
        cv2.rectangle(vis, (x1, y1), (x2, y2), color_map[s], 6)
        cv2.putText(vis, s, (x1 + 12, y1 + 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, color_map[s], 5)
    return vis


def render_preview_row(frame, boxes, label):
    """[full frame with boxes | L crop | R crop], each scaled to the same height."""
    Hh = 420
    vis = draw_boxes(frame, boxes)
    parts = [cv2.resize(vis, (int(vis.shape[1] * Hh / vis.shape[0]), Hh), interpolation=cv2.INTER_AREA)]
    for s in SIDES:
        x1, y1, x2, y2 = boxes[s]
        c = frame[y1:y2, x1:x2]
        parts.append(cv2.resize(c, (int(c.shape[1] * Hh / c.shape[0]), Hh), interpolation=cv2.INTER_AREA))
        cv2.putText(parts[-1], f"{s} {x2 - x1}x{y2 - y1}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(parts[-1], f"{s} {x2 - x1}x{y2 - y1}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    sep = np.full((Hh, 8, 3), 255, np.uint8)
    row = np.hstack([parts[0], sep, parts[1], sep, parts[2]])
    cv2.putText(row, label, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
    cv2.putText(row, label, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return row


# ----------------------------------------------------------------------------
def main():
    args = build_args()
    cfg = load_config(args.config)
    samp, outcfg, stab = resolve_settings(args, cfg)
    cmap = class_map(cfg)
    out = Path(args.output)
    (out / "metadata").mkdir(parents=True, exist_ok=True)

    videos = list_videos(args.input)
    if args.videos:
        wanted = {v.lower() for v in args.videos}
        videos = [v for v in videos if v.name.lower() in wanted or v.stem.lower() in wanted]
    if not videos:
        sys.exit("no videos found")

    ds = int(stab["downscale"])
    video_rows, crop_rows = [], []
    preview_rows_all = []
    t_start = time.time()
    for vi, vpath in enumerate(videos, 1):
        info = parse_video_name(vpath.name)
        code = info["code"]
        interval = float(samp["interval_by_code"].get(code, samp["interval_sec"]))
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_hdr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if args.preview:
            idx_list = list(range(0, n_hdr))  # keep all to choose preview frames
            want = set(range(0, n_hdr, max(1, int(round(fps * 0.25)))))
        else:
            idx_list = sample_indices(fps, n_hdr, interval, float(samp["start_sec"]))
            want = set(idx_list)
        if args.analyze_only:
            want = set()
        meta, frames, shifts, acc = scan_video(vpath, want, ds)
        n = meta["frame_count_decoded"]
        W, H = meta["width"], meta["height"]

        ref_idx = {"first": 0, "middle": n // 2}.get(stab["reference"], n // 2)
        # shift of the reference frame relative to frame 0 (closest measured frame)
        ref_key = min(shifts, key=lambda k: abs(k - ref_idx)) if shifts else 0
        rdx, rdy, _ = shifts.get(ref_key, (0.0, 0.0, 1.0))
        base_boxes = compute_crop_boxes(vpath.name, cfg, W, H)
        subjects = infer_side_subjects(vpath.name, cfg)

        sh = np.array([v[:2] for v in shifts.values()]) - np.array([rdx, rdy]) if shifts else np.zeros((1, 2))
        boxes_f0 = {s: shift_box_inside(b, -rdx, -rdy, W, H) for s, b in base_boxes.items()}
        cov = motion_coverage(acc, boxes_f0, ds, W)
        vrow = {
            "video": vpath.name, "code": code, "video_class": cmap.get(code, ""),
            "subjects_in_name": "+".join(info["subjects"]), "variant": info["variant"],
            "subject_L": subjects.get("L", ""), "subject_R": subjects.get("R", ""),
            "pair_group": subject_pair_group(subjects.get("L", "")),
            "width": W, "height": H, "fps": round(meta["fps"], 3), "codec": meta["codec"],
            "frame_count": n, "frame_count_header": meta["frame_count_header"],
            "duration_sec": round(meta["duration_sec"], 3),
            "file_size_mb": round(vpath.stat().st_size / 2**20, 2),
            "interval_sec": interval,
            "camera_shift_max_px": round(float(np.abs(sh).max()), 1),
            "camera_shift_p95_px": round(float(np.percentile(np.abs(sh), 95)), 1),
            "crop_L": " ".join(map(str, base_boxes.get("L", []))),
            "crop_R": " ".join(map(str, base_boxes.get("R", []))),
            "crop_L_wh": "x".join(map(str, [base_boxes["L"][2] - base_boxes["L"][0], base_boxes["L"][3] - base_boxes["L"][1]])),
            "crop_R_wh": "x".join(map(str, [base_boxes["R"][2] - base_boxes["R"][0], base_boxes["R"][3] - base_boxes["R"][1]])),
            **{k: round(v, 4) for k, v in cov.items()},
        }
        if args.analyze_only:
            video_rows.append(vrow)
            print(f"[{vi}/{len(videos)}] {vpath.name}: analysed")
            continue

        def box_at(idx, side):
            if not stab["enabled"] or idx not in shifts:
                return list(base_boxes[side]), 0.0, 0.0
            dx, dy, _ = shifts[idx]
            dx, dy = dx - rdx, dy - rdy
            lim = float(stab["max_shift_px"])
            if abs(dx) > lim or abs(dy) > lim:  # implausible estimate -> do not move the box
                dx, dy = 0.0, 0.0
            return shift_box_inside(base_boxes[side], dx, dy, W, H), dx, dy

        if args.preview:
            if args.preview_times:
                times = args.preview_times
                pidx = [min(n - 1, int(round(t * fps))) for t in times]
            else:
                # start, frame with most motion change in sampled set, end
                keys = sorted(frames)
                diffs = []
                for a, b in zip(keys, keys[1:]):
                    ga = cv2.resize(frames[a], (240, 135)).astype(np.float32)
                    gb = cv2.resize(frames[b], (240, 135)).astype(np.float32)
                    diffs.append((np.abs(ga - gb).mean(), b))
                peak = max(diffs)[1] if diffs else keys[len(keys) // 2]
                pidx = [keys[0], peak, keys[-1]]
            for k in pidx:
                k = min(frames, key=lambda q: abs(q - k))
                bx = {s: box_at(k, s)[0] for s in SIDES}
                preview_rows_all.append(render_preview_row(frames[k], bx, f"{vpath.stem}  t={k / fps:.2f}s  f={k}"))
            video_rows.append(vrow)
            print(f"[{vi}/{len(videos)}] {vpath.name}: preview rows {len(pidx)}")
            continue

        # ---- full extraction -------------------------------------------------
        cfmt, ffmt = outcfg["crop_format"], outcfg["frame_format"]
        cpar, fpar = encode_params(cfmt, outcfg), encode_params(ffmt, outcfg)
        n_saved = 0
        for k in idx_list:
            if k not in frames:
                continue
            f = frames[k]
            t = k / fps
            tag = f"{vpath.stem}__f{k:05d}_t{int(round(t * 1000)):06d}ms"
            frame_rel = ""
            if outcfg["save_frames"]:
                frame_rel = f"frames/{vpath.stem}/{tag}.{ffmt}"
                imwrite_unicode(out / frame_rel, f, fpar)
            for s in SIDES:
                bx, dx, dy = box_at(k, s)
                x1, y1, x2, y2 = bx
                crop = f[y1:y2, x1:x2]
                subj = subjects.get(s, "") or "sNA"
                crop_rel = f"crops/{vpath.stem}/{tag}__{s}_{subj}.{cfmt}"
                imwrite_unicode(out / crop_rel, crop, cpar)
                crop_rows.append({
                    "crop_id": f"{tag}__{s}",
                    "crop_path": crop_rel,
                    "frame_path": frame_rel,
                    "video": vpath.name,
                    "video_stem": vpath.stem,
                    "video_code": code,
                    "video_class": cmap.get(code, ""),
                    "frame_idx": k,
                    "time_sec": round(t, 3),
                    "side": s,
                    "position": "left" if s == "L" else "right",
                    "subject_id": subjects.get(s, ""),
                    "pair_group": subject_pair_group(subjects.get(s, "")),
                    "is_named_subject": int(subjects.get(s, "") in info["subjects"]),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "width": x2 - x1, "height": y2 - y1,
                    "shift_dx": round(dx, 1), "shift_dy": round(dy, 1),
                    "interval_sec": interval,
                    "format": cfmt,
                })
                n_saved += 1
        vrow["n_frames_sampled"] = len([k for k in idx_list if k in frames])
        vrow["n_crops"] = n_saved
        video_rows.append(vrow)
        print(f"[{vi}/{len(videos)}] {vpath.name}: {vrow['n_frames_sampled']} frames -> {n_saved} crops "
              f"(interval {interval}s, shift max {vrow['camera_shift_max_px']}px, "
              f"motion in crop L {cov['motion_in_crop_L']:.3f} R {cov['motion_in_crop_R']:.3f})")

    if args.preview:
        pdir = out / "preview"
        pdir.mkdir(parents=True, exist_ok=True)
        per_sheet = 6
        for i in range(0, len(preview_rows_all), per_sheet):
            rows = preview_rows_all[i:i + per_sheet]
            wmax = max(r.shape[1] for r in rows)
            rows = [np.hstack([r, np.zeros((r.shape[0], wmax - r.shape[1], 3), np.uint8)]) for r in rows]
            imwrite_unicode(pdir / f"crop_preview_{i // per_sheet:02d}.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        write_csv(out / "metadata" / "videos_preview.csv", video_rows)
        print(f"preview sheets -> {pdir}")
        return

    write_csv(out / "metadata" / "videos.csv", video_rows)
    if crop_rows:
        crops_csv = out / "metadata" / "crops.csv"
        if args.videos and crops_csv.exists():
            # partial run: replace only the rows of the processed videos
            from dataset_common import read_csv
            done = {r["video"] for r in video_rows}
            old = [r for r in read_csv(crops_csv) if r["video"] not in done]
            crop_rows = old + crop_rows
        write_csv(crops_csv, crop_rows)
    print(f"done: {len(video_rows)} videos, {len(crop_rows)} crops, {time.time() - t_start:.0f}s -> {out}")


if __name__ == "__main__":
    main()

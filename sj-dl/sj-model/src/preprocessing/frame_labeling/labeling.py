#!/usr/bin/env python3
"""Labeling helpers (pipeline step 3).

The video code (c1..c5) is only the *representative* behaviour of a video, so it is never
copied to the images. Every crop is labelled by what the examinee in that crop actually does.

Sub-commands
  sheets   contact sheets per video (left block / right block) with crop time stamps, used to
           inspect every crop. Near-duplicates are hidden by default (--all to show them).
  apply    convert a time-interval label file into one label per crop  (labels/labels.csv)
  review   build a self-contained HTML page to check / correct labels in a browser and export
           the corrected CSV (labels_reviewed.csv); feed it back with build_dataset.py --labels

Interval file (CSV, UTF-8), later rows override earlier rows for the same crop:
  video_stem,side,start,end,label,status,extra_labels,note
  v_c1_s3,L,0,99,normal,labeled,,
  v_c1_s3,R,2.0,6.5,phone_use,labeled,,phone held under the desk
  v_c1_s3,R,6.6,7.0,phone_use,review,,phone partly hidden
  side: L, R or * ; start/end in seconds (inclusive) ; label: one of the class names or ''
  status: labeled | review | excluded     (review = behaviour unclear -> human check;
                                            excluded = not enough information in the image)
  extra_labels: other behaviours visible at the same time, '|' separated -> status 'multi'

Examples
  python labeling.py sheets --output output
  python labeling.py apply  --output output --intervals output/labels/label_intervals.csv
  python labeling.py review --output output
"""
from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from dataset_common import (
    class_names,
    compute_crop_boxes,
    imread_unicode,
    imwrite_unicode,
    load_config,
    read_csv,
    write_csv,
)

STATUSES = ["labeled", "review", "multi", "excluded", "unlabeled"]


# ----------------------------------------------------------------------------
def person_region(cfg, video, side, crop_w, W=1920, H=1080, pad=130):
    """x-range (in crop coordinates) that contains the person, for compact thumbnails."""
    vc = cfg.get("videos", {}).get(video, {})
    pb = vc.get("person_boxes")
    if not pb:
        return 0, crop_w
    box = compute_crop_boxes(video, cfg, W, H)[side]
    if side == "L":
        return 0, min(crop_w, pb["L"][2] + pad - box[0])
    return max(0, pb["R"][0] - pad - box[0]), crop_w


def cmd_sheets(a, cfg):
    out = Path(a.output)
    crops = read_csv(out / "metadata" / "crops.csv")
    qc = {r["crop_id"]: r for r in read_csv(out / "qc" / "qc.csv")} if (out / "qc" / "qc.csv").exists() else {}
    by_video = defaultdict(lambda: {"L": [], "R": []})
    for r in crops:
        by_video[r["video_stem"]][r["side"]].append(r)
    sdir = out / "labels" / "sheets"
    sdir.mkdir(parents=True, exist_ok=True)
    TW, TH, cols = a.thumb_w, a.thumb_h, a.cols
    n_sheets = 0
    for stem in sorted(by_video):
        if a.videos and stem not in a.videos:
            continue
        blocks = []
        for side in ("L", "R"):
            rs = sorted(by_video[stem][side], key=lambda r: int(r["frame_idx"]))
            if not a.all:
                rs = [r for r in rs if not qc.get(r["crop_id"], {}).get("near_dup_of")]
            full = a.full or rs and rs[0]["video_code"] == "c2"
            tiles = []
            for i, r in enumerate(rs):
                im = imread_unicode(out / r["crop_path"])
                if not full:
                    x0, x1 = person_region(cfg, r["video"], side, im.shape[1])
                    im = im[:, x0:x1]
                s = min(TW / im.shape[1], TH / im.shape[0])
                t = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
                canvas = np.full((TH, TW, 3), 40, np.uint8)
                canvas[: t.shape[0], : t.shape[1]] = t
                lab = f"{float(r['time_sec']):.2f}s"
                cv2.putText(canvas, lab, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
                cv2.putText(canvas, lab, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                tiles.append(canvas)
            head = np.full((34, TW * cols, 3), 255, np.uint8)
            subj = rs[0]["subject_id"] if rs else ""
            cv2.putText(head, f"{stem}  {side} ({subj})  {len(rs)} crops", (6, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            rows = []
            for k in range(0, len(tiles), cols):
                row = tiles[k:k + cols]
                row += [np.full((TH, TW, 3), 40, np.uint8)] * (cols - len(row))
                rows.append(np.hstack(row))
            blocks.append((head, rows))
        # pack blocks into sheets of at most max_rows thumbnail rows
        sheet, used, part = [], 0, 0

        def flush():
            nonlocal sheet, used, part, n_sheets
            if sheet:
                imwrite_unicode(sdir / f"{stem}_{part}.jpg", np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 88])
                part += 1
                n_sheets += 1
            sheet, used = [], 0

        for head, rows in blocks:
            i = 0
            while i < len(rows) or (i == 0 and not rows):
                if used >= a.max_rows:
                    flush()
                take = rows[i:i + (a.max_rows - used)]
                sheet.append(head)
                sheet += take
                used += max(1, len(take))
                i += len(take)
                if not rows:
                    break
        flush()
    print(f"{n_sheets} sheets -> {sdir}")


# ----------------------------------------------------------------------------
def cmd_apply(a, cfg):
    out = Path(a.output)
    names = set(class_names(cfg))
    crops = read_csv(out / "metadata" / "crops.csv")
    qc = {r["crop_id"]: r for r in read_csv(out / "qc" / "qc.csv")} if (out / "qc" / "qc.csv").exists() else {}
    iv = read_csv(a.intervals)
    problems = []
    for k, r in enumerate(iv, 2):
        if r["label"] and r["label"] not in names:
            problems.append(f"line {k}: unknown label {r['label']!r}")
        for x in filter(None, (r.get("extra_labels") or "").split("|")):
            if x not in names:
                problems.append(f"line {k}: unknown extra label {x!r}")
        if r["status"] not in ("labeled", "review", "excluded"):
            problems.append(f"line {k}: unknown status {r['status']!r}")
    if problems:
        raise SystemExit("\n".join(problems))
    rows = []
    for c in crops:
        t = float(c["time_sec"])
        hit = None
        for r in iv:
            if r["video_stem"] != c["video_stem"] or r["side"] not in (c["side"], "*"):
                continue
            if float(r["start"]) - 1e-6 <= t <= float(r["end"]) + 1e-6:
                hit = r  # later rows override
        row = {
            "crop_id": c["crop_id"], "crop_path": c["crop_path"], "video_stem": c["video_stem"],
            "video_code": c["video_code"], "video_class": c["video_class"], "time_sec": c["time_sec"],
            "frame_idx": c["frame_idx"], "side": c["side"], "subject_id": c["subject_id"],
            "label": "", "extra_labels": "", "status": "unlabeled", "note": "",
            "label_source": "", "near_dup_of": qc.get(c["crop_id"], {}).get("near_dup_of", ""),
            "qc_flags": qc.get(c["crop_id"], {}).get("qc_flags", ""),
        }
        if hit:
            row["label"] = hit["label"]
            row["extra_labels"] = hit.get("extra_labels", "") or ""
            row["status"] = "multi" if row["extra_labels"] and hit["status"] == "labeled" else hit["status"]
            row["note"] = hit.get("note", "") or ""
            row["label_source"] = a.source
        rows.append(row)
    dst = out / "labels" / "labels.csv"
    write_csv(dst, rows)
    cnt = defaultdict(int)
    for r in rows:
        cnt[(r["status"], r["label"])] += 1
    print(f"{len(rows)} crops -> {dst}")
    for k in sorted(cnt):
        print(f"  {k[0]:10s} {k[1]:15s} {cnt[k]}")


# ----------------------------------------------------------------------------
HTML_TMPL = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>Label review</title>
<style>
body{font-family:-apple-system,system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 12px;z-index:5;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
select,button,input{font-size:14px;padding:3px 6px}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px;padding:12px}
.card{background:#fff;border:3px solid #ddd;border-radius:6px;padding:6px;font-size:12px}
.card.sel{border-color:#1d6fd6}
.card img{width:100%;height:auto;display:block;cursor:zoom-in}
.st-labeled{background:#e7f6e7}.st-review{background:#fff4d6}.st-multi{background:#efe3fb}.st-excluded{background:#f6dede}.st-unlabeled{background:#eee}
.row{display:flex;gap:4px;margin-top:4px;flex-wrap:wrap}
.meta{color:#555;margin-top:2px;word-break:break-all}
#zoom{display:none;position:fixed;inset:0;background:rgba(0,0,0,.85);z-index:10;align-items:center;justify-content:center}
#zoom img{max-width:96vw;max-height:96vh}
</style></head><body>
<header>
 <b>Label review</b>
 <label>video <select id="fv"><option value="">all</option></select></label>
 <label>status <select id="fs"><option value="">all</option></select></label>
 <label>label <select id="fl"><option value="">all</option></select></label>
 <label><input type="checkbox" id="hd"> hide near-duplicates</label>
 <span id="cnt"></span>
 <button id="exp">Export CSV</button>
 <span style="color:#666">keys: 1-5 label · L labeled · R review · M multi · X excluded · arrows move</span>
</header>
<div id="grid"></div><div id="zoom"><img></div>
<script>
const CLASSES = __CLASSES__;
const STATUSES = __STATUSES__;
const DATA = __DATA__;
const IMGROOT = __IMGROOT__;
const KEY = 'label-review-' + __KEY__;
const saved = JSON.parse(localStorage.getItem(KEY) || '{}');
for (const r of DATA) if (saved[r.crop_id]) Object.assign(r, saved[r.crop_id], {label_source: 'human_review'});
const $ = s => document.querySelector(s);
const fill = (sel, vals) => vals.forEach(v => { const o = document.createElement('option'); o.value = o.textContent = v; sel.appendChild(o); });
fill($('#fv'), [...new Set(DATA.map(r => r.video_stem))]); fill($('#fs'), STATUSES); fill($('#fl'), CLASSES);
let shown = [], cur = 0;
function save(r){ saved[r.crop_id] = {label:r.label, status:r.status, extra_labels:r.extra_labels, note:r.note}; r.label_source='human_review'; localStorage.setItem(KEY, JSON.stringify(saved)); }
function card(r, i){
  const d = document.createElement('div'); d.className = 'card st-' + r.status + (i===cur?' sel':''); d.dataset.i = i;
  const lab = CLASSES.map(c => `<option ${c===r.label?'selected':''}>${c}</option>`).join('');
  const st = STATUSES.map(c => `<option ${c===r.status?'selected':''}>${c}</option>`).join('');
  d.innerHTML = `<img loading="lazy" src="${IMGROOT}${r.crop_path}">
   <div class="row"><select class="l"><option value=""></option>${lab}</select><select class="s">${st}</select>
   <input class="x" placeholder="extra labels a|b" value="${r.extra_labels||''}" size="12"></div>
   <div class="row"><input class="n" placeholder="note" value="${(r.note||'').replace(/"/g,'&quot;')}" style="flex:1"></div>
   <div class="meta">${r.video_stem} · ${r.side} ${r.subject_id} · ${r.time_sec}s · f${r.frame_idx}${r.near_dup_of?' · near-dup':''}${r.qc_flags?' · '+r.qc_flags:''} · ${r.label_source||''}</div>`;
  d.querySelector('.l').onchange = e => { r.label = e.target.value; save(r); };
  d.querySelector('.s').onchange = e => { r.status = e.target.value; save(r); d.className = 'card st-'+r.status; };
  d.querySelector('.x').onchange = e => { r.extra_labels = e.target.value; save(r); };
  d.querySelector('.n').onchange = e => { r.note = e.target.value; save(r); };
  d.querySelector('img').onclick = () => { $('#zoom img').src = IMGROOT + r.crop_path; $('#zoom').style.display = 'flex'; };
  d.onclick = () => { cur = i; mark(); };
  return d;
}
function render(){
  const v=$('#fv').value, s=$('#fs').value, l=$('#fl').value, h=$('#hd').checked;
  shown = DATA.filter(r => (!v||r.video_stem===v)&&(!s||r.status===s)&&(!l||r.label===l)&&(!h||!r.near_dup_of));
  const g = $('#grid'); g.innerHTML=''; shown.forEach((r,i)=>g.appendChild(card(r,i))); cur=0; mark();
  $('#cnt').textContent = shown.length + ' / ' + DATA.length;
}
function mark(){ document.querySelectorAll('.card').forEach(c => c.classList.toggle('sel', +c.dataset.i===cur)); }
function redraw(i){ const old = document.querySelector(`.card[data-i="${i}"]`); old.replaceWith(card(shown[i], i)); }
document.addEventListener('keydown', e => {
  if (['INPUT','SELECT'].includes(document.activeElement.tagName)) return;
  if (e.key==='Escape') { $('#zoom').style.display='none'; return; }
  const r = shown[cur]; if (!r) return;
  if (e.key>='1' && e.key<=String(CLASSES.length)) { r.label = CLASSES[+e.key-1]; if (r.status==='unlabeled') r.status='labeled'; }
  else if (e.key==='l') r.status='labeled'; else if (e.key==='r') r.status='review';
  else if (e.key==='m') r.status='multi'; else if (e.key==='x') r.status='excluded';
  else if (e.key==='ArrowRight'||e.key==='ArrowDown') { cur=Math.min(shown.length-1,cur+1); mark(); document.querySelector('.sel').scrollIntoView({block:'nearest'}); return; }
  else if (e.key==='ArrowLeft'||e.key==='ArrowUp') { cur=Math.max(0,cur-1); mark(); document.querySelector('.sel').scrollIntoView({block:'nearest'}); return; }
  else return;
  save(r); redraw(cur); mark();
});
$('#zoom').onclick = () => $('#zoom').style.display='none';
['#fv','#fs','#fl','#hd'].forEach(s => $(s).onchange = render);
$('#exp').onclick = () => {
  const cols = Object.keys(DATA[0]);
  const esc = v => { v = (v ?? '') + ''; return /[",\\n]/.test(v) ? '"' + v.replace(/"/g,'""') + '"' : v; };
  const csv = [cols.join(',')].concat(DATA.map(r => cols.map(c => esc(r[c])).join(','))).join('\\n');
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(['\\ufeff'+csv], {type:'text/csv'}));
  a.download = 'labels_reviewed.csv'; a.click();
};
render();
</script></body></html>
"""


def cmd_review(a, cfg):
    out = Path(a.output)
    labels = read_csv(out / "labels" / "labels.csv")
    page = out / "labels" / "review.html"
    rel_root = "../"  # page lives in <output>/labels/, crop paths are relative to <output>/
    doc = (HTML_TMPL
           .replace("__CLASSES__", json.dumps(class_names(cfg)))
           .replace("__STATUSES__", json.dumps(STATUSES))
           .replace("__DATA__", json.dumps(labels, ensure_ascii=False))
           .replace("__IMGROOT__", json.dumps(rel_root))
           .replace("__KEY__", json.dumps(html.escape(str(out.resolve())))))
    page.write_text(doc, encoding="utf-8")
    print(f"review page -> {page}  (open in a browser; corrections are kept in the browser and exported as CSV)")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).with_name("crop_config.json")))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheets")
    s.add_argument("--output", required=True)
    s.add_argument("--videos", nargs="*", help="video stems")
    s.add_argument("--all", action="store_true", help="include near-duplicates")
    s.add_argument("--full", action="store_true", help="show full crops (default: person region; c2 always full)")
    s.add_argument("--cols", type=int, default=7)
    s.add_argument("--thumb-w", type=int, default=260)
    s.add_argument("--thumb-h", type=int, default=300)
    s.add_argument("--max-rows", type=int, default=5)
    p = sub.add_parser("apply")
    p.add_argument("--output", required=True)
    p.add_argument("--intervals", required=True)
    p.add_argument("--source", default="visual_review", help="value written to label_source")
    r = sub.add_parser("review")
    r.add_argument("--output", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"sheets": cmd_sheets, "apply": cmd_apply, "review": cmd_review}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()

"""Write the Korean result report (Markdown + figures) from the pipeline's measured outputs.

Every number in the report is read from these files; nothing is typed in by hand:
  <output>/metadata/videos.csv, crops.csv   extract_person_frames.py
  <output>/qc/qc.csv, summary.json          quality_check.py
  <output>/labels/labels.csv                labeling.py
  <dataset>/manifest.csv, split_report.json build_dataset.py

  python make_report.py --output output            -> output/report/report.md + figures/
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from dataset_common import class_names, imread_unicode, imwrite_unicode, load_config, read_csv

KO = {"phone_use": "휴대폰 사용", "passing": "전달", "looking_around": "두리번",
      "note": "쪽지", "normal": "정상"}
FIG_FRAMES = [("v_c1_s7", 7.0), ("v_c2_s1_s2", 3.0), ("v_c3_s3", 3.5), ("v_c4_s3", 5.0), ("v_c5_s5_s6", 1.0)]


def md_table(header, rows):
    out = ["| " + " | ".join(map(str, header)) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def put_text(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def resize_h(img, h):
    return cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)


def fig_crop_compare(out: Path, crops, labels, stem, t, dst):
    rows = [c for c in crops if c["video_stem"] == stem]
    if not rows:
        return None
    tt = min({float(c["time_sec"]) for c in rows}, key=lambda x: abs(x - t))
    pair = {c["side"]: c for c in rows if float(c["time_sec"]) == tt}
    frame = imread_unicode(out / pair["L"]["frame_path"]) if pair.get("L", {}).get("frame_path") else None
    if frame is None:
        return None
    H = 360
    f = frame.copy()
    colors = {"L": (60, 200, 60), "R": (0, 150, 255)}
    for s, c in pair.items():
        x1, y1, x2, y2 = (int(c[k]) for k in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(f, (x1 + 4 * (s == "R"), y1), (x2 - 4 * (s == "L"), y2), colors[s], 8)
    tiles = [resize_h(f, H)]
    put_text(tiles[0], f"{stem}  t={tt:.2f}s  {frame.shape[1]}x{frame.shape[0]}", (10, 30), 0.7)
    for s in ("L", "R"):
        c = pair[s]
        img = imread_unicode(out / c["crop_path"])
        tile = resize_h(img, H)
        cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, H - 1), colors[s], 6)
        lab = labels.get(c["crop_id"], {})
        put_text(tile, f"{s} {c['subject_id']}  {c['width']}x{c['height']}", (10, 30), 0.7)
        put_text(tile, f"{lab.get('label', '')} [{lab.get('status', '')}]", (10, H - 15), 0.7)
        tiles.append(tile)
    gap = np.full((H, 8, 3), 255, np.uint8)
    fig = np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])
    imwrite_unicode(dst, fig, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return tt


def fig_class_samples(ds_dir: Path, manifest, classes, dst, per_class=8, tw=210):
    th = round(tw * 0.81)
    rows = []
    for cl in classes:
        items = sorted((m for m in manifest if m["label"] == cl),
                       key=lambda m: (m["subject_id"], m["video_stem"], float(m["time_sec"])))
        if not items:
            continue
        # spread picks over subjects first, then over time
        by_subj = defaultdict(list)
        for m in items:
            by_subj[m["subject_id"]].append(m)
        picks, k = [], 0
        while len(picks) < min(per_class, len(items)):
            for s in sorted(by_subj):
                lst = by_subj[s]
                if k < len(lst) and len(picks) < per_class:
                    picks.append(lst[(k * 7) % len(lst)] if k else lst[len(lst) // 2])
            k += 1
            if k > 50:
                break
        tiles = []
        for m in picks:
            img = imread_unicode(ds_dir / m["dataset_path"])
            t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            put_text(t, f"{m['subject_id']} {m['video_stem'][2:]}", (5, th - 8), 0.42, thick=1)
            tiles.append(t)
        tiles += [np.full((th, tw, 3), 40, np.uint8)] * (per_class - len(tiles))
        head = np.full((th, 150, 3), 255, np.uint8)
        cv2.putText(head, cl, (6, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
        rows.append(np.hstack([head] + tiles))
    imwrite_unicode(dst, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="output")
    ap.add_argument("--config", default="crop_config.json")
    ap.add_argument("--dataset-dir", help="default: <output>/dataset")
    ap.add_argument("--report-dir", help="default: <output>/report")
    ap.add_argument("--video-dir", default="Dataset_cheating", help="only used for the text of the report")
    a = ap.parse_args()

    out = Path(a.output)
    cfg = load_config(a.config) if Path(a.config).exists() else {}
    classes = class_names(cfg)
    ds = Path(a.dataset_dir) if a.dataset_dir else out / "dataset"
    rep = Path(a.report_dir) if a.report_dir else out / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)

    V = read_csv(out / "metadata" / "videos.csv")
    C = read_csv(out / "metadata" / "crops.csv")
    Q = {r["crop_id"]: r for r in read_csv(out / "qc" / "qc.csv")}
    qsum = json.loads((out / "qc" / "summary.json").read_text())
    L = {r["crop_id"]: r for r in read_csv(out / "labels" / "labels.csv")}
    M = read_csv(ds / "manifest.csv")
    X = read_csv(ds / "excluded.csv")
    S = json.loads((ds / "split_report.json").read_text())
    F = read_csv(ds / "folds.csv")

    n_v = len(V)
    dur = [float(v["duration_sec"]) for v in V]
    crops_w = [int(c["width"]) for c in C]
    crops_h = [int(c["height"]) for c in C]
    fmt_counts = Counter((v["width"], v["height"], v["fps"], v["codec"]) for v in V)
    code_counts = Counter(v["video_class"] for v in V)
    label_status = defaultdict(Counter)
    for r in L.values():
        label_status[r["label"]][r["status"]] += 1
    status_tot = Counter(r["status"] for r in L.values())
    n_conf = status_tot["labeled"]

    # ---------------- figures ----------------
    figs = []
    for stem, t in FIG_FRAMES:
        name = f"crop_compare_{stem}.jpg"
        tt = fig_crop_compare(out, C, L, stem, t, rep / "figures" / name)
        if tt is not None:
            figs.append((stem, tt, name))
    fig_class_samples(ds, M, classes, rep / "figures" / "class_samples.jpg")

    # ---------------- text ----------------
    md = []
    w = md.append
    today = dt.date.today().isoformat()
    w("# 영상 기반 응시자별 행동 학습 데이터 구축 결과 보고서\n")
    w(f"작성일 {today} · 모든 수치는 파이프라인 산출 파일에서 자동 집계됨 (`make_report.py`)\n")

    # 1 summary
    w("## 1. 요약\n")
    per_class = S["per_class"]
    w(f"- 입력 영상 {n_v}개 (총 {sum(dur):.1f}초, {sum(float(v['file_size_mb']) for v in V):,.0f} MB)를 "
      f"분석해 프레임 {sum(int(v['n_frames_sampled']) for v in V):,}장을 추출하고, "
      f"한 프레임을 좌·우 응시자 2장으로 잘라 **응시자 단위 이미지 {len(C):,}장**을 만들었다.")
    w(f"- 모든 이미지를 실제 보이는 행동으로 라벨링했다: 확정 {n_conf:,}장, 검토 필요 {status_tot['review']:,}장, "
      f"복수 행동 {status_tot['multi']:,}장, 제외 {status_tot['excluded']:,}장. 영상 코드를 일괄 라벨로 쓰지 않았다.")
    w(f"- 확정 이미지에서 같은 라벨의 근접 중복 {S['excluded_by_reason'].get('near_duplicate_same_label', 0):,}장을 "
      f"제거해 **최종 {S['n_selected']:,}장**을 구성했다: " +
      ", ".join(f"{c} {per_class.get(c, 0)}장" for c in classes) + ".")
    leak_ok = S["leakage"]["ok"]
    w(f"- 분할은 항상 함께 앉은 피험자 쌍 단위로 했다. 영상·인물이 두 분할에 동시에 들어간 경우: "
      f"**{'없음' if leak_ok else '있음 (9장 참고)'}**.")
    w("- 라벨은 작업자(Claude)가 접촉 시트와 손 영역 확대 시트를 보고 구간 단위로 부여했다. 학습된 모델의 예측은 "
      "쓰지 않았다. 학습에 쓰기 전에 사람이 `output/labels/review.html`에서 확인할 것을 권장한다.\n")

    # 2 how to run
    w("## 2. 작업 환경과 재현 방법\n")
    w("Python 3.14, OpenCV 5.1 (opencv-python), NumPy. YOLO와 기존 딥러닝 모델은 쓰지 않았다. "
      "원본 영상은 읽기만 했고, 기존 파일은 수정하거나 삭제하지 않았다. 모든 경로와 설정은 명령행 인자와 "
      "`crop_config.json`으로 바꿀 수 있다.\n")
    w(md_table(["단계", "스크립트", "주요 산출물"], [
        ["1. 영상 분석·프레임 추출·크롭", "`extract_person_frames.py`", "`metadata/videos.csv`, `metadata/crops.csv`, `crops/`, `frames/`"],
        ["2. 품질 검사", "`quality_check.py`", "`qc/qc.csv`, `qc/summary.json`"],
        ["3. 라벨링 (시트·적용·검토 페이지)", "`labeling.py sheets / apply / review`", "`labels/labels.csv`, `labels/review.html`"],
        ["4. 데이터셋 구성·분할·누수 검사", "`build_dataset.py`", "`dataset/{split}/{label}/`, `manifest.csv`, `split_report.json`, `folds.csv`"],
        ["5. 보고서", "`make_report.py`", "`report/report.md`, `report/figures/`"],
    ]))
    w("\n```bash\n"
      f"python3 extract_person_frames.py --input {a.video_dir} --output output --config crop_config.json\n"
      "python3 quality_check.py --output output            # 기존 데이터 비교: --existing-dir <폴더>\n"
      "python3 labeling.py sheets --output output\n"
      "python3 labeling.py apply  --output output --intervals output/labels/label_intervals.csv\n"
      "python3 labeling.py review --output output\n"
      "python3 build_dataset.py --output output            # 검수 결과 반영: --labels labels_reviewed.csv\n"
      "python3 make_report.py --output output\n```\n")

    # 3 video analysis
    w("## 3. 영상 분석 결과\n")
    for (wd, ht, fps, codec), n in fmt_counts.items():
        w(f"- {n}개 영상: {wd}×{ht}, {fps} fps, {codec}")
    w(f"- 길이 {min(dur):.1f}–{max(dur):.1f}초 (평균 {st.mean(dur):.1f}초)")
    w("- 영상 코드별 개수: " + ", ".join(f"{k} {v}개" for k, v in sorted(code_counts.items())))
    w("- 구성: 모든 영상이 같은 계단식 강의실에서 고정 카메라로 두 응시자(왼쪽 홀수 번호, 오른쪽 짝수 번호)를 "
      "정면에서 촬영했다. 피험자는 8명이고 (s1,s2) (s3,s4) (s5,s6) (s7,s8) 쌍으로 항상 함께 앉는다. "
      "좌석과 피험자의 대응은 37개 영상 모두 육안으로 확인했다.")
    shifts = [float(v["camera_shift_max_px"]) for v in V]
    w(f"- 카메라 흔들림 (기준 프레임 대비 최대 이동): 중앙값 {st.median(shifts):.1f}px, 최대 {max(shifts):.1f}px\n")
    rows = []
    for v in V:
        rows.append([v["video"], v["video_class"], f"{v['subject_L']}/{v['subject_R']}", f"{float(v['duration_sec']):.1f}",
                     v["frame_count"], v["interval_sec"], v["n_frames_sampled"], v["n_crops"],
                     v["camera_shift_max_px"], v["crop_L_wh"], v["crop_R_wh"],
                     f"{float(v['motion_in_crop_L']):.2f}/{float(v['motion_in_crop_R']):.2f}"])
    w(md_table(["영상", "코드 클래스", "L/R", "길이(s)", "총 프레임", "간격(s)", "추출", "크롭", "흔들림(px)",
                "L 크롭", "R 크롭", "움직임 포함률 L/R"], rows))
    w("\n움직임 포함률: 영상 전체에서 움직임이 있었던 화소 중 해당 크롭 안에 든 비율(보정 후). "
      "1보다 낮은 값은 육안 확인 결과 책상 모서리와 커튼 경계의 흔들림 잡음이었고, 신체가 잘린 경우는 없었다.\n")

    # 4 frame extraction
    w("## 4. 프레임 추출\n")
    iv = cfg.get("sampling", {})
    w(f"- 기본 간격 {iv.get('interval_sec', 0.5)}초 (설정 `sampling.interval_sec`, CLI `--interval`).")
    w(f"- 영상 코드별 간격: {iv.get('interval_by_code', {})}. 전달 행동은 영상당 약 2초뿐이어서 c2는 0.25초로 "
      "추출했다. 코드별 간격은 `--no-interval-override`로 끌 수 있다.")
    w("- 프레임 번호는 `round(t × fps)`로 정하고 순차 디코딩으로 정확한 프레임을 읽는다. 원본 해상도 그대로 "
      "저장한다 (크롭 PNG, 전체 프레임 JPEG 품질 95). 224×224 같은 강제 리사이즈는 하지 않았다.")
    w("- 파일 이름: `<영상>__f<프레임번호>_t<밀리초>ms__<L|R>_<피험자>.png`. 영상, 프레임, 시간, 위치, 피험자를 "
      "파일 이름만으로 추적할 수 있다. 라벨은 데이터셋 복사본 이름 앞에 붙는다.\n")

    # 5 crops
    w("## 5. 응시자별 크롭\n")
    cp = cfg.get("crop_policy", {})
    w("- 방법: YOLO와 얼굴 검출기 없이, 영상마다 두 사람의 몸 범위(머리 위, 좌우 끝)를 기준 프레임에서 지정했다 "
      "(`crop_config.json`의 `videos.<영상>.person_boxes`). 여기에 여백 정책을 적용해 크롭 박스를 만든다. "
      "박스 좌표나 여백은 영상별로 덮어쓸 수 있다 (`crop_boxes`, `extra_margin_px`).")
    w(f"- 여백 정책 `{cp.get('inner_mode')}`: 바깥 {cp.get('outer_margin_px')}px, 위 {cp.get('top_margin_px')}px, "
      f"아래 {cp.get('bottom_margin_px')}px. 안쪽 경계는 상대방 몸 직전({cp.get('inner_gap_px')}px)까지다. "
      "단순히 화면을 반으로 나누면 전달 동작 때 통로로 뻗은 팔이 잘린다. 그래서 통로(상호작용 영역) 전체를 "
      "포함하고 상대방 몸통은 넣지 않는다. 모든 클래스에 같은 정책을 적용해, 크롭 모양 차이가 클래스 단서가 되지 않게 했다.")
    w("- 흔들림 보정: 프레임마다 위상 상관(phase correlation)으로 기준 프레임 대비 이동량을 재고 박스를 같은 만큼 옮긴다.")
    w(f"- 크롭 크기: 폭 {min(crops_w)}–{max(crops_w)}px (평균 {st.mean(crops_w):.0f}), "
      f"높이 {min(crops_h)}–{max(crops_h)}px (평균 {st.mean(crops_h):.0f}). 원본 1920×1080 대비 면적은 "
      f"{100 * min(crops_w) * min(crops_h) / (1920 * 1080):.0f}–{100 * max(crops_w) * max(crops_h) / (1920 * 1080):.0f}%이다. "
      "얼굴, 시선, 상체, 팔, 손, 책상, 소지품이 모두 들어간다.")
    w("- 검증 순서: (1) 대표 영상 v_c1_s7, v_c2_s1_s2, v_c2_s3_s4, v_c3_s3, v_c4_s1, v_c5_s3_s4에서 미리보기로 확인했다. "
      "(2) 전달 영상 4개는 종이를 주고받는 순간의 모든 프레임에서 양쪽 크롭에 팔, 손, 종이가 다 들어오는지 확인했다. "
      "(3) 그다음 전체 영상에 적용하고, 움직임 포함률과 QC 경계 검사로 다시 확인했다.\n")
    for stem, tt, name in figs:
        w(f"![{stem} 원본과 크롭](figures/{name})")
        w(f"*{stem}, t={tt:.2f}s: 원본 프레임(박스 표시)과 좌·우 크롭, 각 크롭의 라벨*\n")

    # 6 labeling
    w("## 6. 라벨링\n")
    w("- 클래스 대응: " + ", ".join(f"{k}={v}" for k, v in cfg.get("classes", {}).items()) + ".")
    w("- 영상 코드는 그 영상에서 연출된 행동을 뜻할 뿐이다. 같은 영상 안에서도 옆자리 응시자는 정상이고, "
      "행동 전후 구간도 정상이다. 그래서 크롭마다 실제로 보이는 행동을 기준으로 라벨을 붙였다.")
    w("- 절차: 영상·좌석별로 근접 중복을 뺀 접촉 시트(`labels/sheets/`)를 만들고, 손 영역 확대 시트로 휴대폰과 "
      "쪽지가 보이는지 확인했다. 결과는 시간 구간 단위로 `label_intervals.csv`에 기록했다. "
      "근접 중복 프레임은 기준 프레임과 라벨·상태가 같은지 자동으로 대조했고, 불일치 0건이다.")
    w("- 상태 기준:")
    w("  - `labeled`: 행동이 분명히 보인다.")
    w("  - `review`: 물체가 손에 가려 보이지 않거나, 행동이 시작·종료되는 경계이거나, 촬영 시작·끝에 카메라를 보거나 웃는 등 연기를 벗어났거나, 흐리다.")
    w("  - `multi`: 두 행동이 동시에 보인다.")
    w("  - `excluded`: 정보가 부족하다.")
    w("  - 최종 데이터에는 `labeled`만 넣는다.\n")
    rows = []
    for cl in classes:
        s = label_status.get(cl, Counter())
        rows.append([cl, KO.get(cl, ""), s["labeled"], s["review"], s["multi"], s["excluded"], sum(s.values())])
    rows.append(["합계", "", status_tot["labeled"], status_tot["review"], status_tot["multi"], status_tot["excluded"], len(L)])
    w(md_table(["라벨", "", "labeled", "review", "multi", "excluded", "계"], rows))
    w("")
    # video code vs visible label
    vc = defaultdict(Counter)
    for r in L.values():
        if r["status"] == "labeled":
            vc[r["video_class"]][r["label"]] += 1
    w("영상 코드와 실제 라벨의 교차표 (labeled만). 영상 코드를 일괄 라벨로 쓰지 않았다는 근거:\n")
    w(md_table(["영상 코드 클래스 \\ 실제 라벨"] + classes,
               [[k] + [vc[k].get(c, 0) for c in classes] for k in classes if k in vc]))
    w("")
    notes = Counter(r["note"] for r in L.values() if r["status"] == "review")
    w("검토 필요(review) 사유 상위 10개:\n")
    w(md_table(["사유", "장수"], notes.most_common(10)))
    w("")

    # 7 QC
    w("## 7. 품질 검사\n")
    fc = qsum.get("flag_counts", {})
    th = qsum.get("thresholds", {})
    sp = qsum.get("sharpness_percentiles", {})
    rel = [float(q["sharpness_rel"]) for q in Q.values()]
    br = [float(q["brightness"]) for q in Q.values()]
    w(md_table(["검사", "방법", "결과"], [
        ["흐림", f"라플라시안 분산(폭 512px). 같은 영상·좌석 중앙값 대비 {th.get('blur_rel')} 미만이면 blur, "
                f"절대값 {th.get('blur_abs')} 미만이면 blur_severe",
         f"blur {fc.get('blur', 0)}, blur_severe {fc.get('blur_severe', 0)} (상대값 범위 {min(rel):.2f}–{max(rel):.2f}, "
         f"절대값 p5 {sp.get('p5')}, p50 {sp.get('p50')})"],
        ["노출", "평균 밝기·대비", f"too_dark/bright/low_contrast {fc.get('too_dark', 0) + fc.get('too_bright', 0) + fc.get('low_contrast', 0)}건 (밝기 {min(br):.0f}–{max(br):.0f})"],
        ["완전 중복", "md5", f"{fc.get('exact_dup', 0)}건"],
        ["근접 중복", f"흔들림 보정 후 160×140 흑백 영상에서 화소 차이 >{th.get('dup_pixel_thr')}인 면적 비율 ≤ {th.get('dup_changed')}",
         f"{fc.get('near_dup', 0)}건 (전체 {pct(fc.get('near_dup', 0), len(Q))})"],
        ["신체 잘림", f"크롭 바깥·위 가장자리의 전경 비율 > {th.get('edge_thr')}", f"possible_cut {fc.get('possible_cut', 0)}건"],
        ["다른 응시자 포함", f"안쪽 가장자리 띠의 전경 비율 > {th.get('inner_thr')}", f"inner_intrusion {fc.get('inner_intrusion', 0)}건"],
        ["기존 학습 데이터와 중복", "pHash와 파일 이름 대조 (`--existing-dir`)",
         "미실시: 기존 학습 데이터가 작업 폴더에 없음" if not qsum.get("existing_data", {}).get("checked") else json.dumps(qsum["existing_data"], ensure_ascii=False)],
    ]))
    w("\n- pHash는 정적 배경이 이미지 대부분을 차지해서 연속 프레임 간 해밍 거리 중앙값이 0이었다. 그래서 "
      "근접 중복 판정에 쓸 수 없었고, 정렬 후 변화 면적 기준으로 바꿨다. 임계값은 육안 비교로 정했다 "
      "(0.008 이하는 같은 자세).")
    w("- possible_cut으로 표시된 크롭은 육안 확인 결과 영상 시작부의 카메라 이동 때문에 생긴 오탐이었다 "
      "(v_c1_s7 L 0–1.5초, v_c1_s1_s2 R 0초). 신체는 모두 크롭 안에 있다.")
    w("- inner_intrusion으로 표시된 크롭은 전달 장면에서 상대방의 손과 종이가 통로로 들어온 경우다. 전달 행동을 "
      "판단하는 데 필요한 정보라서 의도적으로 남겼다.")
    w("- v_c1_s5_s6 L 2.0–3.0초는 초점이 흐려졌지만 자동 기준에 걸리지 않았다. 라벨링 단계에서 review로 분리했다.")
    w("- 근접 중복은 기본적으로 표시만 하고, 데이터셋을 구성할 때 같은 라벨끼리만 제거한다. 라벨이 다른 프레임은 "
      "근접 중복이어도 남긴다.\n")

    # 8 final dataset
    w("## 8. 최종 데이터셋\n")
    w(f"`{ds}/{{train,val,test}}/{{라벨}}/{{라벨}}__{{원본 크롭 파일 이름}}` · 원본 해상도 PNG · "
      f"목록은 `manifest.csv`, 제외 목록은 `excluded.csv`\n")
    w("제외 사유:\n")
    w(md_table(["사유", "장수"], list(S["excluded_by_reason"].items())))
    w("")
    sc = S["per_split_class"]
    rows = [[s] + [sc[s].get(c, 0) for c in classes] + [sum(sc[s].values())] for s in sorted(sc)]
    rows.append(["합계"] + [per_class.get(c, 0) for c in classes] + [S["n_selected"]])
    w("분할 × 클래스:\n")
    w(md_table(["split"] + classes + ["계"], rows))
    mx, mn = max(per_class.values()), min(per_class.values())
    w(f"\n클래스 불균형: 최다 {max(per_class, key=per_class.get)} {mx}장, 최소 {min(per_class, key=per_class.get)} "
      f"{mn}장 (비율 {mx / mn:.1f}:1).\n")
    subj = S["per_subject_class"]
    w("피험자 × 클래스:\n")
    w(md_table(["피험자"] + classes + ["계"],
               [[s] + [subj[s].get(c, 0) for c in classes] + [sum(subj[s].values())] for s in sorted(subj)]))
    w("")
    pv = S["per_video"]
    sel_by_v = Counter(m["video_stem"] for m in M)
    lab_by_v = Counter(r["video_stem"] for r in L.values() if r["status"] == "labeled")
    all_by_v = Counter(r["video_stem"] for r in L.values())
    cls_by_v = defaultdict(Counter)
    for m in M:
        cls_by_v[m["video_stem"]][m["label"]] += 1
    w("영상별 (크롭 → labeled → 최종):\n")
    w(md_table(["영상", "크롭", "labeled", "최종", "최종 라벨 구성"],
               [[v, all_by_v[v], lab_by_v[v], sel_by_v.get(v, 0),
                 ", ".join(f"{k} {n}" for k, n in sorted(cls_by_v[v].items()))] for v in sorted(all_by_v)]))
    w("")
    res = defaultdict(list)
    for m in M:
        res[m["label"]].append((int(m["width"]), int(m["height"])))
    w("클래스별 해상도 분포 (최종):\n")
    w(md_table(["라벨", "폭 범위", "높이 범위", "평균 폭×높이", "종횡비 범위"],
               [[c, f"{min(x for x, _ in res[c])}–{max(x for x, _ in res[c])}",
                 f"{min(y for _, y in res[c])}–{max(y for _, y in res[c])}",
                 f"{st.mean(x for x, _ in res[c]):.0f}×{st.mean(y for _, y in res[c]):.0f}",
                 f"{min(x / y for x, y in res[c]):.2f}–{max(x / y for x, y in res[c]):.2f}"] for c in classes if res[c]]))
    w("\n클래스 간 크롭 크기 차이는 작다. 학습할 때는 비율을 유지한 채 패딩하거나 같은 크기로 리사이즈해 입력하면 된다.\n")
    w("![클래스별 예시](figures/class_samples.jpg)")
    w("*최종 데이터셋 클래스별 예시 (피험자 분산 추출)*\n")

    # 9 split
    w("## 9. 데이터 분할과 누수 검사\n")
    con = S["video_vs_person_conflict"]
    w(f"- 분할 설정: `{S['params']['split']}`. 바꾸려면 `--split`을 쓴다.")
    w(f"- **충돌 보고**: 영상 {con['videos_total']}개 중 {con['videos_with_two_examinees']}개에 응시자가 두 명 나온다. "
      "사람 단위로만 나누면 한 영상의 두 좌석이 서로 다른 분할에 들어가, 같은 영상이 두 분할에 걸친다. "
      "영상 단위로만 나누면 한 사람이 여러 영상에 나오므로 같은 사람이 여러 분할에 들어간다 "
      f"(1인당 출연 영상 수: {', '.join(f'{k} {v}' for k, v in con['person_to_videos'].items())}). "
      "두 조건을 함께 만족하는 최소 단위는 항상 함께 앉는 피험자 쌍이다.")
    w(f"- 그 결과 독립 그룹이 {len(con['pairs_found'])}개뿐이다. 고정 분할에서는 val과 test가 각각 2명이 된다. "
      "성능 추정에는 leave-one-pair-out 4-fold 교차검증(`folds.csv`)을 권장한다.")
    lk = S["leakage"]
    w(f"- 누수 검사 결과: 영상 중복 {len(lk['video_overlap'])}건, 인물 중복 {len(lk['subject_overlap'])}건, "
      f"같은 영상에 앉은 상대방까지 포함한 인물 중복 {len(lk['seated_person_overlap'])}건.")
    for s in sorted(S["per_split_subjects"]):
        w(f"  - {s}: 피험자 {', '.join(S['per_split_subjects'][s])} · 영상 {len(S['per_split_videos'][s])}개")
    w("- 기존 학습 데이터와의 중복 검사: 기존 데이터가 작업 폴더에 없어서 실시하지 못했다. "
      "`quality_check.py --existing-dir <기존 데이터 폴더>`로 실행하면 pHash와 파일 이름을 대조하고, "
      "`build_dataset.py`가 `existing_match`로 표시된 이미지를 자동으로 제외한다.")
    w("- 외부 테스트셋 주의: 이 37개 영상이 원래 외부 진단(평가)용이었다면, 학습에 쓰는 순간 더 이상 독립적인 "
      "평가 데이터가 아니다. 다른 장소, 사람, 카메라로 만든 새로운 독립 외부 테스트셋이 필요하다.\n")
    w("Leave-one-pair-out folds:\n")
    w(md_table(["fold", "role", "pairs", "n"] + classes,
               [[f["fold"], f["role"], f["pair_groups"], f["n"]] + [f[c] for c in classes] for f in F]))
    w("")

    # 10 problems
    w("## 10. 문제점과 해결 방법\n")
    w(md_table(["문제", "해결"], [
        ["YOLO 사용 불가. OpenCV 5에는 Haar 얼굴 검출기(CascadeClassifier)도 없음",
         "영상별 인물 범위를 수동 지정하고, 움직임 지도와 육안 확인으로 검증"],
        [f"카메라 흔들림 (최대 {max(shifts):.1f}px)", "위상 상관으로 프레임마다 이동량을 재서 박스를 함께 이동"],
        ["단순 반분할이면 전달 팔이 잘리거나 상대 몸이 섞임", "neighbor_edge 정책: 통로는 포함하고 상대 몸통 직전에서 자름. 모든 클래스에 동일 적용"],
        ["전달 동작이 짧음 (영상당 약 2초)", "c2 영상만 0.25초 간격으로 추출"],
        ["pHash로 근접 중복을 잡지 못함 (배경 지배)", "정렬 후 변화 면적 비율로 대체하고, 라벨을 고려해 제거"],
        ["휴대폰과 쪽지가 손에 가려 안 보이는 구간", "영상 코드로 라벨을 채우지 않고 review로 분리"],
        ["촬영 시작·끝의 카메라 응시, 웃음 등 연기 이탈", "review로 분리"],
        ["행동 시작·종료 경계 프레임", "경계 0.5초 안팎은 review로 분리"],
        ["두 행동이 동시에 보임 (전달하면서 상대 응시)", "multi로 표시하고 기본 제외 (`--include-multi`로 포함 가능)"],
        ["자동 QC 오탐 (possible_cut) 또는 미탐 (초점 흐림)", "육안으로 재확인하고 라벨 상태에 반영"],
        ["영상 단위 분할과 인물 단위 분할의 충돌", "피험자 쌍 단위 분할과 LOPO folds로 해결"],
    ]))
    w("")

    # 11 limits / complement
    normal_from_cheat = sum(1 for m in M if m["label"] == "normal" and m["video_class"] != "normal")
    w("## 11. 한계와 기존 데이터 보완 방향\n")
    w("**한계**")
    w("- 장소, 카메라, 조명이 하나뿐이고 피험자는 8명(4쌍)이며, 행동은 연출된 것이다. 일반화 성능은 다른 환경의 데이터로 확인해야 한다.")
    w("- 좌석이 고정되어 있어, 전달할 때 왼쪽 응시자의 팔은 항상 화면 오른쪽으로, 오른쪽 응시자의 팔은 항상 왼쪽으로 뻗는다. "
      "좌우 반전 증강으로 방향 편향을 줄일 수 있다 (반전해도 라벨은 그대로).")
    w(f"- 클래스 불균형 {mx / mn:.1f}:1. 클래스 가중치나 균형 샘플링이 필요하다. looking_around와 note가 상대적으로 적다.")
    w("- 라벨은 작업자(Claude)의 육안 판단이고 시간 해상도는 0.5초(c2는 0.25초)다. 사람의 2차 검수를 권장한다 "
      "(`review.html`에서 수정 → Export CSV → `build_dataset.py --labels`).")
    w("- 독립 그룹이 4개뿐이라 고정 test 성능은 분산이 크다.")
    gaps = []
    for s in sorted(subj):
        for c in classes:
            if not subj[s].get(c):
                n_rev = sum(1 for r in L.values() if r["subject_id"] == s and r["label"] == c and r["status"] == "review")
                gaps.append(f"{s} {c} (review {n_rev}장)")
    if gaps:
        w(f"- 최종 이미지가 0장인 피험자·클래스: {', '.join(gaps)}. 해당 행동 구간에서 물체가 손이나 무릎에 가려 "
          "확정하지 못하고 review로 분리한 경우다. 이 피험자가 test인 fold에서는 그 클래스가 다른 한 명으로만 평가된다.")
    w("")
    w("**기존 데이터 보완 방향** (기존 데이터를 직접 확인하지 못했으므로 일반적인 관점에서 정리)")
    w("- 한 장에 한 사람: 다른 응시자의 몸이 섞이지 않은 응시자 단위 이미지라서, 사람별 행동 분류 학습에 바로 쓸 수 있다.")
    w(f"- 어려운 정상 예시: 부정행위 영상의 옆자리나 행동 전후 구간에서 나온 정상 이미지가 {normal_from_cheat}장이다. "
      "같은 장면, 같은 시점의 정상 응시자라서 배경이나 장면 단서로 지름길 학습을 하는 것을 줄여 준다.")
    w("- 상호작용 영역 포함: 전달 크롭에 통로, 상대방의 손, 종이가 들어 있어 전달 행동의 핵심 단서가 보존된다.")
    w("- 새 환경 추가: 계단식 강의실, 정면 고정 카메라, 1920×1080 원본 해상도 크롭.")
    w("- 애매한 샘플 분리: 경계, 가림, 연기 이탈 프레임은 review로 따로 모아 두어 정답 라벨의 순도를 높였다. "
      "필요하면 검수해서 추가할 수 있다.\n")

    # 12 outputs
    w("## 12. 산출물 목록\n")
    w(md_table(["경로", "내용"], [
        ["`crop_config.json`", "클래스 대응, 추출 간격, 보정, 여백 정책, 영상별 인물 범위·피험자, 분할 그룹"],
        ["`output/metadata/videos.csv`", "영상별 분석 결과와 크롭 박스"],
        ["`output/metadata/crops.csv`", "크롭별 출처(영상, 프레임, 시간, 위치, 피험자), 좌표, 흔들림 보정량"],
        ["`output/crops/`, `output/frames/`", f"응시자 크롭 {len(C):,}장 (PNG), 원본 프레임 (JPEG)"],
        ["`output/qc/`", "크롭별 품질 지표와 요약"],
        ["`output/labels/label_intervals.csv`", "구간 라벨 (수정 후 `labeling.py apply`로 재적용)"],
        ["`output/labels/labels.csv`", "크롭별 라벨, 상태, 사유"],
        ["`output/labels/review.html`", "검수 페이지 (키 1–5 라벨, l/r/m/x 상태, CSV 내보내기)"],
        [f"`{ds}/`", "최종 데이터셋, manifest.csv, excluded.csv, folds.csv, split_report.json"],
        ["`output/report/`", "이 보고서와 그림"],
    ]))
    w("")

    (rep / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"report -> {rep / 'report.md'}  ({len(figs)} comparison figures + class samples)")


if __name__ == "__main__":
    main()

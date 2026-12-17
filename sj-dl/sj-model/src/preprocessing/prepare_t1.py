"""T1 학습용 추가 촬영본 (sj-data/추가 촬영본, 2026-12-14 촬영·사용자 제공) 준비. 원본은 읽기만 하고 결과는 sj-data/t1_train/ 에 저장.

    ../.venv/bin/python src/preprocessing/prepare_t1.py detect    # 2 fps 사람 검출 → sj-data/t1_train/det_<video>.json (자리 위치 추정용)
    ../.venv/bin/python src/preprocessing/prepare_t1.py build [v2] # segments.csv(직접 보고 확정한 구간) → 사람 크롭 + sj-data/v3_cache/t1_index.csv

라벨 규칙 (notes.md 9절): 큐카드 시각은 실제 연기와 어긋나므로 쓰지 않고, 영상에서 확인한 구간만 4개 경고 행동으로 표시.
5개 클래스에 없는 부정 연기(귀·옷·손 책상 아래·몸 기울기·자리비움)와 불명확 구간은 exclude(학습 제외). 나머지는 normal.
0_기준자세1.mp4 는 6_자유정상행동.mp4 와 같은 촬영분(약 34.7초 어긋남)이라 사용하지 않는다.
"""
import glob
import json
import os
import sys

import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
os.chdir(ROOT)
SRC = "sj-data/추가 촬영본"
OUT = "sj-data/t1_train"
VIDEOS = {"r0a": "0_기준자세1.mp4", "r0b": "0_기준자세2.mp4", "r1": "1_정상부정행동.mp4", "r2": "2_정상부정행동.mp4",
          "r3": "3_정상부정행동.mp4", "r6": "6_자유정상행동.mp4"}


def frames(path, fps_out):
    """(frame_idx, t, BGR) 를 fps_out 간격으로 순차 디코딩."""
    c = cv2.VideoCapture(R(path))
    fps = c.get(cv2.CAP_PROP_FPS)
    step, i, nxt = fps / fps_out, 0, 0.0
    while True:
        ok = c.grab()
        if not ok:
            break
        if i >= round(nxt):
            ok, im = c.retrieve()
            if ok:
                yield i, i / fps, im
            nxt += step
        i += 1
    c.release()


def detect():
    from common_v3 import PersonDetector
    det = PersonDetector()
    for k, v in VIDEOS.items():
        o = f"{OUT}/det_{k}.json"
        if os.path.exists(R(o)):
            continue
        rows = []
        for i, t, im in frames(f"{SRC}/{v}", 2.0):
            pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            rows.append(dict(frame=i, t=round(t, 3), boxes=[b[:4] for b in det.boxes(pil)]))
        json.dump(rows, open(R(o), "w"))
        print(k, len(rows), flush=True)


# 라운드별 자리(FL 앞왼쪽 · BL 뒤왼쪽 · BR 뒤오른쪽 · FR 앞오른쪽) → 인물 (옷 색으로 확인: A 검정 · B 하늘색 후드 · C 회색 맨투맨 · D 빨간 점퍼)
WHO = dict(r0b=dict(FL="B", BL="C", BR="D", FR="A"), r1=dict(FL="B", BL="C", BR="D", FR="A"), r6=dict(FL="B", BL="C", BR="D", FR="A"),
           r2=dict(FL="C", BL="B", BR="A", FR="D"), r3=dict(FL="A", BL="D", BR="B", FR="C"))
ANCHOR = dict(FL=(800, 830), BL=(890, 680), BR=(1300, 660), FR=(1440, 810))   # 사람 박스 중심 대략값 (1920x1080)
ROUND_END = 238.0      # 대본 라운드: 4:00 종료 직전까지만 사용
NORMAL_STEP = 2.0      # 정상 프레임 간격(초)
ALERT_FPS = 5.0
CLASSES = ("note", "passing", "looking_around", "phone_use")


VER = ""   # "" = 최초 라벨(segments.csv → t1), "v2" = 사용자 정답으로 고친 라벨(segments_v2.csv → t1v2)


def read_segments():
    import csv
    with open(R(f"{OUT}/segments{'_' + VER if VER else ''}.csv"), encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def label_at(segs, vid, person, t):
    """→ (label, confidence, seg) 또는 None(제외). 경고 구간이 exclude 보다 우선, 경고 구간 앞뒤 0.4초는 제외."""
    ex = False
    for s in segs:
        if s["video"] != vid or s["person"] != person:
            continue
        a, b = float(s["start_s"]), float(s["end_s"])
        if s["label"] in CLASSES:
            if a <= t <= b:
                return s["label"], s["confidence"], s
            if a - 0.4 <= t <= b + 0.4:
                ex = True
        elif s["label"] == "exclude" and a <= t <= b:
            ex = True
    return None if ex else ("normal", "high", None)


def seat_stats(vid, det):
    """영상에서 고르게 뽑은 24프레임의 검출 결과로 자리별 박스 중심·높이 중앙값을 구한다."""
    import numpy as np
    c = cv2.VideoCapture(R(f"{SRC}/{VIDEOS[vid]}"))
    dur = c.get(cv2.CAP_PROP_FRAME_COUNT) / c.get(cv2.CAP_PROP_FPS)
    acc = {s: [] for s in ANCHOR}
    for t in np.linspace(3, min(dur, 235) - 3, 24):
        c.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        ok, im = c.read()
        if not ok:
            continue
        for b in det.boxes(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            s = min(ANCHOR, key=lambda k: (ANCHOR[k][0] - cx) ** 2 + (ANCHOR[k][1] - cy) ** 2)
            if (ANCHOR[s][0] - cx) ** 2 + (ANCHOR[s][1] - cy) ** 2 < 150 ** 2:
                acc[s].append((cx, cy, b[3] - b[1], b[2] - b[0]))
    c.release()
    return {s: tuple(float(x) for x in np.median(np.array(v), 0)) for s, v in acc.items()}


def build():
    import csv
    from common_v3 import PersonDetector
    from prepare_v3 import save_crop
    det = PersonDetector()
    segs = read_segments()
    NAME = "t1" + VER
    assert not os.path.exists(R(f"sj-data/v3_cache/{NAME}_index.csv")), "이미 있음 (덮어쓰지 않음)"
    rows, n = [], 0
    for vid, who in WHO.items():
        st = seat_stats(vid, det)
        print(vid, {k: [round(x) for x in v] for k, v in st.items()}, flush=True)
        os.makedirs(R(f"sj-data/v3_cache/{NAME}/{vid}"), exist_ok=True)
        for i, t, im in frames(f"{SRC}/{VIDEOS[vid]}", ALERT_FPS):
            late = vid in ("r1", "r2", "r3") and t > ROUND_END   # 라운드 종료 뒤: 사용자가 정상이라고 적어 준 구간(label=normal)만 사용
            if t < 1.0:
                continue
            on_grid = abs(t / NORMAL_STEP - round(t / NORMAL_STEP)) < 0.5 / (ALERT_FPS * NORMAL_STEP) + 1e-6
            want = {}
            for seat, person in who.items():
                if late and not any(x["video"] == vid and x["person"] == person and x["label"] == "normal"
                                    and float(x["start_s"]) <= t <= float(x["end_s"]) for x in segs):
                    continue
                lab = label_at(segs, vid, person, t)
                if lab is None or (lab[0] == "normal" and not on_grid):
                    continue
                if lab[2] is not None and lab[2]["label"] == "note" and float(lab[2]["end_s"]) - float(lab[2]["start_s"]) > 15 and i % 12:
                    continue      # 한 사람의 긴 구간(28초)이 쪽지 클래스를 지배하지 않게 2.5 fps 로 솎음
                want[seat] = (person, lab)
            if not want:
                continue
            pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            boxes = det.boxes(pil)
            for seat, (person, lab) in want.items():
                cx0, cy0, h0, w0 = st[seat]
                cand = [b for b in boxes if abs((b[0] + b[2]) / 2 - cx0) < 130 and abs((b[1] + b[3]) / 2 - cy0) < 110
                        and 0.6 * h0 < b[3] - b[1] < 1.5 * h0]
                if not cand:
                    continue
                b = min(cand, key=lambda b: ((b[0] + b[2]) / 2 - cx0) ** 2 + ((b[1] + b[3]) / 2 - cy0) ** 2)
                f = f"sj-data/v3_cache/{NAME}/{vid}/{vid}_{person}_f{i:05d}.jpg"
                rb = save_crop(pil, b[:4], f)
                rows.append(dict(path=f, label=lab[0], student_id=person, confidence=lab[1], video=vid, seat=seat, frame=i, time_s=round(t, 2),
                                 x0=rb[0], y0=rb[1], x1=rb[2], y1=rb[3], box_h=b[3] - b[1], cue=lab[2]["cue"] if lab[2] else ""))
            n += 1
        print(vid, "frames", n, "crops", len(rows), flush=True)
    with open(R(f"sj-data/v3_cache/{NAME}_index.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(Counter((r["video"], r["label"]) for r in rows))
    print(Counter((r["student_id"], r["label"]) for r in rows))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        VER = sys.argv[2]
    {"detect": detect, "build": build}[sys.argv[1]]()

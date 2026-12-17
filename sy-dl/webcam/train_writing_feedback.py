"""검토한 영상 구간으로 필기 모델을 학습하고, 제외한 영상·구간에서 비교한다."""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from camera_recorder import OUTPUTS
from review_labels import Correction, read_corrections
from wrist_test import BodyPose, PeopleTracker, WritingPose, predict_frame
from wrist_motion import WINDOW_SEC
from writing_feedback import FeedbackModel, WritingFeatures


RESULTS = Path(__file__).resolve().parents[1] / "sy-model" / "results"
SAMPLE_FPS = 8.0  # 검토 도구의 기본 프레임 시간과 추적 번호를 재현한다.


@dataclass
class Sample:
    interval: int
    label: Correction
    time: float
    baseline: int | None
    features: tuple[np.ndarray, float] | None


def match_indices(labels, boxes, states, frame_shape):
    height, width = frame_shape[:2]
    ids = {ident: i for i, (ident, _) in enumerate(states)}
    indices = []
    for _, label in labels:
        target = label.target
        # 검토 도구로 얻은 추적 번호를 우선한다. 좌표만 있는 행은 지정한 자리를 사용한다.
        if target.track_id in ids:
            indices.append(ids[target.track_id])
            continue
        x, y = target.x * width, target.y * height
        matches = [i for i, (l, t, r, b) in enumerate(boxes) if l <= x < r and t <= y < b]
        indices.append(matches[0] if len(matches) == 1 else None)
    used = Counter(indices)
    return [idx if used[idx] == 1 else None for idx in indices]


def collect_video(path, labels, body, head):
    capture = cv2.VideoCapture(str(path))
    records = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"영상을 읽을 수 없습니다: {path}")
        sample_fps = min(fps, SAMPLE_FPS)
        end = max(label.end for _, label in labels)
        tracker, extractor = PeopleTracker(), WritingFeatures()
        frame_no = sample_no = 0
        while frame_no / fps < end:
            ok, frame = capture.read()
            if not ok:
                break
            index = frame_no
            frame_no += 1
            if index < round(sample_no * fps / sample_fps):
                continue
            sample_no += 1
            now = index / fps
            boxes, points, scores, states = predict_frame(frame, body, tracker, now, head)
            features = extractor.update(states, points, scores, now)
            active = [(interval, label) for interval, label in labels if label.start <= now < label.end]
            for (interval, label), match in zip(active, match_indices(active, boxes, states, frame.shape)):
                baseline, sample = (None, None) if match is None else (states[match][1], features[match])
                records.append(Sample(interval, label, now, baseline, sample))
        if frame_no / fps + 1e-6 < end:
            raise ValueError(f"영상 길이 밖에 표시한 정답이 있습니다: {path}")
        if {record.interval for record in records} != {interval for interval, _ in labels}:
            raise ValueError(f"샘플을 얻지 못한 정답 구간이 있습니다: {path}")
    finally:
        capture.release()
    return records


def fit(samples):
    usable = [s for s in samples if s.features is not None]
    y = np.array([s.label.expected for s in usable])
    if set(y) != {0, 1}:
        raise ValueError("학습 영상에 판정 가능한 필기·비필기 구간이 모두 필요합니다.")
    x = np.array([s.features[0] for s in usable])
    sizes = Counter(s.interval for s in usable)
    weights = np.array([1 / sizes[s.interval] for s in usable])
    # 한 구간의 프레임이 많아도, 구간 하나로서의 가중치를 유지한다.
    for label in (0, 1):
        mask = y == label
        weights[mask] *= len(weights) / (2 * weights[mask].sum())
    scaler = StandardScaler().fit(x, sample_weight=weights)
    estimator = LogisticRegression(alpha=1.0).fit(scaler.transform(x), y, sample_weight=weights)
    coefs = estimator.coef_[0] / scaler.scale_
    return FeedbackModel(coefs, estimator.intercept_[0] - scaler.mean_ @ coefs)


def validate(samples):
    by_interval = defaultdict(list)
    by_video = {}
    rows = []
    for sample in samples:
        by_interval[sample.interval].append(sample)
    for interval, test in by_interval.items():
        label = test[0].label
        if label.video not in by_video:
            other_video = [s for s in samples if s.label.video != label.video]
            can_fit = {s.label.expected for s in other_video if s.features is not None} == {0, 1}
            by_video[label.video] = fit(other_video) if can_fit else None
        model = by_video[label.video]
        if model is None:
            # 같은 영상에서는 평가 구간 앞뒤 한 관찰 창도 제외한다.
            train = [s for s in samples if s.interval != interval and (
                s.label.video != label.video
                or s.time < label.start - WINDOW_SEC or s.time >= label.end + WINDOW_SEC
            )]
            model = fit(train)
            method = "held_out_interval"
        else:
            method = "held_out_video"
        rows.extend((s, method, model.predict(s.features)) for s in test)
    return rows


def save_report(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8-sig", newline="", delete=False) as file:
        writer = csv.writer(file)
        writer.writerow(("video", "label_row", "time_sec", "expected", "baseline", "retrained", "validation"))
        for s, method, pred in rows:
            writer.writerow((s.label.video, s.interval, f"{s.time:.6f}", s.label.expected,
                             s.baseline, pred, method))
    Path(file.name).replace(path)


def report(rows, title):
    print(title)
    for display, use_candidate in (("기존", False), ("재학습", True)):
        counts = Counter((s.label.expected, pred if use_candidate else s.baseline)
                         for s, _, pred in rows)
        negatives = sum(counts[0, k] for k in (0, 1, None))
        positives = sum(counts[1, k] for k in (0, 1, None))
        print(f"{display}: 오탐 {counts[0, 1]}/{negatives}, 필기 검출 {counts[1, 1]}/{positives}, "
              f"판정 보류 {counts[0, None] + counts[1, None]}")


def train(labels_file, candidate, report_path):
    labels = read_corrections(labels_file)
    grouped = defaultdict(list)
    for row, label in enumerate(labels, start=2):
        if not (np.isfinite(label.end) and 0 <= label.start < label.end and label.expected in (0, 1)
                and 0 <= label.target.x < 1 and 0 <= label.target.y < 1):
            raise ValueError(f"정답 CSV {row}행을 확인하세요.")
        grouped[label.video].append((row, label))
    if Counter(label.expected for label in labels)[1] < 2 or len(grouped) < 2:
        raise ValueError("비교하려면 두 영상과 필기 구간 두 개 이상이 필요합니다.")
    cv2.setNumThreads(1)
    body, head = BodyPose(), WritingPose.load()
    samples = []
    for name, group in grouped.items():
        print(f"{name} | 정답 {len(group)}구간 추출 중", flush=True)
        samples.extend(collect_video(labels_file.parent / name, group, body, head))

    rows = validate(samples)
    fit(samples).save(candidate)
    save_report(report_path, rows)
    print(f"영상 {len(grouped)}개 · 구간 {len(labels)}개 · 정답 샘플 {len(samples)}건")
    report([r for r in rows if r[1] == "held_out_video"], "영상 통째로 제외한 검증")
    report([r for r in rows if r[1] == "held_out_interval"], "정답 구간을 제외한 검증")
    print(f"후보 모델: {candidate}")
    print(f"검증 CSV: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=OUTPUTS / "writing_feedback.csv")
    parser.add_argument("--candidate", type=Path, default=RESULTS / "writing_feedback_candidate.npz")
    parser.add_argument("--report", type=Path, default=RESULTS / "writing_feedback_validation.csv")
    args = parser.parse_args()
    if len({p.resolve() for p in (args.labels, args.candidate, args.report)}) != 3:
        parser.error("정답, 모델, 검증 CSV는 서로 다른 경로여야 합니다.")
    try:
        train(args.labels, args.candidate, args.report)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"영상 학습 실패: {error}\n")

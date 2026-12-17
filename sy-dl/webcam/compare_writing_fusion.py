"""같은 녹화와 정답을 사용해 EfficientNet 단독 및 관절 결합 두 가지를 비교한다."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from evaluate_writing import positive_number
from train_writing_feedback import SAMPLE_FPS as TRACK_FPS, match_indices
from review_labels import read_corrections
from test_writing_efficientnet import WritingPredictor, latest_checkpoint, person_crops

from train_writing_images import DATA_DIR
from wrist_motion import BodyPose, PeopleTracker
from writing_pose import family, read_image
from writing_pose_fusion import PoseFusion, PoseSample


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = ROOT / "webcam" / "outputs" / "writing_feedback.csv"
DEFAULT_OUTPUT = ROOT / "sy-model" / "results" / "writing_fusion"
MODEL_NAMES = ("EfficientNet-B0", "EfficientNet-B0 + RTMPose-m", "EfficientNet-B0 + RTMW-m")
POSE_FILES = ("rtmpose-m-384x288.onnx", "rtmw-m-256x192.onnx")


def training_photos(checkpoint, detector, pose_models, predictor):
    with checkpoint.with_name("split.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file)
                if row["split"] in ("train", "calibration") and row["label"] == "1"]
    samples = [defaultdict(list) for _ in pose_models]
    for row in rows:
        path = DATA_DIR / row["image"]
        frame = read_image(path)
        if frame is None:
            raise ValueError(f"학습 사진을 열 수 없습니다: {path}")
        boxes = detector.boxes(frame)
        if not len(boxes):
            continue
        areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        if len(boxes) > 1 and areas[1] >= 0.5 * areas[0]:
            continue
        boxes = boxes[:1]
        image_score = predictor.scores(person_crops(frame, boxes))[0]
        for samples_by_split, pose in zip(samples, pose_models):
            points, confidence = pose.joints(frame, boxes)
            samples_by_split[row["split"]].append(PoseSample(image_score, points[0], confidence[0], family(path)))
    return samples


def grouped_labels(path):
    labels = defaultdict(list)
    class_values = set()
    for row, item in enumerate(read_corrections(path), start=2):
        if not (isfinite(item.end) and 0 <= item.start < item.end and item.expected in (0, 1)
                and 0 <= item.target.x < 1 and 0 <= item.target.y < 1):
            raise ValueError(f"정답 CSV {row}행의 시간, 필기 정답, 좌표를 확인하세요.")
        labels[item.video].append((row, item))
        class_values.add(item.expected)
    if class_values != {0, 1}:
        raise ValueError("비교하려면 0과 1이 포함된 정답 CSV가 필요합니다.")
    for name, items in labels.items():
        ends = {}
        for row, item in sorted(items, key=lambda pair: pair[1].start):
            anchor = (item.target.x, item.target.y)
            if item.start < ends.get(anchor, 0):
                raise ValueError(f"같은 대상의 정답 구간이 겹칩니다: {name}, CSV {row}행")
            ends[anchor] = item.end
    return labels


def frame_predictions(frame, boxes, detection_ms, predictor, pose_models, fusions):
    start = perf_counter()
    image_scores = predictor.scores(person_crops(frame, boxes))
    baseline = [(int(score >= predictor.threshold), False, False) for score in image_scores]
    image_ms = detection_ms + (perf_counter() - start) * 1000
    predictions = [baseline]
    latencies = [image_ms]
    for pose, fusion in zip(pose_models, fusions):
        start = perf_counter()
        labels = []
        if len(boxes):
            points, confidence = pose.joints(frame, boxes)
            labels = [fusion.predict(score, joints, scores)
                      for score, joints, scores in zip(image_scores, points, confidence)]
        predictions.append(labels)
        latencies.append(image_ms + (perf_counter() - start) * 1000)
    return predictions, latencies


def evaluate_video(path, labels, sample_fps, detector, predictor, pose_models, fusions, writer):
    capture = cv2.VideoCapture(str(path))
    counts = [Counter() for _ in MODEL_NAMES]
    timing = [[] for _ in MODEL_NAMES]
    used = [Counter() for _ in MODEL_NAMES]
    sampled = Counter()
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not (isfinite(fps) and fps > 0):
            raise ValueError(f"영상을 열거나 FPS를 확인할 수 없습니다: {path}")
        tracker = PeopleTracker()
        tracking_fps = min(fps, TRACK_FPS)
        actual_fps = min(tracking_fps, sample_fps)
        frame_index = tracking_index = sample_index = 0
        end = max(label.end for _, label in labels)

        while frame_index / fps < end:
            ok, frame = capture.read()
            if not ok:
                break
            at = frame_index / fps
            frame_index += 1
            if frame_index - 1 < round(tracking_index * fps / tracking_fps):
                continue

            start = perf_counter()
            boxes = detector.boxes(frame)
            track_ids = tracker.track_boxes(boxes, at)
            detection_ms = (perf_counter() - start) * 1000
            current_tracking_index = tracking_index
            tracking_index += 1
            if current_tracking_index < round(sample_index * tracking_fps / actual_fps):
                continue
            sample_index += 1
            active = [(row, label) for row, label in labels if label.start <= at < label.end]
            if not active:
                continue

            predictions, milliseconds = frame_predictions(frame, boxes, detection_ms, predictor, pose_models, fusions)
            for measured, elapsed in zip(timing, milliseconds):
                measured.append(elapsed)
            matched = match_indices(active, boxes, [(ident, None) for ident in track_ids], frame.shape)
            for (row, label), index in zip(active, matched):
                sampled[row] += 1
                status = "unmatched_person" if index is None else "decided"
                for name, per_person, table, signals in zip(MODEL_NAMES, predictions, counts, used):
                    predicted, used_pose, used_hand = per_person[index] if index is not None else (None, False, False)
                    table[label.expected, predicted] += 1
                    signals.update(seen=int(index is not None), pose=int(used_pose), hand=int(used_hand))
                    writer.writerow((path.name, f"{at:.6f}", row, label.expected, name, predicted,
                                     status, int(used_pose), int(used_hand)))
        if frame_index / fps + 1e-6 < end:
            raise ValueError(f"영상 길이를 벗어나는 정답 구간이 있습니다: {path}")
        missing = [str(row) for row, _ in labels if not sampled[row]]
        if missing:
            raise ValueError(f"평가 프레임이 없는 정답 CSV 행: {', '.join(missing)}")
    finally:
        capture.release()
    return counts, timing, used


def pct(numerator, denominator):
    return round(100 * numerator / denominator, 3) if denominator else None


def summarize(video, name, counts, milliseconds, seen, used_pose, used_hand):
    tp, fp, tn, fn = (counts[key] for key in ((1, 1), (0, 1), (0, 0), (1, 0)))
    missing_writing, missing_other = counts[1, None], counts[0, None]
    positives, negatives = tp + fn + missing_writing, tn + fp + missing_other
    total = positives + negatives
    return {
        "video": video,
        "model": name,
        "samples": total,
        "writing_samples": positives,
        "not_writing_samples": negatives,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "missed_writing": missing_writing,
        "missed_not_writing": missing_other,
        "accuracy_pct": pct(tp + tn, total),
        "balanced_accuracy_pct": round(50 * (tp / positives + tn / negatives), 3) if positives and negatives else None,
        "writing_recall_pct": pct(tp, positives),
        "false_positive_rate_pct": pct(fp, negatives),
        "coverage_pct": pct(seen, total),
        "pose_available_pct": pct(used_pose, seen),
        "hand_available_pct": pct(used_hand, seen),
        "p50_ms": round(float(np.median(milliseconds)), 3) if milliseconds else None,
        "p95_ms": round(float(np.quantile(milliseconds, 0.95)), 3) if milliseconds else None,
    }


def compare(args, checkpoint):
    label_groups = grouped_labels(args.labels)
    for video in label_groups:
        if not (args.labels.parent / video).is_file():
            raise FileNotFoundError(f"평가 영상이 없습니다: {args.labels.parent / video}")
    cv2.setNumThreads(1)
    predictor = WritingPredictor(checkpoint)
    pose_models = [BodyPose(pose_filename=name) for name in POSE_FILES]
    detector = pose_models[0]

    print("별도로 분할한 필기 사진에서 자세 학습용 특징을 계산합니다.", flush=True)
    photo_samples = training_photos(checkpoint, detector, pose_models, predictor)
    fusions = [
        PoseFusion.fit(samples["train"], samples["calibration"], predictor.threshold, include_hands=index == 1)
        for index, samples in enumerate(photo_samples)
    ]
    for name, fusion, samples in zip(MODEL_NAMES[1:], fusions, photo_samples):
        print(f"{name} — 팔 학습 {fusion.training_arms}장, 손 학습 {fusion.training_hands}개, "
              f"기준점 계산 사진 {len(samples['calibration'])}장", flush=True)

    run_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)
    print(f"결과 폴더 {run_dir.resolve()}", flush=True)
    rows = []
    total_counts = [Counter() for _ in MODEL_NAMES]
    total_timing = [[] for _ in MODEL_NAMES]
    total_used = [Counter() for _ in MODEL_NAMES]
    with (run_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("video", "time_sec", "label_row", "expected", "model", "prediction",
                         "status", "used_pose", "used_hand"))
        for video, labels in label_groups.items():
            print(f"{video} 평가 중 ({len(labels)}개 구간)", flush=True)
            result = evaluate_video(args.labels.parent / video, labels, args.sample_fps,
                                    detector, predictor, pose_models, fusions, writer)
            for i, (name, counts, elapsed, signals) in enumerate(zip(MODEL_NAMES, *result)):
                rows.append(summarize(video, name, counts, elapsed, signals["seen"], signals["pose"], signals["hand"]))
                total_counts[i].update(counts)
                total_timing[i].extend(elapsed)
                total_used[i].update(signals)
            file.flush()
    overall = [
        summarize("all", name, counts, elapsed, signals["seen"], signals["pose"], signals["hand"])
        for name, counts, elapsed, signals in zip(MODEL_NAMES, total_counts, total_timing, total_used)
    ]
    with (run_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(overall[0]))
        writer.writeheader()
        writer.writerows(overall + rows)
    return run_dir, overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="녹화 파일과 사람이 기록된 정답 CSV")
    parser.add_argument("--model", type=Path, help="EfficientNet-B0 모델 경로 (기본: 최신 모델)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="결과 폴더")
    parser.add_argument("--sample-fps", type=positive_number, default=4, help="초당 평가 프레임 수 (기본 4, 최대 8)")
    args = parser.parse_args()
    checkpoint = args.model if args.model is not None else latest_checkpoint()
    if checkpoint is None:
        parser.error("학습된 EfficientNet-B0 모델을 찾을 수 없습니다.")
    try:
        run_dir, rows = compare(args, checkpoint)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f"비교 실패: {exc}\n")
    for row in rows:
        print(f"{row['model']:<30} 정확도 {row['accuracy_pct']:.2f}%  "
              f"균형 정확도 {row['balanced_accuracy_pct']:.2f}%  "
              f"필기 검출률 {row['writing_recall_pct']:.2f}%  "
              f"오탐률 {row['false_positive_rate_pct']:.2f}%")
    print(f"결과: {(run_dir / 'summary.csv').resolve()}")


if __name__ == "__main__":
    main()

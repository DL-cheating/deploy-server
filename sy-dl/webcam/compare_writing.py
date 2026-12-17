"""동일한 영상과 정답으로 RTMPose-s·m, YOLO11s·m-pose의 필기 판정을 비교한다."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from evaluate_writing import REPORT_COLUMNS, evaluate, positive_number, read_labels
from wrist_test import DEFAULT_MIN_PIXELS, DEFAULT_MOVEMENT
from wrist_motion import MAX_PEOPLE, MODELS, BodyPose, open_pose_session


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE.parent / "sy-model" / "results" / "writing_comparison"


class YoloPose:
    """YOLO11-pose의 출력에서 COCO 순서의 관절과 사람 박스를 복원한다."""

    def __init__(self, path):
        self.session = open_pose_session(path)
        spec = self.session.get_inputs()[0]
        self.input_name = spec.name
        _, _, self.height, self.width = spec.shape
        output_shape = self.session.get_outputs()[0].shape
        if len(output_shape) != 3 or output_shape[1] != 56:
            raise ValueError(f"YOLO11-pose의 [1, 56, 후보 수] 형식 ONNX가 필요합니다: {path}")

    def infer(self, frame):
        height, width = frame.shape[:2]
        scale = min(self.width / width, self.height / height)
        scaled_w, scaled_h = max(1, round(width * scale)), max(1, round(height * scale))
        left = (self.width - scaled_w) // 2
        top = (self.height - scaled_h) // 2
        padded = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        padded[top:top + scaled_h, left:left + scaled_w] = cv2.resize(frame, (scaled_w, scaled_h))
        blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True)
        predictions = self.session.run(None, {self.input_name: blob})[0][0].T
        predictions = predictions[predictions[:, 4] >= 0.40]
        centers, sizes = predictions[:, :2], predictions[:, 2:4]
        upper_left = centers - sizes / 2
        boxes_xywh = np.column_stack((upper_left, sizes))
        keep = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), predictions[:, 4].tolist(), 0.40, 0.70)
        keep = np.asarray(keep, dtype=int).ravel()

        boxes = np.column_stack((upper_left[keep], upper_left[keep] + sizes[keep]))
        boxes = ((boxes - [left, top, left, top]) / scale).clip(0, [width, height, width, height])
        sizes = boxes[:, 2:] - boxes[:, :2]
        valid = (sizes > 1).all(axis=1)
        areas = sizes[valid].prod(axis=1)
        order = np.argsort(-areas, kind="stable")[:MAX_PEOPLE]
        boxes = boxes[valid][order]
        joints = predictions[keep[valid][order], 5:].reshape(-1, 17, 3)
        points = (joints[:, :, :2] - [left, top]) / scale
        inside = ((points >= 0) & (points < [width, height])).all(axis=2)
        return boxes, points, np.where(inside, joints[:, :, 2], 0)


def model_factories():
    return (
        ("RTMPose-s 256x192", BodyPose),
        ("RTMPose-m 384x288", lambda: BodyPose(pose_filename="rtmpose-m-384x288.onnx")),
        ("YOLO11s-pose", lambda: YoloPose(MODELS / "yolo11s-pose.onnx")),
        ("YOLO11m-pose", lambda: YoloPose(MODELS / "yolo11m-pose.onnx")),
    )


def summarize(name, counts, fps, latencies):
    tp, fp = counts[1, 1], counts[0, 1]
    tn, fn = counts[0, 0], counts[1, 0]
    positive_abstained, negative_abstained = counts[1, None], counts[0, None]
    positives = tp + fn + positive_abstained
    negatives = tn + fp + negative_abstained
    abstained = positive_abstained + negative_abstained
    p50, p95 = np.percentile(latencies, [50, 95]) if latencies else (None, None)
    return {
        "model": name,
        "writing_recall_pct": 100 * tp / positives,
        "false_positive_rate_pct": 100 * fp / negatives,
        "abstention_pct": 100 * abstained / (positives + negatives),
        "negative_abstention_pct": 100 * negative_abstained / negatives,
        "median_ms": p50,
        "p95_ms": p95,
        "timed_frames": len(latencies),
        "sample_fps": fps,
        "positive_samples": positives,
        "negative_samples": negatives,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "positive_abstained": positive_abstained,
        "negative_abstained": negative_abstained,
    }


def compare(args, labels):
    rows = []
    cv2.setNumThreads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as work:
        work = Path(work)
        with (work / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(("model", *REPORT_COLUMNS))
            for name, factory in model_factories():
                print(f"{name} 평가 중", flush=True)
                latencies = []
                counts, fps = evaluate(
                    args.video, labels, args.sample_fps, args.threshold, args.min_pixels, writer,
                    model=factory(), latencies_ms=latencies, row_prefix=(name,), use_feedback=False,
                )
                rows.append(summarize(name, counts, fps, latencies))
        with (work / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        for name in ("predictions.csv", "summary.csv"):
            (work / name).replace(args.output_dir / name)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=HERE / "test_video.mp4", help="평가 영상 경로")
    parser.add_argument("--labels", type=Path, default=HERE / "writing_labels.csv", help="정답 구간 CSV 경로")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="두 결과 CSV를 저장할 폴더")
    parser.add_argument("--sample-fps", type=positive_number, default=8.0, help="초당 평가할 프레임 (기본 8)")
    parser.add_argument("--threshold", type=positive_number, default=DEFAULT_MOVEMENT, help="공통 손목 이동 기준")
    parser.add_argument("--min-pixels", type=positive_number, default=DEFAULT_MIN_PIXELS, help="공통 최소 이동 픽셀")
    args = parser.parse_args()
    try:
        if not args.video.is_file():
            raise FileNotFoundError(f"평가 영상 경로를 확인하세요: {args.video}")
        inputs = {args.video.resolve(), args.labels.resolve()}
        if any((args.output_dir / name).resolve() in inputs for name in ("predictions.csv", "summary.csv")):
            raise ValueError("결과 CSV 경로가 입력 파일과 같습니다.")
        labels = read_labels(args.labels)
        if any(label.anchor is None for label in labels):
            raise ValueError("여러 명을 비교하려면 정답 CSV의 각 행에 x,y를 입력하세요.")
        if {label.expected for label in labels} != {0, 1}:
            raise ValueError("필기 검출률과 오탐률을 비교하려면 정답 CSV에 1과 0 구간이 모두 필요합니다.")
        rows = compare(args, labels)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"비교 실패: {error}\n")

    print("\n모델                     필기 검출률    오탐률      보류율    중앙값/P95 (ms)")
    for row in rows:
        p50, p95 = row["median_ms"], row["p95_ms"]
        time = f"{p50:.1f}/{p95:.1f}" if p50 is not None else "샘플 부족"
        print(f"{row['model']:<22}  {row['writing_recall_pct']:>6.1f}%   "
              f"{row['false_positive_rate_pct']:>6.1f}%   {row['abstention_pct']:>6.1f}%    {time}")
    print(f"결과 폴더: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

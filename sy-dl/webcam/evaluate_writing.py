"""저장한 영상과 정답 CSV를 대조해 웹캠 필기 판정의 정확도를 계산한다."""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2

from wrist_test import BodyPose, DEFAULT_MIN_PIXELS, DEFAULT_MOVEMENT, PeopleTracker, WritingPose, predict_frame
from writing_feedback import FeedbackTracker


DEFAULT_REPORT = Path(__file__).resolve().parents[1] / "sy-model" / "results" / "writing_evaluation.csv"
REPORT_COLUMNS = ("time_sec", "label_row", "expected", "prediction", "track_id", "status")


@dataclass(frozen=True)
class Label:
    row: int
    start: float
    end: float
    expected: int
    anchor: tuple[float, float] | None


def read_labels(path):
    labels = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"start_sec", "end_sec", "expected"} <= set(reader.fieldnames or []):
            raise ValueError("정답 CSV의 헤더에 start_sec,end_sec,expected가 필요합니다.")
        for row in reader:
            try:
                start, end = float(row["start_sec"]), float(row["end_sec"])
                expected = int(row["expected"])
                x, y = ((row.get(key) or "").strip() for key in ("x", "y"))
                anchor = (float(x), float(y)) if x or y else None
                if not (0 <= start < end and isfinite(end) and expected in (0, 1)):
                    raise ValueError
                if anchor is not None and not all(0 <= n < 1 for n in anchor):
                    raise ValueError
            except (ValueError, TypeError):
                raise ValueError(f"정답 CSV {reader.line_num}행의 시간, 0/1 정답 또는 x,y 좌표를 확인하세요.") from None
            labels.append(Label(reader.line_num, start, end, expected, anchor))

    if not labels:
        raise ValueError("정답 CSV에 평가할 구간을 한 줄 이상 추가하세요.")
    ends = {}
    for label in sorted(labels, key=lambda row: row.start):
        if label.start < ends.get(label.anchor, 0):
            raise ValueError(f"정답 CSV {label.row}행의 구간이 같은 대상의 다른 구간과 겹칩니다.")
        ends[label.anchor] = label.end
    return labels


def match_labels(labels, boxes, states, frame_shape):
    height, width = frame_shape[:2]
    candidates = []
    for label in labels:
        if label.anchor is None:
            matches = list(range(len(boxes)))
        else:
            x, y = label.anchor
            x, y = x * width, y * height
            matches = [i for i, (left, top, right, bottom) in enumerate(boxes)
                       if left <= x < right and top <= y < bottom]
        candidates.append(matches)
    claims = Counter(indices[0] for indices in candidates if len(indices) == 1)

    for indices in candidates:
        if not indices:
            yield None, None, "not_detected"
        elif len(indices) > 1 or claims[indices[0]] > 1:
            yield None, None, "ambiguous_person"
        else:
            track_id, prediction = states[indices[0]]
            yield track_id, prediction, "undecided" if prediction is None else "decided"


def evaluate(video, labels, sample_fps, threshold, min_pixels, writer, *,
             model=None, latencies_ms=None, row_prefix=(), use_feedback=True):
    capture = cv2.VideoCapture(str(video))
    counts = Counter()
    sampled = defaultdict(int)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not (isfinite(fps) and fps > 0):
            raise ValueError(f"영상을 열거나 FPS를 확인할 수 없습니다: {video}")
        if model is None:
            model = BodyPose()
        head = WritingPose.load()
        feedback = FeedbackTracker.load_if_available(threshold, min_pixels) if use_feedback else None
        tracker = PeopleTracker(threshold, min_pixels)
        effective_fps = min(fps, sample_fps)
        frame_index = sample_index = 0
        end = max(label.end for label in labels)
        while frame_index / fps < end:
            ok, frame = capture.read()
            if not ok:
                break
            now = frame_index / fps
            frame_index += 1
            if frame_index - 1 < round(sample_index * fps / effective_fps):
                continue
            sample_index += 1
            active = [label for label in labels if label.start <= now < label.end]
            start = perf_counter()
            boxes, _, _, states = predict_frame(frame, model, tracker, now, head, feedback)
            if latencies_ms is not None and active and sample_index > 3:
                latencies_ms.append((perf_counter() - start) * 1000)
            for label, (track_id, pred, status) in zip(active, match_labels(active, boxes, states, frame.shape)):
                writer.writerow((*row_prefix, f"{now:.4f}", label.row, label.expected, pred, track_id, status))
                counts[label.expected, pred] += 1
                sampled[label.row] += 1

        if frame_index / fps + 1e-6 < end:
            raise ValueError(f"영상 길이({frame_index / fps:.2f}초)보다 뒤까지 표시한 정답 구간이 있습니다.")
        missed = [str(label.row) for label in labels if not sampled[label.row]]
        if missed:
            raise ValueError(f"샘플이 한 번도 잡히지 않은 정답 CSV 행: {', '.join(missed)}. 구간을 늘리거나 --sample-fps를 높이세요.")
    finally:
        capture.release()
    return counts, effective_fps


def print_metrics(counts, actual_fps):
    tn, fp = counts[0, 0], counts[0, 1]
    fn, tp = counts[1, 0], counts[1, 1]
    correct = tp + tn
    decided = correct + fp + fn
    total = sum(counts.values())

    def ratio(numerator, denominator):
        return f"{numerator}/{denominator} ({numerator / denominator:.1%})" if denominator else "계산 불가"

    print(f"샘플 속도 {actual_fps:g} fps | 정답이 있는 사람·프레임 {total}건")
    print(f"정확도 (0/1 판정 건만) {ratio(correct, decided)}")
    print(f"전체 정답률 (보류 포함) {ratio(correct, total)}")
    print(f"필기 검출률 (보류 포함) {ratio(tp, tp + fn + counts[1, None])}")
    print(f"오탐 {fp}건 | 필기를 0으로 판정 {fn}건 | 보류 {total - decided}건")


def positive_number(raw):
    result = float(raw)
    if not isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("0보다 큰 유한한 수를 입력하세요.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="평가 영상 경로")
    parser.add_argument("--labels", type=Path, required=True, help="정답 구간 CSV 경로")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT, help="상세 결과 CSV 경로")
    parser.add_argument("--sample-fps", type=positive_number, default=8.0, help="초당 평가할 프레임 (기본 8)")
    parser.add_argument("--threshold", type=positive_number, default=DEFAULT_MOVEMENT, help="웹캠과 동일한 이동 기준")
    parser.add_argument("--min-pixels", type=positive_number, default=DEFAULT_MIN_PIXELS, help="최소 이동 픽셀")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv" or args.output.resolve() in (args.labels.resolve(), args.video.resolve()):
        parser.error("--output은 입력과 다른 CSV 경로여야 합니다.")
    try:
        labels = read_labels(args.labels)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = NamedTemporaryFile(dir=args.output.parent, mode="w", encoding="utf-8-sig", newline="", delete=False)
        try:
            with temp as file:
                writer = csv.writer(file)
                writer.writerow(REPORT_COLUMNS)
                counts, fps = evaluate(args.video, labels, args.sample_fps, args.threshold, args.min_pixels, writer)
            Path(temp.name).replace(args.output)
        finally:
            Path(temp.name).unlink(missing_ok=True)
        print_metrics(counts, fps)
        print(f"상세 결과: {args.output.resolve()}")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"평가 실패: {error}\n")


if __name__ == "__main__":
    main()

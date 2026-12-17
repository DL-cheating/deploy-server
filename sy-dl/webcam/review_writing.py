"""녹화 영상을 모델 판정과 함께 검토하고, 사람별로 수정한 정답을 CSV에 저장한다."""

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2

from camera_recorder import OUTPUTS
from evaluate_writing import positive_number
from review_labels import Correction, Target, existing_target, read_corrections, save_correction, video_key
from wrist_test import BodyPose, DEFAULT_MIN_PIXELS, DEFAULT_MOVEMENT, PeopleTracker, WritingPose, predict_frame
from writing_feedback import FeedbackTracker


WINDOW = "Writing review"
TIMELINE = "Timeline"
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # 원본 영상 너비·높이에 대한 비율
    track_id: int
    prediction: int | None

    def contains(self, x, y):
        left, top, right, bottom = self.box
        return left <= x < right and top <= y < bottom


def locate_video(path):
    if path is not None:
        if not path.is_file() or path.name.lower().endswith(".partial.mp4"):
            raise ValueError(f"녹화를 마친 영상 파일을 지정하세요: {path}")
        return path
    videos = [video for video in OUTPUTS.glob("*.mp4") if not video.name.endswith(".partial.mp4")]
    if not videos:
        raise ValueError(f"녹화를 마친 MP4 파일이 없습니다: {OUTPUTS}")
    return max(videos, key=lambda video: video.stat().st_mtime_ns)


def analyze(capture, fps, sample_fps, movement, min_pixels):
    model, head = BodyPose(), WritingPose.load()
    tracker = PeopleTracker(movement, min_pixels)
    feedback = FeedbackTracker.load_if_available(movement, min_pixels)
    sample_fps = min(sample_fps, fps)
    sample_indices, sample_predictions = [], []
    frame_no = 0
    fps_progress = max(1, round(fps * 10))
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_no >= round(len(sample_indices) * fps / sample_fps):
            height, width = frame.shape[:2]
            boxes, _, _, states = predict_frame(frame, model, tracker, frame_no / fps, head, feedback)
            sample_indices.append(frame_no)
            sample_predictions.append([
                Detection(tuple(box / [width, height, width, height]), ident, state)
                for box, (ident, state) in zip(boxes, states)
            ])
        frame_no += 1
        if frame_no % fps_progress == 0:
            print(f"재판정 진행: 영상 {frame_no / fps:.0f}초까지", flush=True)
    if not frame_no:
        raise ValueError("영상에서 읽을 수 있는 프레임이 없습니다.")
    return frame_no, sample_indices, sample_predictions


def format_time(seconds):
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes):02}:{remainder:05.2f}"


class Review:
    def __init__(self, video, csv_path, fps):
        self.csv_path = csv_path
        self.video = video_key(video, csv_path)
        self.labels = [item for item in read_corrections(csv_path) if item.video == self.video]
        self.fps = fps
        self.selected = None
        self.start_frame = None
        self.frame_no = 0
        self.playing = False
        self.image_size = (0, 0)
        self.people = []
        self.status = "Click the person's torso to select."

    def select(self, event, x, y, _flags, _data):
        width, height = self.image_size
        if event != cv2.EVENT_LBUTTONDOWN or not (0 <= x < width and 0 <= y < height):
            return
        self.playing = False
        u, v = x / width, y / height
        hits = [d for d in self.people if d.contains(u, v)]
        if len(hits) > 1:
            self.status = "Boxes overlap. Click a clear part of the person's torso."
            return
        target = Target(round(u, 6), round(v, 6), hits[0].track_id if hits else None)
        self.selected = existing_target(self.labels, target)
        self.start_frame = None
        self.status = "Selected. Press I to mark the start."

    def mark_start(self):
        if self.selected is None:
            self.status = "Click a person first."
            return
        self.playing = False
        self.start_frame = self.frame_no
        self.status = "Move to the end and press 0 or 1."

    def label(self, expected):
        self.playing = False
        if self.start_frame is None or self.selected is None:
            self.status = "Click a person and mark a start with I."
            return
        if self.frame_no < self.start_frame:
            self.status = "Move to a frame at or after the start."
            return
        item = Correction(self.video, round(self.start_frame / self.fps, 6),
                          round((self.frame_no + 1) / self.fps, 6), expected, self.selected)
        try:
            saved, rows = save_correction(self.csv_path, item)
        except (OSError, ValueError) as error:
            self.status = "Save failed. Check the terminal, then retry."
            print(f"정답 저장 실패: {error}", flush=True)
            return
        self.selected = saved.target
        self.labels = [row for row in rows if row.video == self.video]
        self.start_frame = None
        self.status = f"Saved truth={expected} from {format_time(saved.start)} to {format_time(saved.end)}"
        print(f"저장: {saved.video} | {saved.start:.2f}~{saved.end:.2f}초 | "
              f"정답 {expected} | 좌표 ({saved.target.x:.3f}, {saved.target.y:.3f})", flush=True)

    def draw(self, frame, total):
        raw_h, raw_w = frame.shape[:2]
        scale = min(1, 1100 / raw_w, 550 / raw_h)
        width, height = max(1, round(raw_w * scale)), max(1, round(raw_h * scale))
        self.image_size = width, height
        canvas = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        canvas = cv2.copyMakeBorder(canvas, 0, 104, 0, max(0, 660 - width),
                                    cv2.BORDER_CONSTANT, value=(25, 25, 25))
        when = self.frame_no / self.fps
        active = [item for item in self.labels if item.start <= when < item.end]
        selected = self.selected
        visible_ids = {person.track_id for person in self.people}
        truths = {}
        for item in active:
            target = item.target
            if target.track_id in visible_ids:
                truths[target.track_id] = item.expected
                continue
            hits = [person for person in self.people if person.contains(target.x, target.y)]
            if len(hits) == 1:
                truths.setdefault(hits[0].track_id, item.expected)
        for person in self.people:
            left, top, right, bottom = (round(v * limit) for v, limit in zip(person.box, (width, height, width, height)))
            is_selected = selected is not None and (
                person.track_id == selected.track_id if selected.track_id in visible_ids
                else person.contains(selected.x, selected.y)
            )
            color = (40, 210, 255) if is_selected else (150, 235, 155)
            pred = "?" if person.prediction is None else person.prediction
            label = f"#{person.track_id}  model={pred}"
            if person.track_id in truths:
                label += f"  truth={truths[person.track_id]}"
            cv2.rectangle(canvas, (left, top), (right - 1, bottom - 1), color, 2)
            cv2.putText(canvas, label, (left + 3, min(top + 20, height - 4)), FONT, .47, color, 2, cv2.LINE_AA)
        if selected is not None:
            cv2.drawMarker(canvas, (round(selected.x * width), round(selected.y * height)),
                           (40, 210, 255), cv2.MARKER_CROSS, 13, 2)
        start = "--" if self.start_frame is None else format_time(self.start_frame / self.fps)
        selected_text = "none" if selected is None else (
            f"#{selected.track_id}" if selected.track_id is not None else "seat"
        )
        selected_label = next((item.expected for item in active if item.target == selected), "-")
        footer = (
            f"{format_time(when)} / {format_time(total / self.fps)}    "
            f"Selected: {selected_text}    Truth: {selected_label}    Start: {start}",
            self.status,
            "Space play/pause   A/D -/+1s   ,/. frame   I start   0/1 save   C cancel   Q quit",
        )
        for offset, line in enumerate(footer):
            cv2.putText(canvas, line, (9, height + 24 + offset * 30), FONT, .48,
                        (235, 235, 235), 1, cv2.LINE_AA)
        return canvas

    def handle_key(self, key, total):
        if key == -1:
            return
        key &= 0xff
        if key == ord(" "):
            self.playing = not self.playing
        elif key in (ord("i"), ord("I")):
            self.mark_start()
        elif key in (ord("c"), ord("C")):
            self.start_frame = None
            self.status = "Start cleared."
        elif key in (ord("0"), ord("1")):
            self.label(int(chr(key)))
        elif key in (ord("a"), ord("A"), ord("d"), ord("D"), ord(","), ord(".")):
            steps = {ord("a"): -round(self.fps), ord("d"): round(self.fps), ord(","): -1, ord("."): 1}
            self.playing = False
            self.frame_no = max(0, min(total - 1, self.frame_no + steps[ord(chr(key).lower())]))


def show_review(capture, review, total, sample_indices, predictions):
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.createTrackbar(TIMELINE, WINDOW, 0, max(1, total - 1), lambda _: None)
        cv2.setMouseCallback(WINDOW, review.select)
        displayed = -1
        while True:
            chosen = min(total - 1, cv2.getTrackbarPos(TIMELINE, WINDOW))
            if displayed >= 0 and chosen != displayed:
                review.frame_no = chosen
                review.playing = False
            if displayed != review.frame_no:
                if displayed == -1 or review.frame_no != displayed + 1:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, review.frame_no)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"{review.frame_no}번 프레임을 읽을 수 없습니다.")
                displayed = review.frame_no
                sample_idx = bisect_right(sample_indices, displayed) - 1
                review.people = predictions[sample_idx]
            cv2.setTrackbarPos(TIMELINE, WINDOW, displayed)
            cv2.imshow(WINDOW, review.draw(frame, total))
            key = cv2.waitKeyEx(max(1, round(1000 / review.fps)) if review.playing else 35)
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            review.handle_key(key, total)
            if review.playing:
                if review.frame_no + 1 == total:
                    review.playing = False
                else:
                    review.frame_no += 1
    finally:
        cv2.destroyAllWindows()


def run(video, csv_path, args):
    print(f"영상: {video.resolve()}\n학습용 정답: {csv_path.resolve()}", flush=True)
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not (isfinite(fps) and fps > 0):
            raise ValueError(f"영상이나 FPS를 읽을 수 없습니다: {video}")
        review = Review(video, csv_path, fps)
        print("원본 영상에 현재 필기 모델을 실행하고 있습니다.", flush=True)
        total, sample_indices, predictions = analyze(capture, fps, args.sample_fps, args.threshold, args.min_pixels)
        print("창에서 사람을 클릭하고 I로 시작, 0/1로 끝 프레임까지 저장, Q로 종료하세요.", flush=True)
        show_review(capture, review, total, sample_indices, predictions)
    finally:
        capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="녹화 영상 경로 (기본값은 outputs의 가장 최근 MP4)")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "writing_feedback.csv", help="학습용 정답 CSV")
    parser.add_argument("--sample-fps", type=positive_number, default=8.0, help="초당 재판정할 프레임 (기본 8)")
    parser.add_argument("--threshold", type=positive_number, default=DEFAULT_MOVEMENT)
    parser.add_argument("--min-pixels", type=positive_number, default=DEFAULT_MIN_PIXELS)
    args = parser.parse_args()
    try:
        video = locate_video(args.video)
        if args.output.suffix.lower() != ".csv" or args.output.resolve() == video.resolve():
            raise ValueError("--output에는 영상과 다른 CSV 파일을 지정하세요.")
        run(video, args.output, args)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"영상 검토 실패: {error}\n")

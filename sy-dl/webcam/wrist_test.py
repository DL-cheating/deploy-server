"""최대 6명의 필기 후보를 표시하고 원본 영상을 outputs에 저장한다."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from camera_recorder import RecordingCamera

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sy-model"))
from wrist_motion import BodyPose, DEFAULT_MIN_PIXELS, DEFAULT_MOVEMENT, MIN_SCORE, PeopleTracker
from writing_feedback import FeedbackTracker
from writing_pose import WritingPose


WINDOW = "Wrist monitor | REC"
FONT = cv2.FONT_HERSHEY_SIMPLEX
COLORS = {0: (130, 230, 135), 1: (40, 175, 255), None: (205, 205, 205)}


def draw_person(display, box, joints, scores, ident, state, signal="wrist"):
    h, w = display.shape[:2]
    left, top, right, bottom = box.round().astype(int)
    color = COLORS[state]
    cv2.rectangle(display, (left, top), (right - 1, bottom - 1), color, 2)
    for elbow, wrist in ((7, 9), (8, 10)):
        if scores[wrist] >= MIN_SCORE:
            pt = tuple(joints[wrist].round().astype(int))
            if scores[elbow] >= MIN_SCORE:
                cv2.line(display, tuple(joints[elbow].round().astype(int)), pt, color, 2, cv2.LINE_AA)
            cv2.circle(display, pt, 5, color, -1, cv2.LINE_AA)
    value = "?" if state is None else str(state)
    text = f"ID {ident}  {signal}: {value}"
    (tw, th), base = cv2.getTextSize(text, FONT, 0.56, 2)
    badge_h = th + base + 6
    x = max(0, min(left, w - tw - 8))
    y = max(0, min(top - badge_h if top >= badge_h else top, h - badge_h))
    cv2.rectangle(display, (x, y), (x + tw + 8, y + badge_h), color, cv2.FILLED)
    cv2.putText(display, text, (x + 4, y + th + 2), FONT, 0.56, (16, 16, 16), 2, cv2.LINE_AA)


def predict_frame(frame, model, tracker, now, writing_model=None, feedback=None):
    boxes, points, scores = model.infer(frame)
    pose_states = None
    if writing_model is not None:
        pose_states = [writing_model.predict_arms(joints, confidence)
                       for joints, confidence in zip(points, scores)]
    states = tracker.update(boxes, points, scores, now, pose_states=pose_states)
    if feedback is not None:
        states = feedback.update(states, points, scores, now)
    return boxes, points, scores, states


def render(frame, model, tracker, now, writing_model=None, feedback=None):
    boxes, points, scores, states = predict_frame(frame, model, tracker, now, writing_model, feedback)
    signal, legend = ("wrist", "0 still   1 moving") if writing_model is None else (
        "writing", "0 no writing detected   1 possible writing"
    )
    display = frame.copy()
    for box, joints, confidence, (ident, state) in zip(boxes, points, scores, states):
        draw_person(display, box, joints, confidence, ident, state, signal)
    display = cv2.copyMakeBorder(display, 0, 38, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    hint = f"People: {len(states)}   {legend}   ? unconfirmed   Q/Esc quit"
    cv2.putText(display, hint, (8, frame.shape[0] + 25), FONT, 0.54,
                (245, 245, 245), 1, cv2.LINE_AA)
    return display


def run(camera_index, threshold, motion_only=False, min_pixels=DEFAULT_MIN_PIXELS, *, original_writing=False):
    model = BodyPose()
    writing_model = None if motion_only else WritingPose.load()
    feedback = None if motion_only or original_writing else FeedbackTracker.load_if_available(threshold, min_pixels)
    tracker = PeopleTracker(threshold, min_pixels)
    try:
        with RecordingCamera(camera_index) as camera:
            while True:
                frame, captured_at = camera.read()
                cv2.imshow(WINDOW, render(frame, model, tracker, captured_at, writing_model, feedback))
                key = cv2.waitKey(1) & 0xff
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="카메라 번호 (기본 0)")
    parser.add_argument("--motion-only", action="store_true", help="기존 손목 이동만 표시")
    parser.add_argument("--original-writing", action="store_true", help="영상 재학습 이전의 필기 판정 사용")
    parser.add_argument("--threshold", type=float, default=DEFAULT_MOVEMENT,
                        help="어깨너비 대비 손목 이동 비율 (기본 %(default)s, 작을수록 민감)")
    parser.add_argument("--min-pixels", type=float, default=DEFAULT_MIN_PIXELS,
                        help="작게 보이는 사람에게 적용할 최소 이동 픽셀 (기본 %(default)s)")
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("--threshold 값은 0보다 큰 유한한 수여야 합니다.")
    if not np.isfinite(args.min_pixels) or args.min_pixels <= 0:
        parser.error("--min-pixels 값은 0보다 큰 유한한 수여야 합니다.")
    try:
        run(args.camera, args.threshold, args.motion_only, args.min_pixels, original_writing=args.original_writing)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"웹캠 테스트 실패: {error}\n")

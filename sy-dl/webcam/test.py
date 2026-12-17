"""웹캠에서 사람별 안경 상태와 최근 착용·벗기 시점을 표시한다."""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2


WEBCAM_DIR = Path(__file__).resolve().parent
MODEL_DIR = WEBCAM_DIR.parent / "sy-model"
sys.path.insert(0, str(MODEL_DIR))
from group_faces import GroupGlassesPredictor
from scrfd import ScrfdGlassesPredictor
from wrist_motion import PersonDetector

from glasses_tracker import GlassesTracker, collect_observations
from live_preview import LiveLabels


WINDOW = "Glasses webcam test"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def elapsed_time(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


def state_label(state):
    return {1: "ON (1)", 0: "OFF (0)", None: "unknown"}[state]


def display_status(view, stale=False):
    if stale or not view.observed:
        return f"No recent face | last: {state_label(view.state)}"
    if view.state is None or view.checking:
        return f"Checking | last: {state_label(view.state)}"
    return state_label(view.state)


def last_change(change):
    return elapsed_time(change.evidence_times[0]) if change is not None else "--:--"


def annotate_faces(frame, boxes, visible_views, views, *, clock, stale=False):
    row_height = 21
    height, width = frame.shape[:2]
    footer = 30 + row_height * max(1, len(views))
    display = cv2.copyMakeBorder(frame, 0, footer, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    for box, view in zip(boxes, visible_views):
        left, top, right, bottom = map(int, box)
        active = not stale and view.observed and not view.checking and view.state is not None
        color = (180, 180, 180)
        if active:
            color = (100, 235, 120) if view.state else (40, 195, 255)
        text = f"#{view.person} {display_status(view, stale)}"
        (text_width, text_height), baseline = cv2.getTextSize(text, FONT, .46, 1)
        badge_height = text_height + baseline + 4
        x = max(0, min(left, width - text_width - 6))
        y = max(0, top - badge_height)
        cv2.rectangle(display, (left, top), (right - 1, bottom - 1), color, 2)
        cv2.rectangle(display, (x, y), (x + text_width + 6, y + badge_height), color, cv2.FILLED)
        cv2.putText(display, text, (x + 3, y + text_height + 2), FONT, .46, (0, 0, 0), 1, cv2.LINE_AA)

    title = f"{elapsed_time(clock)}  |  S: save   Q/Esc: quit"
    cv2.putText(display, title, (10, height + 19), FONT, .53, (245, 245, 245), 1, cv2.LINE_AA)
    for index, view in enumerate(views):
        text = (f"#{view.person}   {display_status(view, stale)}"
                f"   |   Put on {last_change(view.put_on)}   Took off {last_change(view.took_off)}")
        cv2.putText(display, text, (10, height + 39 + row_height * index), FONT, .50,
                    (238, 238, 238), 1, cv2.LINE_AA)
    if not views:
        cv2.putText(display, "Waiting for people", (10, height + 39), FONT, .50,
                    (220, 220, 220), 1, cv2.LINE_AA)
    return display


def frame_label(views, stale):
    states = [v.state for v in views if not stale and v.observed and not v.checking and v.state is not None]
    if not states:
        return "glasses_unknown"
    if len(states) == 1:
        return "glasses_on" if states[0] else "glasses_off"
    on_count = sum(states)
    return f"group_{on_count}on_{len(states) - on_count}off"


def save_frame(frame, label):
    directory = WEBCAM_DIR / "saved_frames"
    directory.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"{timestamp}_{label}.jpg"
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise OSError("프레임을 JPG로 변환할 수 없습니다.")
    encoded.tofile(path)
    print(f"프레임 저장: {path}", flush=True)


def make_detectors(scrfd_model=None, fallback_model=None):
    models = MODEL_DIR / "models"
    local_data = os.environ.get("LOCALAPPDATA")
    if scrfd_model is None and local_data:
        folder = Path(local_data) / "sy-DL" / "research-models"
        primary = folder / "scrfd_10g.onnx"
        secondary = folder / "scrfd_2.5g.onnx"
        if primary.is_file() and secondary.is_file():
            scrfd_model = primary
            if fallback_model is None:
                fallback_model = secondary
    if scrfd_model is None:
        predictor = GroupGlassesPredictor(models)
        fallback = ScrfdGlassesPredictor(models, fallback_model) if fallback_model else None
        return predictor, predictor.person_detector, fallback

    if fallback_model is None and scrfd_model.name == "scrfd_10g.onnx":
        secondary = scrfd_model.with_name("scrfd_2.5g.onnx")
        if secondary.is_file():
            fallback_model = secondary
    predictor = ScrfdGlassesPredictor(models, scrfd_model)
    fallback = ScrfdGlassesPredictor(models, fallback_model) if fallback_model else None
    return predictor, PersonDetector(models / "wrist"), fallback


def run(camera_index, scrfd_model=None, fallback_model=None):
    cv2.setNumThreads(1)
    predictor, person_detector, fallback = make_detectors(scrfd_model, fallback_model)
    camera = cv2.VideoCapture(camera_index)
    try:
        if not camera.isOpened():
            raise OSError(f"카메라 {camera_index}번을 열 수 없습니다. 카메라 권한 또는 --camera 번호를 확인하세요.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        monitor_camera(camera, predictor, person_detector, fallback)
    finally:
        camera.release()
        cv2.destroyAllWindows()


def monitor_camera(camera, predictor, person_detector, fallback):
    tracker = GlassesTracker()
    overlay = LiveLabels(max_age=2.5)
    started = perf_counter()
    future = None
    sampled_second = -1
    views = []
    with ThreadPoolExecutor(max_workers=1) as inference:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise OSError("웹캠 영상을 읽을 수 없습니다. 카메라 연결과 다른 앱의 사용 여부를 확인하세요.")
            now = perf_counter() - started
            if future is not None and future.done():
                views, events = tracker.update(future.result(), sampled_second)
                visible = [view for view in views if view.box is not None]
                overlay.reset(sampled_frame, [view.box for view in visible], visible, sampled_at)
                future = None
                for person, event in events:
                    action = "ON (0->1)" if event.current else "OFF (1->0)"
                    print(f"#{person} {action}  first seen {last_change(event)}"
                          f"  confirmed {elapsed_time(event.confirmed_at)}", flush=True)
            if future is None and int(now) > sampled_second:
                sampled_second = int(now)
                sampled_at = now
                sampled_frame = frame.copy()
                future = inference.submit(collect_observations, sampled_frame, predictor, person_detector, fallback)

            boxes, visible = overlay.position(frame, now)
            stale = now - tracker.last_sample > 3
            cv2.imshow(WINDOW, annotate_faces(frame, boxes, visible, views, clock=now, stale=stale))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("s"), ord("S")):
                try:
                    save_frame(frame, frame_label(views, stale))
                except (OSError, cv2.error) as error:
                    print(f"프레임 저장 실패: {error}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="웹캠 번호 (기본 0)")
    parser.add_argument("--scrfd-model", type=Path, help="시험할 SCRFD 얼굴 검출 ONNX 파일")
    parser.add_argument("--scrfd-fallback", type=Path, help="기본 얼굴 검출에서 놓친 사람을 찾을 SCRFD ONNX 파일")
    args = parser.parse_args()
    try:
        run(args.camera, args.scrfd_model, args.scrfd_fallback)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"웹캠 테스트 실패: {error}\n")

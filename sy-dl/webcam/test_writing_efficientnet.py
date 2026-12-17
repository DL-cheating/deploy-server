"""웹캠에서 최대 6명의 필기를 판정하고 카메라 원본을 녹화한다."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from time import monotonic

import cv2
import numpy as np
from PIL import Image
import torch

from camera_recorder import RecordingCamera
from live_preview import LiveLabels

MODEL_DIR = Path(__file__).resolve().parents[1] / "sy-model"
sys.path.insert(0, str(MODEL_DIR))

from train_writing_images import OUTPUT_DIR, build_backbone, build_image_transform, extract_embeddings, score_writing
from wrist_motion import BodyPose, PeopleTracker
from writing_contact import WritingContactModel, contact_features
from writing_hands import (
    GripHistory, GripModel, HAND_MODEL_FILENAME, HAND_POINTS, HAND_STARTS, KEYPOINT_CONFIDENCE,
    grip_features, hand_crop, writing_position,
)
from writing_live_fusion import BUNDLE_NAME, POSE_FILES

WINDOW = "Writing Test (0 / 1)"
MODEL_NAME = "efficientnet_b0"


def latest_checkpoint(*, require_fusion=False, require_grip=False):
    checkpoints = OUTPUT_DIR.glob(f"*/{MODEL_NAME}.pt")
    return max((path for path in checkpoints if path.is_file()
                and (not require_fusion or path.with_name(BUNDLE_NAME).is_file())
                and (not require_grip or path.with_name(HAND_MODEL_FILENAME).is_file())), default=None)


class WritingPredictor:
    def __init__(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["model"] != MODEL_NAME:
            raise ValueError(f"EfficientNet-B0 체크포인트를 지정하세요: {checkpoint_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = build_backbone(MODEL_NAME, pretrained=False)
        self.model.load_state_dict(checkpoint["backbone_state_dict"])
        self.model.to(self.device)
        self.transform = build_image_transform(checkpoint["image_size"])
        self.head = checkpoint["head"]
        self.threshold = checkpoint["threshold"]
        self.rgb_mean = torch.tensor([.485, .456, .406], device=self.device)
        self.rgb_std = torch.tensor([.229, .224, .225], device=self.device)

    def predict(self, frame):
        return self.predict_many([frame])[0]

    @torch.inference_mode()
    def embeddings(self, frames, image_size=None):
        if image_size is None:
            images = torch.stack([
                self.transform(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                for frame in frames
            ])
        else:
            size = (image_size, image_size)
            bgr = np.stack([frame if frame.shape[:2] == size else cv2.resize(frame, size)
                            for frame in frames])
            rgb = torch.from_numpy(np.ascontiguousarray(bgr[:, :, :, ::-1]))
            rgb = rgb.to(self.device, torch.float32).div_(255)
            images = rgb.sub_(self.rgb_mean).div_(self.rgb_std).permute(0, 3, 1, 2)
        return extract_embeddings(self.model, (images,), self.device)

    def scores(self, frames):
        return score_writing(self.embeddings(frames), self.head).tolist() if frames else []

    def predict_many(self, frames):
        return [int(score >= self.threshold) for score in self.scores(frames)]


def person_crops(frame, boxes):
    height = frame.shape[0]
    # 박스 아래를 조금 더 포함해 사람 앞 책상과 손이 잘리지 않게 한다.
    return [
        frame[top:min(height, bottom + round(0.15 * (bottom - top))), left:right]
        for left, top, right, bottom in boxes.round().astype(int)
    ]


def annotate_people(frame, detector, predictor):
    boxes = detector.boxes(frame).round().astype(int)
    if not len(boxes):
        return frame

    labels = predictor.predict_many(person_crops(frame, boxes))
    return draw_labels(frame, boxes, labels)


def draw_labels(frame, boxes, labels):
    height, width = frame.shape[:2]
    display = frame.copy()
    for (left, top, right, bottom), label in zip(boxes, labels):
        color = (90, 230, 120) if label else (235, 235, 235)
        cv2.rectangle(display, (left, top), (right - 1, bottom - 1), color, 2)
        x, y = min(left, max(0, width - 29)), min(top, max(0, height - 29))
        cv2.rectangle(display, (x, y), (x + 28, y + 28), color, cv2.FILLED)
        cv2.putText(display, str(label), (x + 7, y + 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (25, 25, 25), 2, cv2.LINE_AA)
    return display


class WebcamWritingPredictor:
    def __init__(self, checkpoint):
        self.grip = GripModel.load(checkpoint.parent)
        self.contact = WritingContactModel.load(checkpoint.parent)
        self.image = WritingPredictor(checkpoint)
        if self.contact is not None or self.grip.image_size is not None:
            self.image.model.to(memory_format=torch.channels_last)
        self.pose = BodyPose(pose_filename=POSE_FILES[1])
        self.tracker = PeopleTracker()
        if self.contact is None:
            self.grip_history = GripHistory(self.grip.threshold)
        else:
            self.grip_history = GripHistory(self.contact.threshold, grace_sec=0)

    def predict_frame(self, frame, timestamp=None):
        timestamp = monotonic() if timestamp is None else timestamp
        boxes = self.pose.boxes(frame)
        ids = self.tracker.track_boxes(boxes, timestamp)
        if not len(boxes):
            self.grip_history.update([], [], [], timestamp)
            return boxes, []
        people, confidences = self.pose.joints(frame, boxes)
        positions = [[None, None] for _ in boxes]
        grip_scores = [[None, None] for _ in boxes]
        crops, geometry, targets = [], [], []
        for person, (points, confidence, box) in enumerate(zip(people, confidences, boxes)):
            for side, start in enumerate(HAND_STARTS):
                hand = points[start:start+HAND_POINTS]
                scores = confidence[start:start+HAND_POINTS]
                visible = (scores >= KEYPOINT_CONFIDENCE) & np.isfinite(hand).all(axis=1)
                if visible.sum() < 5:
                    continue
                if self.contact is None:
                    positions[person][side] = writing_position(points, confidence, hand, side, box, visible)
                    if not positions[person][side]:
                        continue
                    features = grip_features(hand, scores) if self.grip.use_geometry else ()
                else:
                    features = contact_features(points, confidence, hand, scores, side, box, visible)
                    positions[person][side] = features is not None
                if features is None:
                    continue
                crop = hand_crop(frame, hand, scores)
                if crop is None:
                    continue
                if self.contact is not None and side == 0:
                    crop = cv2.flip(crop, 1)
                targets.append((person, side))
                crops.append(crop)
                geometry.append(features)
        if crops:
            if self.contact is not None:
                embeddings = self.image.embeddings(crops, image_size=116).numpy()
                hand_scores = self.contact.score(embeddings, np.stack(geometry))
            else:
                count = len(crops)
                inputs = crops + [cv2.flip(crop, 1) for crop in crops] if self.grip.average_flip else crops
                embeddings = self.image.embeddings(inputs, image_size=self.grip.image_size).numpy()
                if self.grip.average_flip:
                    embeddings = (embeddings[:count] + embeddings[count:]) / 2
                hand_scores = self.grip.score(embeddings, np.stack(geometry))
            for (person, side), score in zip(targets, hand_scores):
                grip_scores[person][side] = score
        labels = self.grip_history.update(ids, grip_scores, positions, timestamp)
        return boxes, labels

    def predict_window(self, window):
        timestamp, frame = window[-1]
        boxes, labels = self.predict_frame(frame, timestamp)
        return draw_labels(frame, boxes.round().astype(int), labels)


def run_webcam(predictor, camera_index):
    overlay = LiveLabels()
    window_opened = False
    future = None
    submitted = None
    try:
        with ThreadPoolExecutor(max_workers=1) as worker, RecordingCamera(camera_index) as camera:
            while True:
                frame, timestamp = camera.read()
                if future is not None and future.done():
                    boxes, labels = future.result()
                    overlay.reset(submitted[0], boxes, labels, submitted[1])
                    future = None
                if future is None:
                    submitted = frame, timestamp
                    future = worker.submit(predictor.predict_frame, frame, timestamp)

                boxes, labels = overlay.position(frame, timestamp)
                cv2.imshow(WINDOW, draw_labels(frame, boxes, labels) if boxes else frame)
                window_opened = True
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if window_opened:
            cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="카메라 번호 (기본 0)")
    parser.add_argument("--model", type=Path, help="EfficientNet-B0 체크포인트 (기본: 가장 최근의 손 판정 모델이 있는 체크포인트)")
    args = parser.parse_args()

    checkpoint_path = args.model if args.model is not None else latest_checkpoint(require_grip=True)
    if checkpoint_path is None or not checkpoint_path.is_file():
        location = checkpoint_path if checkpoint_path is not None else OUTPUT_DIR
        parser.error(f"학습된 EfficientNet-B0 또는 짝을 이루는 손 판정 모델을 찾을 수 없습니다: {location}")

    try:
        cv2.setNumThreads(1)
        predictor = WebcamWritingPredictor(checkpoint_path)
        decision = predictor.contact if predictor.contact is not None else predictor.grip
        print(f"모델: {checkpoint_path.resolve()} | 필기 판정 기준: {decision.threshold:.2f}")
        print("웹캠 창에서 Q 또는 Esc를 누르면 종료합니다.")
        run_webcam(predictor, args.camera)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"웹캠 테스트 실패: {error}\n")


if __name__ == "__main__":
    main()

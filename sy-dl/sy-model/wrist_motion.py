"""YOLOX 사람 검출, RTMPose-s 관절 추정 및 사람별 손목 움직임 판정."""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment


MODELS = Path(__file__).resolve().parent / "models" / "wrist"
MAX_PEOPLE = 6
MIN_SCORE = 0.45
WINDOW_SEC = 0.80
MIN_OBSERVATION_SEC = 0.20
TRACK_TIMEOUT_SEC = 1.0
DEFAULT_MOVEMENT = 0.025  # 어깨너비에 대한 이동 거리 비율
DEFAULT_MIN_PIXELS = 1.5


def open_pose_session(path):
    if not path.is_file():
        raise FileNotFoundError(f"모델 파일을 확인하세요: {path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class PersonDetector:
    """YOLOX로 화면에서 사람을 최대 6명까지 찾는다."""

    def __init__(self, models_dir=MODELS):
        self.detector = open_pose_session(models_dir / "yolox-tiny-person.onnx")

    def boxes(self, frame):
        height, width = frame.shape[:2]
        ratio = 416 / max(height, width)
        w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
        canvas = np.full((416, 416, 3), 114, np.uint8)
        canvas[:h, :w] = cv2.resize(frame, (w, h))
        blob = cv2.dnn.blobFromImage(canvas)  # YOLOX export expects BGR 0..255
        dets, labels = self.detector.run(["dets", "labels"], {"input": blob})
        keep = (labels[0] == 0) & (dets[0, :, 4] >= 0.40)
        boxes = dets[0, keep, :4] / np.array([w/width, h/height, w/width, h/height], np.float32)
        boxes = boxes.clip(0, [width, height, width, height])
        sizes = boxes[:, 2:] - boxes[:, :2]
        boxes = boxes[(sizes > 1).all(axis=1)]
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return boxes[np.argsort(-area, kind="stable")[:MAX_PEOPLE]]


class BodyPose(PersonDetector):
    def __init__(self, models_dir=MODELS, *, pose_filename="rtmpose-s.onnx"):
        super().__init__(models_dir)
        self.pose = open_pose_session(models_dir / pose_filename)
        _, _, self.pose_height, self.pose_width = self.pose.get_inputs()[0].shape

    def infer(self, frame):
        boxes = self.boxes(frame)
        if not len(boxes):
            return boxes, np.empty((0, 17, 2)), np.empty((0, 17))
        points, scores = self.joints(frame, boxes)
        return boxes, points, scores

    def joints(self, frame, boxes):
        """각 사람을 모델 입력 크기로 잘라 추론한 뒤 원본 좌표로 복원한다."""
        pose_w, pose_h = self.pose_width, self.pose_height
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        sizes = boxes[:, 2:] - boxes[:, :2]
        crop_widths = 1.25 * np.maximum(sizes[:, 0], sizes[:, 1] * pose_w / pose_h)
        scales = pose_w / crop_widths
        offsets = np.array([pose_w / 2, pose_h / 2]) - centers * scales[:, None]
        crops = []
        for scale, (dx, dy) in zip(scales, offsets):
            affine = np.array([[scale, 0, dx], [0, scale, dy]], np.float32)
            crops.append(cv2.warpAffine(frame, affine, (pose_w, pose_h)))
        blob = cv2.dnn.blobFromImages(crops, mean=(123.675, 116.28, 103.53), swapRB=True)
        blob /= np.array([58.395, 57.12, 57.375], np.float32)[None, :, None, None]
        xs, ys = self.pose.run(["simcc_x", "simcc_y"], {"input": blob})
        points = np.stack([xs.argmax(axis=2), ys.argmax(axis=2)], axis=2) / 2
        points = (points - offsets[:, None, :]) / scales[:, None, None]
        scores = (xs.max(axis=2) + ys.max(axis=2)) / 2
        height, width = frame.shape[:2]
        inside = ((points >= 0) & (points < [width, height])).all(axis=2)
        return points, np.where(inside, scores, 0)


@dataclass
class WristHistory:
    recent: deque = field(default_factory=lambda: deque(maxlen=3))
    samples: deque = field(default_factory=deque)

    def clear(self):
        self.recent.clear()
        self.samples.clear()

    def observe(self, now, point, threshold):
        if point is None:
            self.clear()
            return None
        if self.recent and not 0 < now - self.recent[-1][0] <= WINDOW_SEC:
            self.clear()
        self.recent.append((now, point))
        if len(self.recent) < self.recent.maxlen:
            return None
        # 한 프레임의 잘못된 관절 좌표를 작은 필기 획으로 세지 않는다.
        point = np.median([position for _, position in self.recent], axis=0)
        while self.samples and now - self.samples[0][0] > WINDOW_SEC:
            self.samples.popleft()
        if self.samples:
            previous_time, previous_point = self.samples[-1]
            alpha = -np.expm1(-(now - previous_time) / 0.08)
            point = previous_point + alpha * (point - previous_point)
        self.samples.append((now, point))
        if now - self.samples[0][0] < MIN_OBSERVATION_SEC:
            return None
        distance = max(np.linalg.norm(point - old) for _, old in self.samples)
        return int(distance >= threshold)


@dataclass
class PersonTrack:
    box: np.ndarray
    last_seen: float
    wrists: tuple = field(default_factory=lambda: (WristHistory(), WristHistory()))

    def clear_motion(self):
        for wrist in self.wrists:
            wrist.clear()

    def observe(self, now, points, scores, threshold, min_pixels=DEFAULT_MIN_PIXELS,
                *, arm_states=(1, 1)):
        # 어깨선 방향과 길이로 좌표계를 정해 몸의 평행이동과 화면 배율을 보정한다.
        shoulder = points[6] - points[5]
        width = np.linalg.norm(shoulder)
        reliable = min(scores[5], scores[6]) >= MIN_SCORE and width >= 16
        positions = [None, None]
        if reliable:
            axis = shoulder / width
            axes = np.array([axis, [-axis[1], axis[0]]])
            center = (points[5] + points[6]) / 2
            for side, joint in enumerate((9, 10)):
                if scores[joint] >= MIN_SCORE:
                    positions[side] = axes @ (points[joint] - center) / width
        limit = max(threshold, min_pixels / max(width, 1.0))
        states = []
        for history, point, pose_state in zip(self.wrists, positions, arm_states):
            if pose_state == 1:
                states.append(history.observe(now, point, limit))
            else:
                # 자세가 맞지 않거나 가려진 팔의 이전 움직임을 필기로 이어가지 않는다.
                history.clear()
                states.append(pose_state)
        if 1 in states:
            return 1
        return 0 if states == [0, 0] else None


class PeopleTracker:
    """한 프레임 안에서 같은 ID를 두 검출에 주지 않는다. 미검출 중에는 동작 이력을 끊는다."""

    def __init__(self, movement=DEFAULT_MOVEMENT, min_pixels=DEFAULT_MIN_PIXELS, *,
                 track_timeout=TRACK_TIMEOUT_SEC):
        self.tracks = {}
        self.next_id = 1
        self.movement = movement
        self.min_pixels = min_pixels
        self.track_timeout = track_timeout

    def track_boxes(self, boxes, now):
        """사람 박스와 추적 번호를 대응시킨다."""
        self.tracks = {i: t for i, t in self.tracks.items() if now - t.last_seen < self.track_timeout}
        ids = list(self.tracks)
        matches = {}
        if ids and len(boxes):
            old = np.array([self.tracks[i].box for i in ids])
            cross = (np.minimum(old[:, None, 2:], boxes[:, 2:]) -
                     np.maximum(old[:, None, :2], boxes[:, :2])).clip(0).prod(axis=2)
            areas = (old[:, 2:] - old[:, :2]).prod(axis=1)
            new_areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
            iou = cross / np.maximum(areas[:, None] + new_areas - cross, 1)
            cost = np.where(iou >= 0.25, 1 - iou, 100.0)
            old_idx, new_idx = linear_sum_assignment(cost)
            matches = {j: ids[i] for i, j in zip(old_idx, new_idx) if cost[i, j] < 1}

        for ident in set(ids) - set(matches.values()):
            self.tracks[ident].clear_motion()
        result = []
        for j, box in enumerate(boxes):
            if j not in matches:
                ident = self.next_id
                self.next_id += 1
                self.tracks[ident] = PersonTrack(box, now)
            else:
                ident = matches[j]
            track = self.tracks[ident]
            track.box, track.last_seen = box, now
            result.append(ident)
        return result

    def update(self, boxes, points, scores, now, *, pose_states=None):
        """pose_states가 있으면 각 팔의 필기 자세와 그 팔의 이동 기록을 함께 평가한다."""
        ids = self.track_boxes(boxes, now)
        result = []
        for j, ident in enumerate(ids):
            track = self.tracks[ident]
            arm_states = (1, 1) if pose_states is None else pose_states[j]
            state = track.observe(now, points[j], scores[j], self.movement, self.min_pixels,
                                  arm_states=arm_states)
            result.append((ident, state))
        return result

"""RTMW 손가락 관절로 쥐는 모양과 쓰기 위치를 함께 판정한다."""

from dataclasses import dataclass

import cv2
import numpy as np


HAND_STARTS = (91, 112)
HAND_POINTS = 21
KEYPOINT_CONFIDENCE = 0.24
HAND_MODEL_FILENAME = "writing_grip.npz"
ANGLE_MODEL_FILENAME = "writing_grip_angles.npz"
DATASET_MODEL_FILENAME = "writing_grip_dataset.npz"
GRIP_GRACE_SEC = 0.40
RELEASE_CONFIRM_SEC = 0.15


DISTANCES = (
    (4, 8), (4, 12), (4, 16), (4, 20), (8, 12), (8, 16), (8, 20),
    (0, 4), (0, 8), (0, 12), (0, 16), (0, 20),
    (5, 8), (9, 12), (13, 16), (17, 20),
    (5, 6), (6, 8), (9, 10), (10, 12), (13, 14), (14, 16),
)


def hand_crop(frame, points, confidence):
    good = points[(confidence >= KEYPOINT_CONFIDENCE) & np.isfinite(points).all(axis=1)]
    if len(good) < 5:
        return None
    size = max(64.0, 2.1 * float(np.ptp(good, axis=0).max()))
    center = (good.min(axis=0) + good.max(axis=0)) / 2
    scale = 116 / size
    affine = np.array([[scale, 0, 58 - scale * center[0]],
                       [0, scale, 58 - scale * center[1]]], dtype=np.float32)
    return cv2.warpAffine(frame, affine, (116, 116), borderMode=cv2.BORDER_REPLICATE)


def grip_features(points, confidence):
    points = np.asarray(points)
    visible = (confidence >= KEYPOINT_CONFIDENCE) & np.isfinite(points).all(axis=1)
    if visible.sum() < 8 or not visible[[0, 9]].all():
        return None
    scale = np.linalg.norm(points[0] - points[9])
    if scale < 6:
        return None
    first, second = np.array(DISTANCES).T
    valid = visible[first] & visible[second]
    features = np.zeros(len(DISTANCES), dtype=float)
    features[valid] = np.linalg.norm(points[first[valid]] - points[second[valid]], axis=1) / scale
    return np.concatenate((features, valid.astype(float)))


def writing_position(joints, confidence, hand, side, box, visible=None):
    """손의 높이를 가까운 어깨·팔꿈치와 비교한다."""
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if visible is not None and not visible[[0, 9]].all():
        if visible.sum() < 5:
            return False
        wrist_x, wrist_y = np.median(hand[visible], axis=0)
    else:
        wrist_x, wrist_y = (hand[0] + hand[9]) / 2
    if not (left - 0.15 * width <= wrist_x <= right + 0.15 * width
            and top + 0.47 * height <= wrist_y <= bottom + 0.15 * height):
        return False
    shoulder, elbow = 5 + side, 7 + side
    if confidence[shoulder] >= 0.40 and wrist_y < joints[shoulder, 1] + 0.14 * width:
        return False
    if confidence[elbow] >= 0.40 and wrist_y < joints[elbow, 1] - 0.24 * width:
        return False
    return True


def classify_writing(grip_scores, positions, threshold):
    return int(any(in_position and score is not None and score >= threshold
                   for score, in_position in zip(grip_scores, positions)))


class GripHistory:
    """각 사람의 양손을 따로 보고, 짧게 불확실한 판정만 유지한다."""

    def __init__(self, threshold, *, grace_sec=GRIP_GRACE_SEC):
        self.threshold = threshold
        self.grace_sec = grace_sec
        self.empty_threshold = max(0.0, threshold - 0.28)
        self.confirmed = {}
        self.empty_since = {}

    def update(self, ids, grip_scores, positions, timestamp):
        confirmed = {}
        empty_since = {}
        labels = []
        for ident, scores, locations in zip(ids, grip_scores, positions):
            writing = False
            for side, (score, in_position) in enumerate(zip(scores, locations)):
                key = ident, side
                if in_position is False:
                    continue
                recent = (self.grace_sec > 0 and key in self.confirmed
                          and timestamp - self.confirmed[key] <= self.grace_sec)
                is_empty = score is not None and score <= self.empty_threshold
                if is_empty:
                    start = self.empty_since.get(key, timestamp)
                    if recent and timestamp - start < RELEASE_CONFIRM_SEC:
                        empty_since[key] = start
                        confirmed[key] = self.confirmed[key]
                elif in_position is True and score is not None and score >= self.threshold:
                    confirmed[key] = timestamp
                elif recent:
                    confirmed[key] = self.confirmed[key]
                writing |= key in confirmed
            labels.append(int(writing))
        self.confirmed = confirmed
        self.empty_since = empty_since
        return labels


@dataclass(frozen=True)
class GripModel:
    weights: np.ndarray
    bias: float
    threshold: float
    use_geometry: bool
    center: np.ndarray
    scale: np.ndarray
    image_size: int | None = None
    average_flip: bool = True

    def score(self, embeddings, geometry):
        features = np.asarray(embeddings) * 12
        if self.use_geometry:
            normalized = 0.20 * np.clip((geometry - self.center) / self.scale, -6, 6)
            features = np.column_stack((features, normalized))
        logit = np.clip(features @ self.weights + self.bias, -60, 60)
        return 1 / (1 + np.exp(-logit))

    @classmethod
    def load(cls, model_dir):
        candidates = (model_dir / DATASET_MODEL_FILENAME, model_dir / ANGLE_MODEL_FILENAME,
                      model_dir / HAND_MODEL_FILENAME)
        path = next((file for file in candidates if file.is_file()), candidates[-1])
        with np.load(path, allow_pickle=False) as state:
            image_size = int(state["image_size"]) if "image_size" in state else None
            average_flip = bool(state["average_flip"]) if "average_flip" in state else True
            return cls(state["weights"], float(state["bias"]), float(state["threshold"]),
                       bool(state["geometry"]), state["grip_center"], state["grip_scale"],
                       image_size, average_flip)

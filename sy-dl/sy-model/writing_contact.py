"""손과 가까운 장면 및 팔 자세로 필기 여부를 판정한다."""

from dataclasses import dataclass

import numpy as np

from writing_hands import DISTANCES, grip_features


CONTACT_MODEL_FILENAME = "writing_contact.npz"
BODY_CONFIDENCE = 0.38


def contact_features(joints, confidence, hand, scores, side, box, visible):
    """얼굴, 어깨, 팔꿈치에 대한 손 위치와 잡는 모양을 정규화한다."""
    palm_indices = [0, 5, 9, 13, 17]
    palm_points = hand[palm_indices][visible[palm_indices]]
    palm = np.mean(palm_points if len(palm_points) else hand[visible], axis=0)
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if not (left - .18 * width <= palm[0] <= right + .18 * width
            and top + .34 * height <= palm[1] <= bottom + .20 * height):
        return None

    shoulders = joints[5:7]
    shoulder_width = np.linalg.norm(shoulders[1] - shoulders[0])
    reliable_shoulders = (confidence[5:7] >= BODY_CONFIDENCE).all() and shoulder_width >= 12
    scale = shoulder_width if reliable_shoulders else max(.52 * width, 12)
    nose, shoulder, elbow = 0, 5 + side, 7 + side
    if reliable_shoulders and palm[1] < shoulders.mean(axis=0)[1] - .10 * scale:
        return None

    # 양손에 같은 기준을 사용한다. 몸까지의 가로 거리는 손잡이 방향과 무관하다.
    anchors = np.array([nose, shoulder, elbow])
    valid = confidence[anchors] >= BODY_CONFIDENCE
    offset = (palm - joints[anchors]) / scale
    offset[~valid] = 0
    offset[:, 0] = np.abs(offset[:, 0])
    shape = grip_features(hand, scores)
    if shape is None:
        shape = np.zeros(len(DISTANCES) * 2)
    return np.concatenate((offset.ravel(), valid, [(palm[1] - top) / height], shape))


@dataclass(frozen=True)
class NonWritingExamples:
    images: np.ndarray
    locations: np.ndarray
    location_scale: np.ndarray
    radius: float
    strengths: np.ndarray

    def similarities(self, embeddings, pose):
        # EfficientNet 임베딩은 단위 길이로 정규화되어 있다.
        image_distance = np.maximum(2 - 2 * (embeddings @ self.images.T), 0)
        locations = pose[:, :len(self.location_scale)] * self.location_scale
        location_distance = np.square(locations[:, None] - self.locations).sum(axis=-1)
        distance = image_distance + location_distance
        return np.square(np.maximum(1 - distance / self.radius**2, 0))


@dataclass(frozen=True)
class WritingContactModel:
    image_weights: np.ndarray
    pose_weights: np.ndarray
    bias: float
    threshold: float
    non_writing: NonWritingExamples | None = None

    @classmethod
    def load(cls, model_dir):
        path = model_dir / CONTACT_MODEL_FILENAME
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as state:
            examples = None
            if "non_writing_images" in state:
                examples = NonWritingExamples(
                    state["non_writing_images"], state["non_writing_locations"],
                    state["non_writing_location_scale"], float(state["non_writing_radius"]),
                    state["non_writing_strengths"],
                )
            return cls(state["image_weights"], state["pose_weights"],
                       float(state["bias"]), float(state["threshold"]), examples)

    def score(self, embeddings, pose):
        logits = embeddings @ self.image_weights + pose @ self.pose_weights + self.bias
        if self.non_writing is not None:
            logits -= self.non_writing.similarities(embeddings, pose) @ self.non_writing.strengths
        return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))

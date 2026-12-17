"""Motion and three-model writing decision weights for the webcam."""

from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from math import log
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from writing_feedback import FEATURE_COUNT
from writing_pose import WritingPose
from writing_pose_fusion import MarginScale, PoseFusion


BUNDLE_NAME = "writing_live_fusion.npz"
DECISION_THRESHOLD = 0.35
DECISION_LOGIT = log(DECISION_THRESHOLD / (1 - DECISION_THRESHOLD))
POSE_FILES = ("rtmpose-m-384x288.onnx", "rtmw-m-256x192.onnx")
ARM_FIELDS = ("center", "scale", "support", "dual", "gamma", "offset")


@dataclass(frozen=True)
class LiveDecision:
    weights: np.ndarray
    bias: float

    def __post_init__(self):
        if self.weights.shape != (FEATURE_COUNT + 3,) or not np.isfinite(self.weights).all():
            raise ValueError("결합 모델의 판정 가중치 형식을 확인하세요.")
        if not np.isfinite(self.bias):
            raise ValueError("결합 모델의 편향값 형식을 확인하세요.")

    def predict(self, motion, votes):
        if motion is None:
            return int(votes[2])
        features = np.concatenate((motion, votes))
        logit = self.bias + features @ self.weights
        return int(logit >= DECISION_LOGIT)


@dataclass(frozen=True)
class HandDecision:
    support_vectors_: np.ndarray
    dual: np.ndarray
    gamma: float
    intercept: float

    def decision_function(self, features):
        squared_distances = ((features[:, None, :] - self.support_vectors_) ** 2).sum(axis=2)
        return np.exp(-self.gamma * squared_distances) @ self.dual + self.intercept


def fit_live_decision(motion, votes, expected, intervals):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if set(expected) != {0, 1}:
        raise ValueError("결합 모델 학습에 필기와 비필기 정답이 모두 필요합니다.")
    features = np.column_stack((motion, votes))
    group_counts = Counter(intervals)
    class_intervals = {label: len(set(intervals[expected == label])) for label in (0, 1)}
    weights = np.array([1 / (group_counts[i] * class_intervals[y]) for i, y in zip(intervals, expected)])
    weights /= weights.mean()
    scaler = StandardScaler().fit(features, sample_weight=weights)
    classifier = LogisticRegression().fit(scaler.transform(features), expected, sample_weight=weights)
    coefficients = classifier.coef_[0] / scaler.scale_
    return LiveDecision(coefficients, float(classifier.intercept_[0] - scaler.mean_ @ coefficients))


def pack_pose(model):
    state = {f"arm_{name}": getattr(model.arm, name) for name in ARM_FIELDS}
    state.update(
        visual_scale=(model.visual.threshold, model.visual.spread),
        arm_score_scale=(model.arm_scale.threshold, model.arm_scale.spread),
        cutoff=model.cutoff,
    )
    head = model.hand
    if head is not None:
        dual, intercept = ((head.dual, head.intercept) if isinstance(head, HandDecision)
                           else (head.dual_coef_[0], head.intercept_[0]))
        state.update(
            hand_center=model.hand_center, hand_spread=model.hand_spread,
            hand_scale=(model.hand_scale.threshold, model.hand_scale.spread),
            hand_support=head.support_vectors_, hand_dual=dual,
            hand_gamma=head.gamma, hand_intercept=intercept,
        )
    return state


def unpack_pose(state):
    model = PoseFusion()
    model.arm = WritingPose(**{name: state[f"arm_{name}"] for name in ARM_FIELDS})
    model.visual = MarginScale(*state["visual_scale"])
    model.arm_scale = MarginScale(*state["arm_score_scale"])
    model.cutoff = float(state["cutoff"])
    model.hand = None
    if "hand_support" in state:
        model.hand = HandDecision(state["hand_support"], state["hand_dual"], float(state["hand_gamma"]),
                                  float(state["hand_intercept"]))
        model.hand_center = state["hand_center"]
        model.hand_spread = state["hand_spread"]
        model.hand_scale = MarginScale(*state["hand_scale"])
    return model


def checkpoint_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save_bundle(checkpoint, body, whole, decision):
    path = checkpoint.with_name(BUNDLE_NAME)
    state = dict(image_sha256=checkpoint_hash(checkpoint), decision_weights=decision.weights,
                 decision_bias=decision.bias)
    for name, pose in (("body", body), ("whole", whole)):
        state.update({f"{name}_{key}": value for key, value in pack_pose(pose).items()})
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temporary_path = Path(stream.name)
            np.savez_compressed(stream, **state)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def load_bundle(checkpoint):
    path = checkpoint.with_name(BUNDLE_NAME)
    if not path.is_file():
        raise FileNotFoundError(f"선택한 EfficientNet-B0에 맞는 결합 모델이 없습니다: {path}")
    with np.load(path, allow_pickle=False) as state:
        if state["image_sha256"].item() != checkpoint_hash(checkpoint):
            raise ValueError("EfficientNet-B0 체크포인트와 결합 모델의 학습 버전이 다릅니다.")
        models = [
            unpack_pose({key[len(prefix):]: state[key] for key in state.files if key.startswith(prefix)})
            for prefix in ("body_", "whole_")
        ]
        decision = LiveDecision(state["decision_weights"], float(state["decision_bias"]))
    return models[0], models[1], decision

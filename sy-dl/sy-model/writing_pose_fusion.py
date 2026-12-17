"""필기 사진으로 학습한 자세 점수를 EfficientNet 이미지 점수와 결합한다."""

from dataclasses import dataclass
import numpy as np
from sklearn.svm import OneClassSVM

from writing_pose import WritingPose, arm_features


HAND_KEYPOINTS = ([91, 112], [112, 133])
REQUIRED_HAND_POINTS = [0, 4, 5, 6, 8, 9, 10, 12]


def hand_features(points, confidence):
    if not (confidence[REQUIRED_HAND_POINTS] >= 0.3).all():
        return None
    if not np.isfinite(points[REQUIRED_HAND_POINTS]).all():
        return None
    palm = np.linalg.norm(points[9] - points[0])
    if palm < 8:
        return None

    def distance(a, b):
        return np.linalg.norm(points[a] - points[b]) / palm

    def bend(a, b, c):
        first, second = points[a] - points[b], points[c] - points[b]
        return float(first @ second / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-6))

    return np.array([
        distance(4, 8), distance(4, 12), distance(0, 8), distance(0, 12),
        bend(5, 6, 8), bend(9, 10, 12),
    ])


def collect_pose_features(joints, confidence, include_hands):
    both_arms = arm_features(joints, confidence)
    hands = [None, None]
    if include_hands:
        hands = [
            hand_features(joints[start:end], confidence[start:end])
            for start, end in HAND_KEYPOINTS
        ]
    return both_arms, hands


def combine_arm_margins(arms, hands):
    # 같은 쪽 손만 해당 팔의 점수에 반영한다. 필기 후보가 강한 쪽을 사용한다.
    margins = [
        arm + 0.25 * (hand if hand is not None else 0)
        for arm, hand in zip(arms, hands) if arm is not None
    ]
    return max(margins, default=None)


def quantile_threshold(values):
    return float(np.quantile(values, 0.10, method="lower"))


@dataclass(frozen=True)
class MarginScale:
    threshold: float
    spread: float

    @classmethod
    def fit(cls, scores, threshold=None):
        low, high = np.quantile(scores, [0.25, 0.75])
        return cls(quantile_threshold(scores) if threshold is None else threshold,
                   max(float(high - low), 0.01))

    def normalize(self, score):
        if score is None:
            return None
        return float(np.clip((score - self.threshold) / self.spread, -3.0, 3.0))


@dataclass(frozen=True)
class PoseSample:
    visual_score: float
    joints: np.ndarray
    confidence: np.ndarray
    family: str


class PoseFusion:
    @classmethod
    def fit(cls, train, calibration, visual_threshold, *, include_hands):
        model = cls()
        model.include_hands = include_hands
        poses = [(sample.family, *collect_pose_features(sample.joints, sample.confidence, include_hands))
                 for sample in train]
        arm_features_by_family = [(family, arms) for family, arms, _ in poses if arms is not None]
        if len(arm_features_by_family) < 3:
            raise ValueError("양팔 관절이 확인되는 학습용 필기 사진이 부족합니다.")
        model.arm = WritingPose.fit(
            np.stack([arms for _, arms in arm_features_by_family]),
            np.array([family for family, _ in arm_features_by_family]),
        )
        model.visual = MarginScale.fit([sample.visual_score for sample in calibration], visual_threshold)

        usable_arms = []
        for sample in calibration:
            scores = model.arm.score_arms(sample.joints, sample.confidence)
            visible = [score for score in scores if score is not None]
            if visible:
                usable_arms.append(max(visible))
        if len(usable_arms) < 3:
            raise ValueError("팔 관절이 확인되는 기준점 계산용 필기 사진이 부족합니다.")
        model.arm_scale = MarginScale.fit(usable_arms)

        model.hand = None
        hand_count = 0
        if include_hands:
            hand_samples = [hand for _, _, hands in poses for hand in hands if hand is not None]
            hand_count = len(hand_samples)
            if hand_count < 6:
                raise ValueError("손가락 관절이 보이는 학습용 손 샘플이 부족합니다.")
            features = np.stack(hand_samples)
            model.hand_center = np.median(features, axis=0)
            low, high = np.quantile(features, [0.25, 0.75], axis=0)
            model.hand_spread = np.maximum(high - low, 0.10)
            normalized = (features - model.hand_center) / model.hand_spread
            variance = normalized.var()
            gamma = 1 / (normalized.shape[1] * variance) if variance > 0 else 1.0
            model.hand = OneClassSVM(nu=0.1, gamma=float(gamma)).fit(normalized)
            hand_scores = [
                model.hand_score(hand)
                for sample in calibration
                for hand in collect_pose_features(sample.joints, sample.confidence, True)[1]
                if hand is not None
            ]
            if len(hand_scores) < 3:
                raise ValueError("손가락 관절이 보이는 기준점 계산용 손 샘플이 부족합니다.")
            model.hand_scale = MarginScale.fit(hand_scores)

        fused = []
        for sample in calibration:
            value, _, _ = model.combined_score(sample.visual_score, sample.joints, sample.confidence)
            if value is not None:
                fused.append(value)
        model.cutoff = quantile_threshold(fused)
        model.training_arms = len(arm_features_by_family)
        model.training_hands = hand_count
        return model

    def hand_score(self, features):
        normalized = (features - self.hand_center) / self.hand_spread
        return float(self.hand.decision_function(normalized[None, :])[0])

    def combined_score(self, visual_score, joints, confidence):
        arms = [self.arm_scale.normalize(score) for score in self.arm.score_arms(joints, confidence)]
        hands = [None, None]
        if self.hand is not None:
            _, features = collect_pose_features(joints, confidence, True)
            hands = [
                self.hand_scale.normalize(self.hand_score(hand)) if hand is not None and arm is not None else None
                for hand, arm in zip(features, arms)
            ]
        margin = combine_arm_margins(arms, hands)
        if margin is None:
            return None, False, False
        return self.visual.normalize(visual_score) + 0.5 * margin, True, any(hand is not None for hand in hands)

    def predict(self, visual_score, joints, confidence):
        score, used_pose, used_hand = self.combined_score(visual_score, joints, confidence)
        if score is None:
            return int(visual_score >= self.visual.threshold), used_pose, used_hand
        return int(score >= self.cutoff), used_pose, used_hand

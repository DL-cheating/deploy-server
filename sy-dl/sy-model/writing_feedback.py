"""짧은 관절 시퀀스에 영상 정답으로 학습한 필기 판정기를 적용한다."""

from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from wrist_motion import DEFAULT_MIN_PIXELS, DEFAULT_MOVEMENT, MIN_SCORE, MODELS, WINDOW_SEC


MODEL = MODELS / "writing_feedback.npz"
FEATURE_COUNT = 8
TRAVEL_INDEX = 5


def aligned_pose(points, scores):
    shoulder = points[6] - points[5]
    width = float(np.linalg.norm(shoulder))
    if not np.isfinite(width) or width < 16 or not np.all(scores[5:7] >= MIN_SCORE):
        return None
    across = shoulder / width
    down = np.array([-across[1], across[0]])
    if down[1] < 0:
        down *= -1
    center = (points[5] + points[6]) / 2
    aligned = ((points - center) @ np.column_stack((across, down))) / width
    aligned[~(scores >= MIN_SCORE)] = np.nan
    return aligned, width


class WritingFeatures:
    def __init__(self):
        self.tracks = {}

    def update(self, states, points, scores, now):
        active = {ident for ident, _ in states}
        self.tracks = {ident: history for ident, history in self.tracks.items() if ident in active}
        return [self.observe(ident, joints, confidence, now)
                for (ident, _), joints, confidence in zip(states, points, scores)]

    def observe(self, ident, points, scores, now):
        pose = aligned_pose(points, scores)
        if pose is None:
            self.tracks.pop(ident, None)
            return None
        aligned, width = pose
        history = self.tracks.setdefault(ident, deque())
        while history and now - history[0][0] > WINDOW_SEC:
            history.popleft()
        history.append((now, aligned[[0, 7, 8, 9, 10]]))
        if len(history) < 3:
            return None
        samples = np.array([sample for _, sample in history])
        nose = samples[:, 0, 1]
        nose = nose[np.isfinite(nose)]
        if len(nose) < 3:
            return None

        arms = []
        for side in range(2):
            trace = samples[:, [1 + side, 3 + side]]
            visible = np.isfinite(trace).all(axis=(1, 2))
            if not visible[-1] or visible.sum() < 3:
                continue
            trace = trace[visible]
            elbow, wrist = np.median(trace, axis=0)
            travel = np.ptp(trace[:, 1], axis=0)
            forearm = np.ptp(trace[:, 1] - trace[:, 0], axis=0)
            arms.append((wrist[1], elbow[1], wrist[1] - elbow[1], abs(wrist[0]),
                         np.linalg.norm(travel), travel[1], np.linalg.norm(forearm)))
        if not arms:
            return None
        # 낮게 보이는 손 중에서 가장 움직인 손의 자세와 이동량을 함께 사용한다.
        desk_y = max(arm[0] for arm in arms)
        working_arm = max((arm for arm in arms if arm[0] >= desk_y - .25), key=lambda arm: arm[4])
        return np.array([np.median(nose), *working_arm]), width


class FeedbackModel:
    def __init__(self, weights, bias):
        self.weights = np.asarray(weights, dtype=float)
        self.bias = float(bias)
        if self.weights.shape != (FEATURE_COUNT,) or not np.isfinite(self.weights).all() or not np.isfinite(self.bias):
            raise ValueError("영상 학습 모델의 가중치 형식을 확인하세요.")

    @classmethod
    def load(cls, path=MODEL):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["weights"], data["bias"])

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            np.savez(file, weights=self.weights, bias=self.bias)
        Path(file.name).replace(path)

    def predict(self, sample, movement=DEFAULT_MOVEMENT, min_pixels=DEFAULT_MIN_PIXELS):
        if sample is None:
            return None
        features, width = sample
        threshold = max(movement, min_pixels / width)
        return int(features[TRAVEL_INDEX] >= threshold and features @ self.weights + self.bias >= 0)


class FeedbackTracker:
    def __init__(self, model, movement, min_pixels):
        self.model = model
        self.features = WritingFeatures()
        self.movement, self.min_pixels = movement, min_pixels

    @classmethod
    def load_if_available(cls, movement, min_pixels):
        return cls(FeedbackModel.load(), movement, min_pixels) if MODEL.is_file() else None

    def update(self, states, points, scores, now):
        samples = self.features.update(states, points, scores, now)
        return [(ident, self.model.predict(sample, self.movement, self.min_pixels))
                for (ident, _), sample in zip(states, samples)]

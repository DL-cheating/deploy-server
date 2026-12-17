"""최근 판정 박스를 지연 없는 카메라 미리보기에 맞춘다."""

import cv2
import numpy as np


class LiveLabels:
    def __init__(self, *, max_age=1.5):
        self.tracks = []
        self.updated = 0.0
        self.previous = None
        self.max_age = max_age

    @staticmethod
    def small_gray(frame):
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = image.shape
        if width > 480:
            image = cv2.resize(image, (480, round(height * 480 / width)), interpolation=cv2.INTER_AREA)
        return image

    def reset(self, frame, boxes, labels, timestamp):
        self.tracks = []
        self.updated = timestamp
        self.previous = self.small_gray(frame)
        height, width = self.previous.shape
        ratio = np.array([width / frame.shape[1], height / frame.shape[0]], dtype=np.float32)
        for box, label in zip(boxes, labels):
            scaled = np.asarray(box, dtype=np.float32) * np.tile(ratio, 2)
            left, top, right, bottom = scaled.round().astype(int).clip(0, [width, height, width, height])
            region = self.previous[top:bottom, left:right]
            if min(region.shape) < 8:
                continue
            points = cv2.goodFeaturesToTrack(region, maxCorners=14, qualityLevel=0.03, minDistance=4)
            if points is not None and len(points) >= 3:
                points = points.reshape(-1, 2) + np.array([left, top], dtype=np.float32)
                self.tracks.append((scaled, label, points))

    def position(self, frame, timestamp):
        if not self.tracks or timestamp - self.updated > self.max_age:
            self.tracks = []
            return [], []
        gray = self.small_gray(frame)
        old_points = np.concatenate([points for _, _, points in self.tracks])
        new_points, found, errors = cv2.calcOpticalFlowPyrLK(self.previous, gray, old_points, None)
        self.previous = gray
        tracks = []
        if new_points is not None and found is not None and errors is not None:
            offset = 0
            for box, label, points in self.tracks:
                end = offset + len(points)
                candidates = new_points[offset:end].reshape(-1, 2)
                good = ((found[offset:end].ravel() == 1) & (errors[offset:end].ravel() < 35)
                        & np.isfinite(candidates).all(axis=1))
                offset = end
                if good.sum() < 3:
                    continue
                shifts = candidates[good] - points[good]
                shift = np.median(shifts, axis=0)
                inliers = np.linalg.norm(shifts - shift, axis=1) <= 3
                if inliers.sum() < 3 or not np.all(np.abs(shift) <= (box[2:] - box[:2]) * 0.50):
                    continue
                tracks.append((box + np.tile(shift, 2), label, candidates[good][inliers]))
        self.tracks = tracks
        ratio = np.array([frame.shape[1] / gray.shape[1], frame.shape[0] / gray.shape[0]])
        boxes = [
            (box * np.tile(ratio, 2)).round().astype(int).clip(0, [frame.shape[1], frame.shape[0]] * 2)
            for box, _, _ in tracks
        ]
        return boxes, [label for _, label, _ in tracks]

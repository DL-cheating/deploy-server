"""전체 영상, 사람의 머리 주변, 원본 영상 타일에서 얼굴을 찾는다."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from test_glasses import GlassesPredictor
from wrist_motion import BodyPose, MAX_PEOPLE, PersonDetector


FACE_SCORE = .64


def upper_region(box, frame_size):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    image_height, image_width = frame_size
    return (max(0, round(left - .10 * width)), max(0, round(top - .09 * height)),
            min(image_width, round(right + .10 * width)),
            min(image_height, round(top + .69 * height)))


def face_center(box):
    left, top, right, bottom = box
    return (left + right) / 2, (top + bottom) / 2


def contains(region, face):
    x, y = face_center(face)
    left, top, right, bottom = region
    return left <= x < right and top <= y < bottom


def covered_regions(regions, faces):
    if not regions or not faces:
        return set()
    invalid_cost = 10.0
    costs = np.full((len(regions), len(faces)), invalid_cost)
    for i, (left, top, right, bottom) in enumerate(regions):
        center_x = (left + right) / 2
        head_y = top + .36 * (bottom - top)
        for j, face in enumerate(faces):
            if contains(regions[i], face):
                x, y = face_center(face)
                costs[i, j] = abs(x - center_x) / (right - left) + abs(y - head_y) / (bottom - top)
    people, detections = linear_sum_assignment(costs)
    return {i for i, j in zip(people, detections) if costs[i, j] < invalid_cost}


def overlaps_face(first, second):
    l1, t1, r1, b1 = first
    l2, t2, r2, b2 = second
    intersection = max(0, min(r1, r2) - max(l1, l2)) * max(0, min(b1, b2) - max(t1, t2))
    smaller = min((r1 - l1) * (b1 - t1), (r2 - l2) * (b2 - t2))
    return intersection >= .5 * smaller


class GroupGlassesPredictor(GlassesPredictor):
    def __init__(self, models_dir, *, enhanced=True):
        super().__init__(models_dir)
        self.detector.setScoreThreshold(FACE_SCORE)
        self.enhanced = enhanced
        detector = BodyPose if enhanced else PersonDetector
        self.person_detector = detector(models_dir / "wrist")

    def detect_faces(self, image, max_side=1280, retry=True):
        candidates = sorted(self.face_detections(image, max_side), key=lambda result: -result[1])
        faces = [box for box, score in candidates if score >= .76][:MAX_PEOPLE]
        if len(faces) == MAX_PEOPLE:
            return faces

        people = self.person_detector.boxes(image)
        regions = [upper_region(box, image.shape[:2]) for box in people]
        for box, score in candidates:
            if len(faces) == MAX_PEOPLE:
                break
            if score >= .76 or any(overlaps_face(box, other) for other in faces):
                continue
            if any(contains(region, box) for region in regions):
                faces.append(box)
            else:
                # 앞뒤 사람이 사람 검출에서 하나로 겹쳐도 얼굴 후보를 확대해 확인한다.
                confirmed = self.confirm_face(image, box)
                if confirmed is not None and not any(overlaps_face(confirmed, other) for other in faces):
                    faces.append(confirmed)

        found = covered_regions(regions, faces)
        for i, region in enumerate(regions):
            if len(faces) == MAX_PEOPLE:
                break
            if i in found:
                continue
            box = self.detect_in_region(image, region, faces)
            if box is not None:
                faces.append(box)

        if not faces and retry and min(max_side, max(image.shape[:2])) > 320:
            faces = [box for box, score in self.face_detections(image, 320) if score >= .76]
        if self.enhanced and retry and len(faces) < MAX_PEOPLE:
            self.recover_from_head_pose(image, people, regions, faces)
            if len(faces) < MAX_PEOPLE and max(image.shape[:2]) >= 960:
                self.recover_from_tiles(image, regions, faces)
        return faces[:MAX_PEOPLE]

    def recover_from_head_pose(self, image, people, regions, faces):
        covered = covered_regions(regions, faces)
        missing = [index for index in range(len(people)) if index not in covered]
        if not missing:
            return

        joints, scores = self.person_detector.joints(image, people[missing])
        self.detector.setScoreThreshold(.57)
        try:
            for index, points, confidence in zip(missing, joints, scores):
                if len(faces) == MAX_PEOPLE:
                    break
                head = self.head_search_region(image, people[index], points, confidence)
                if head is None:
                    continue
                center, region, radius, angle = head
                # 확대 비율을 높여 작은 얼굴을 찾고, 옆으로 기운 경우 영상도 바로 세운다.
                rotations = (angle,) if abs(angle) >= 12 else (-24, 24)
                trials = [(288, 0), (384, 0), (224, 0)]
                trials.extend((320, rotation) for rotation in rotations)
                for size, rotation in trials:
                    detections = self.search_crop(image, region, size, rotation)
                    valid = [
                        (box, score) for box, score in detections
                        if np.linalg.norm(np.asarray(face_center(box)) - center) < .40 * radius
                        and not any(overlaps_face(box, other) for other in faces)
                    ]
                    if valid:
                        faces.append(max(valid, key=lambda result: result[1])[0])
                        break
        finally:
            self.detector.setScoreThreshold(FACE_SCORE)

    @staticmethod
    def head_search_region(image, person, points, confidence):
        left, top, right, bottom = person
        width, height = right - left, bottom - top
        head = points[:5]
        visible = (confidence[:5] >= .35) & np.isfinite(head).all(axis=1)
        if not visible.any():
            return None
        center = np.median(head[visible], axis=0)
        if visible[0]:
            center = .65 * head[0] + .35 * center
        x, y = center
        if not (left - .23 * width <= x <= right + .23 * width
                and top - .20 * height <= y <= top + .81 * height):
            return None
        radius = np.clip(max(.40 * width, .37 * height), 35, 145)
        h, w = image.shape[:2]
        region = (max(0, round(x - radius)), max(0, round(y - radius)),
                  min(w, round(x + radius)), min(h, round(y + radius)))
        angle = 0
        if visible[1:3].all():
            dx, dy = head[1] - head[2]
            tilt = np.degrees(np.arctan2(dy, dx))
            angle = np.clip((tilt + 90) % 180 - 90, -35, 35)
        return center, region, radius, angle

    def recover_from_tiles(self, image, regions, faces):
        height, width = image.shape[:2]
        tile_width = int(np.ceil(.58 * width))
        tile_height = int(np.ceil(.63 * height))
        candidates = []
        for top in (0, height - tile_height):
            for left in (0, width - tile_width):
                region = left, top, left + tile_width, top + tile_height
                candidates.extend(self.search_crop(image, region, 1024))

        for box, score in sorted(candidates, key=lambda result: -result[1]):
            if len(faces) == MAX_PEOPLE or score < .70:
                break
            if any(overlaps_face(box, other) for other in faces):
                continue
            if not any(contains(region, box) for region in regions):
                confirmed = self.confirm_face(image, box)
                if confirmed is None or any(overlaps_face(confirmed, other) for other in faces):
                    continue
                box = confirmed
            faces.append(box)

    def search_crop(self, image, region, max_side, angle=0):
        left, top, right, bottom = region
        crop = image[top:bottom, left:right]
        h, w = crop.shape[:2]
        if min(h, w) < 16:
            return []
        if angle:
            rotation = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1)
            crop = cv2.warpAffine(crop, rotation, (w, h), borderMode=cv2.BORDER_REPLICATE)
            inverse = cv2.invertAffineTransform(rotation)
        height, width = image.shape[:2]
        candidates = []
        for (x, y, r, b), score in self.face_detections(crop, max_side, upscale=True):
            bw, bh = r - x, b - y
            if min(bw, bh) < 12 or not .57 <= bw / bh <= 1.75:
                continue
            if not (x > 1 and y > 1 and r < w - 1 and b < h - 1):
                continue
            if angle:
                cx, cy = inverse @ [(x + r) / 2, (y + b) / 2, 1]
                x, y = round(cx - bw / 2), round(cy - bh / 2)
                r, b = x + bw, y + bh
            box = (max(0, x + left), max(0, y + top),
                   min(width, r + left), min(height, b + top))
            candidates.append((box, score))
        return candidates

    def confirm_face(self, image, face):
        left, top, right, bottom = face
        pad_x, pad_y = right - left, bottom - top
        height, width = image.shape[:2]
        x, y = max(0, left - pad_x), max(0, top - pad_y)
        crop = image[y:min(height, bottom + pad_y), x:min(width, right + pad_x)]
        detections = sorted(self.face_detections(crop, 320, upscale=True), key=lambda result: -result[1])
        for (l, t, r, b), _ in detections:
            box = l + x, t + y, r + x, b + y
            if overlaps_face(face, box):
                return box
        return None

    def detect_in_region(self, image, region, existing):
        left, top, right, bottom = region
        if right - left < 8 or bottom - top < 8:
            return None
        crop = image[top:bottom, left:right]
        for side in (360, 480):
            detections = sorted(self.face_detections(crop, side, upscale=True), key=lambda result: -result[1])
            for (l, t, r, b), _ in detections:
                if min(r - l, b - t) < 12 or r - l > .78 * (right - left):
                    continue
                box = l + left, t + top, r + left, b + top
                if not any(overlaps_face(box, other) for other in existing):
                    return box
        return None

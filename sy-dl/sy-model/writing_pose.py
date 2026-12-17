"""필기 사진만으로 학습하는 실험용 자세 모델. train 또는 predict 하위 명령을 사용한다."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from wrist_motion import BodyPose, MIN_SCORE

BASE = Path(__file__).resolve().parent
MODEL = BASE / "models" / "wrist" / "writing_pose.npz"
PHOTOS = BASE / "sy-data" / "images" / "writing"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
ARM_FIELDS = ([0, 1, 4, 5], [2, 3, 6, 7])


def arm_features(joints, scores, side=None):
    arm_joints = slice(7, 11) if side is None else [7 + side, 9 + side]
    if not np.all(scores[5:7] >= MIN_SCORE) or not np.all(scores[arm_joints] >= MIN_SCORE):
        return None
    shoulders = joints[5:7]
    arms = joints[arm_joints]
    if not np.isfinite(shoulders).all() or not np.isfinite(arms).all():
        return None
    across = shoulders[1] - shoulders[0]
    width = np.linalg.norm(across)
    if width < 16:
        return None
    across = across / width
    down = np.array([-across[1], across[0]])
    if down[1] < 0:
        down *= -1
    arms = (arms - shoulders.mean(axis=0)) / width
    return (arms @ np.stack([across, down], axis=1)).ravel()


class WritingPose:
    def __init__(self, center, scale, support, dual, gamma, offset):
        self.center, self.scale = center, scale
        self.support, self.dual = support, dual
        self.gamma, self.offset = float(gamma), float(offset)
        self.arm_kernels = []
        for fields in ARM_FIELDS:
            arm = support[:, fields]
            squared_distances = ((arm[:, None] - arm[None, :]) ** 2).sum(axis=2)
            self.arm_kernels.append(np.exp(-self.gamma * squared_distances))

    def score(self, feature):
        normalized = (feature - self.center) / self.scale
        distances = np.sum((self.support - normalized) ** 2, axis=1)
        return float(np.exp(-self.gamma * distances) @ self.dual - self.offset)

    def predict_joints(self, joints, scores):
        feature = arm_features(joints, scores)
        return None if feature is None else int(self.score(feature) >= 0)

    def score_arms(self, joints, scores):
        """왼팔과 오른팔의 판정 경계까지의 점수를 따로 반환한다."""
        margins = []
        for side, fields in enumerate(ARM_FIELDS):
            feature = arm_features(joints, scores, side)
            if feature is None:
                margins.append(None)
                continue
            normalized = (feature - self.center[fields]) / self.scale[fields]
            distances = ((self.support[:, fields] - normalized) ** 2).sum(axis=1)
            arm_weights = np.exp(-self.gamma * distances) * self.dual
            # 반대 팔의 실시간 위치 대신 학습 모델에 저장된 반대 팔 자세를 대입한다.
            # 여러 학습 자세에서도 일관되게 맞는지 확인한다.
            scores_with_partners = self.arm_kernels[1 - side] @ arm_weights
            margins.append(float(np.quantile(scores_with_partners, 0.875) - self.offset))
        return tuple(margins)

    def predict_arms(self, joints, scores):
        return tuple(None if margin is None else int(margin >= 0) for margin in self.score_arms(joints, scores))

    @classmethod
    def load(cls):
        with np.load(MODEL, allow_pickle=False) as data:
            return cls(**dict(data))

    @classmethod
    def fit(cls, x, families):
        from sklearn.svm import OneClassSVM

        # 팔 순서는 왼팔꿈치, 오른팔꿈치, 왼손목, 오른손목이다.
        mirrored = x.reshape(-1, 4, 2)[:, [1, 0, 3, 2]].copy()
        mirrored[:, :, 0] *= -1
        inputs = np.vstack([x, mirrored.reshape(-1, 8)])
        center = np.median(inputs, axis=0)
        q25, q75 = np.percentile(inputs, [25, 75], axis=0)
        scale = np.maximum(q75 - q25, 0.15)
        normalized = (inputs - center) / scale
        _, inv, counts = np.unique(np.tile(families, 2), return_inverse=True, return_counts=True)
        sample_weights = len(inputs) / (len(counts) * counts[inv])
        gamma = 1 / max(8 * normalized.var(), 1e-6)
        svm = OneClassSVM(nu=0.05, gamma=gamma).fit(normalized, sample_weight=sample_weights)
        return cls(center, scale, svm.support_vectors_, svm.dual_coef_[0], gamma, svm.offset_[0])

    def save(self):
        with NamedTemporaryFile(dir=MODEL.parent, delete=False) as out:
            np.savez(out, center=self.center, scale=self.scale, support=self.support,
                     dual=self.dual, gamma=self.gamma, offset=self.offset)
        Path(out.name).replace(MODEL)


def image_feature(pose, image):
    boxes = pose.boxes(image)
    if not len(boxes):
        return None, "no_person"
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    if len(boxes) > 1 and areas[1] >= 0.5 * areas[0]:
        return None, "ambiguous_person"
    points, scores = pose.joints(image, boxes[:1])
    feature = arm_features(points[0], scores[0])
    return feature, "ok" if feature is not None else "uncertain_arms"


def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def family(path):
    # 01과 05에 같은 시험실 촬영 장면이 반복된다.
    prefix = path.name.split("_")[0]
    return "01+05" if prefix in {"01", "05"} else prefix


def photo_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coeffs = cv2.dct(small)[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(coeffs > np.median(coeffs)).tobytes(), "big")


def train():
    pose = BodyPose()
    rows, usable, features, hashes = [], [], [], []
    for path in sorted(PHOTOS.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        image = read_image(path)
        feat, status = image_feature(pose, image) if image is not None else (None, "unreadable")
        rows.append(dict(image=path.relative_to(PHOTOS).as_posix(), family=family(path),
                         status=status, held_out_candidate="", held_out_score=""))
        if feat is not None:
            usable.append(rows[-1])
            features.append(feat)
            hashes.append(photo_hash(image))

    x = np.asarray(features)
    families = np.array([r["family"] for r in usable])
    if len(x) < 3:
        raise ValueError("관절을 확인할 수 있는 필기 사진이 부족합니다.")
    for group in np.unique(families):
        test = np.flatnonzero(families == group)
        fit = [i for i in np.flatnonzero(families != group)
               if all((hashes[i] ^ hashes[j]).bit_count() > 6 for j in test)]
        if len(fit) < 3:
            continue
        candidate = WritingPose.fit(x[fit], families[fit])
        for j in test:
            score = candidate.score(x[j])
            usable[j].update(held_out_candidate=int(score >= 0), held_out_score=score)
        print(group, "accepted", sum(usable[j]["held_out_candidate"] for j in test), "/", len(test))
    WritingPose.fit(x, families).save()
    out = BASE / "results" / "writing_positive_validation.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"전체 {len(rows)}장 중 {len(x)}장으로 최종 학습. 모델: {MODEL}")
    print(f"필기 사진 출처별 검증: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    commands.add_parser("predict").add_argument("image", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train()
    else:
        image = read_image(args.image)
        if image is None:
            parser.exit(1, "이미지를 읽을 수 없습니다.\n")
        feature, status = image_feature(BodyPose(), image)
        if feature is None:
            print(f"판정 보류 ({status})")
        else:
            score = WritingPose.load().score(feature)
            print(f"필기 자세 후보: {int(score >= 0)} (경계 점수 {score:.3f})")

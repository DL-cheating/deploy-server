"""안경 분류층을 전이학습하고 그룹 교차검증 예측을 CSV로 남긴다."""

import csv
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from test_glasses import BASE, IMAGE_TYPES, LABELS, GlassesPredictor, read_image


def similarity_key(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small.astype(np.float32))[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def split_groups(paths, hashes):
    # 같은 원본 번호의 리사이즈판 및 WG/WEG 번호쌍을 보수적으로 같은 폴드에 둔다.
    parents = list(range(len(paths)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    keys = {}
    for i, path in enumerate(paths):
        match = re.match(r"\d+_(face-|WE?G)(\d+)", path.stem, re.I)
        if match:
            family = "face" if match[1].lower() == "face-" else "wg"
            key = (family, int(match[2]))
            parents[root(i)] = root(keys.setdefault(key, i))
        for j in range(i):
            if (hashes[i] ^ hashes[j]).bit_count() <= 6:
                parents[root(i)] = root(j)
    return np.array([root(i) for i in range(len(paths))])


def collect():
    dataset = BASE / "sy-data" / "images"
    predictor = GlassesPredictor(BASE / "models", use_head=False)
    rows, indices, paths, hashes, features = [], [], [], [], []
    for folder, label in LABELS.items():
        for path in sorted((dataset / folder).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_TYPES:
                continue
            row = dict(image=path.relative_to(dataset).as_posix(), label=label,
                       rimless=int("무테" in path.stem), old_status="unreadable",
                       new_status="unreadable", old_score=None, base_on_new_crop=None,
                       group=None, fold=None, trained_oof_score=None)
            rows.append(row)
            image = read_image(path)
            if image is None:
                continue
            boxes = predictor.detect_faces(image, retry=False)
            row["old_status"] = face_status(boxes)
            if not boxes and max(image.shape[:2]) > 320:
                boxes = predictor.detect_faces(image, max_side=320, retry=False)
            row["new_status"] = face_status(boxes)
            if len(boxes) != 1:
                continue
            left, top, right, bottom = boxes[0]
            crop = image[top:bottom, left:right]
            original, base_score = predictor.face_features(crop)
            row["base_on_new_crop"] = base_score
            if row["old_status"] == "ok":
                row["old_score"] = base_score
            flipped, _ = predictor.face_features(cv2.flip(crop, 1))
            features.append([original, flipped])
            indices.append(len(rows) - 1)
            paths.append(path)
            hashes.append(similarity_key(image))
    return rows, indices, np.asarray(features), split_groups(paths, hashes)


def face_status(boxes):
    if not boxes:
        return "no_face"
    return "ok" if len(boxes) == 1 else "multiple_faces"


def fit_linear(features, labels, rimless, c):
    # 두 뷰를 합쳐 원본 사진 한 장의 가중치가 되도록 한다.
    x = features.reshape(-1, features.shape[-1])
    scaler = StandardScaler().fit(x)
    sample_weight = np.repeat(np.where(rimless, 2.0, 1.0), 2) / 2
    model = LogisticRegression(alpha=1 / c, max_iter=600)
    model.fit(scaler.transform(x), np.repeat(labels, 2), sample_weight=sample_weight)
    weights = model.coef_[0] / scaler.scale_
    return weights, float(model.intercept_[0] - scaler.mean_ @ weights)


def blend(weights, bias, prior):
    # 마지막 입력 특성은 기존 모델의 로그 오즈다. 웹캠에서는 내적 한 번만 계산한다.
    weights = (1 - prior) * weights
    weights[-1] += prior
    return weights, (1 - prior) * bias


def folds(labels, rimless, groups, n):
    strata = labels + (rimless & (labels == 1)).astype(int)
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=417)
    return list(splitter.split(labels, strata, groups))


def choose_settings(x, y, rimless, groups):
    # 바깥 검증 폴드는 건드리지 않고 학습 폴드 내부에서만 설정을 고른다.
    splits = folds(y, rimless, groups, 3)
    best_loss, best = float("inf"), None
    for c in (0.03, 0.3, 3.0):
        learned = np.empty(len(y))
        for fit, valid in splits:
            weights, bias = fit_linear(x[fit], y[fit], rimless[fit], c)
            learned[valid] = x[valid, 0] @ weights + bias
        for prior in (0.0, 0.35, 0.65):
            logits = (1 - prior) * learned + prior * x[:, 0, -1]
            losses = np.logaddexp(0, logits) - y * logits
            loss = np.average(losses, weights=np.where(rimless, 2.0, 1.0))
            if loss < best_loss:
                best_loss, best = loss, (c, prior)
    return best


def train():
    rows, indices, x, groups = collect()
    y = np.array([rows[i]["label"] for i in indices])
    rimless = np.array([bool(rows[i]["rimless"]) for i in indices])
    if len(np.unique(groups)) < 5 or len(np.unique(y)) < 2:
        raise ValueError("착용·미착용 두 종류의 사진과 교차검증할 독립 그룹이 필요합니다.")
    for fold, (fit, valid) in enumerate(folds(y, rimless, groups, 5), start=1):
        c, prior = choose_settings(x[fit], y[fit], rimless[fit], groups[fit])
        weights, bias = blend(*fit_linear(x[fit], y[fit], rimless[fit], c), prior)
        scores = expit(x[valid, 0] @ weights + bias)
        for j, score in zip(valid, scores):
            rows[indices[j]].update(group=int(groups[j]), fold=fold, trained_oof_score=float(score))

    c, prior = choose_settings(x, y, rimless, groups)
    weights, bias = blend(*fit_linear(x, y, rimless, c), prior)
    out = BASE / "results"
    out.mkdir(exist_ok=True)
    # 기본 출력은 후보 모델이다. 사용 중인 모델은 검증 후 별도로 교체한다.
    with NamedTemporaryFile(dir=out, suffix=".npz", delete=False) as file:
        np.savez(file, weights=weights, bias=bias)
    Path(file.name).replace(out / "glasses_head_candidate.npz")
    with NamedTemporaryFile(dir=out, mode="w", newline="", encoding="utf-8-sig", delete=False) as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    Path(file.name).replace(out / "glasses_validation.csv")

    print(f"사진 {len(rows)}장, 최종 분류층 학습 {len(y)}장, 검증 그룹 {len(np.unique(groups))}개")
    print(f"최종 설정 C={c}, 기존 모델 로그 오즈 비중={prior}")
    for field in ("old_score", "base_on_new_crop", "trained_oof_score"):
        matrix = Counter((r["label"], int(r[field] >= 0.5)) for r in rows if r[field] is not None)
        print(field, "TN/FP/FN/TP", *(matrix[key] for key in ((0, 0), (0, 1), (1, 0), (1, 1))))
    print(f"검증 예측과 후보 모델 저장 위치: {out}")


if __name__ == "__main__":
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        train()

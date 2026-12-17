"""안경 유무 이미지 테스트. sy-model에서 python test_glasses.py 로 실행한다."""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


BASE = Path(__file__).resolve().parent
LABELS = {"glasses_off": 0, "glasses_on": 1}
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HEAD_FILE = "glasses_head.npz"
FEATURE_LAYERS = ("onnx_node!/Flatten_2", "onnx_node!/Flatten_4", "probability")
FIELDS = (
    "image", "expected_glasses", "predicted_glasses", "glasses_score", "status",
    "correct", "registered_glasses", "registration_mismatch", "weighted_mismatch",
)


def normalize_glasses_features(features):
    embedding = features[..., :-1]
    norm = np.linalg.norm(embedding, axis=-1, keepdims=True)
    return embedding / np.maximum(norm, 1e-8)


@dataclass(frozen=True)
class EyeCoverCorrection:
    centers: np.ndarray
    radius: float
    strengths: np.ndarray

    def similarities(self, features, base_scores):
        embedding = normalize_glasses_features(features)
        distances = np.maximum(2 - 2 * (embedding @ self.centers.T), 0)
        nearby = np.square(np.maximum(1 - distances / self.radius**2, 0))
        # 안경 단서가 강할수록 눈 가림 사례의 영향을 줄인다.
        correction_scale = 1 - 0.8 * np.asarray(base_scores)
        return nearby * correction_scale[..., None]

    def penalty(self, features, base_score):
        return float(self.similarities(features, base_score) @ self.strengths)


class GlassesPredictor:
    def __init__(self, models_dir, use_head=True):
        # 버퍼로 열면 Windows의 한글 경로에서도 모델을 읽을 수 있다.
        yunet = np.fromfile(models_dir / "face_detection_yunet_2023mar.onnx", np.uint8)
        self.detector = cv2.FaceDetectorYN.create(
            "onnx", yunet, np.empty(0, np.uint8), (320, 320), score_threshold=0.85
        )
        weights = np.fromfile(models_dir / "face_attrib_net.onnx", np.uint8)
        self.classifier = cv2.dnn.readNetFromONNX(weights)
        self.params = cv2.dnn.Image2BlobParams()
        self.params.size = (128, 128)
        self.params.swapRB = True
        self.params.scalefactor = (1 / 255,) * 4
        self.params.paddingmode = cv2.dnn.DNN_PMODE_LETTERBOX
        self.head = None
        self.eye_cover = None
        if use_head and (models_dir / HEAD_FILE).is_file():
            with np.load(models_dir / HEAD_FILE, allow_pickle=False) as model:
                self.head = (model["weights"], float(model["bias"]))
                if "eye_cover_centers" in model:
                    self.eye_cover = EyeCoverCorrection(
                        model["eye_cover_centers"], float(model["eye_cover_radius"]),
                        model["eye_cover_strengths"],
                    )

    def face_detections(self, image, max_side=960, *, upscale=False):
        """원본 좌표계의 얼굴 영역과 YuNet 검출 점수를 반환한다."""
        height, width = image.shape[:2]
        scale = max_side / max(width, height)
        if not upscale:
            scale = min(1.0, scale)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        if size == (width, height):
            preview = image
        else:
            method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            preview = cv2.resize(image, size, interpolation=method)
        self.detector.setInputSize(size)
        _, faces = self.detector.detect(preview)
        detections = []
        if faces is not None:
            for face in faces:
                x, y, w, h = face[:4]
                left = max(0, round(x * width / size[0]))
                top = max(0, round(y * height / size[1]))
                right = min(width, round((x + w) * width / size[0]))
                bottom = min(height, round((y + h) * height / size[1]))
                if left < right and top < bottom:
                    detections.append(((left, top, right, bottom), float(face[-1])))
        return detections

    def detect_faces(self, image, max_side=960, retry=True):
        """원본 영상 좌표계의 유효한 얼굴 영역을 반환한다."""
        boxes = [box for box, _ in self.face_detections(image, max_side)]
        # 화면을 거의 채운 얼굴은 더 작은 입력에서 YuNet이 검출하기도 한다.
        if not boxes and retry and min(max(image.shape[:2]), max_side) > 320:
            return self.detect_faces(image, max_side=320, retry=False)
        return boxes

    def face_features(self, face):
        """일반 안경·선글라스 특징 256개와 원본 모델의 로그 오즈를 추출한다."""
        self.classifier.setInput(cv2.dnn.blobFromImageWithParams(face, self.params))
        glasses, sunglasses, attrs = self.classifier.forward(FEATURE_LAYERS)
        base_score = float(max(attrs.flat[2], attrs.flat[4]))
        p = np.clip(base_score, 1e-6, 1 - 1e-6)
        features = np.concatenate((glasses.ravel(), sunglasses.ravel(), [np.log(p / (1 - p))]))
        return features, base_score

    def predict_face(self, image, box):
        left, top, right, bottom = box
        face = image[top:bottom, left:right]
        features, score = self.face_features(face)
        if self.head is not None:
            weights, bias = self.head
            logit = features @ weights + bias
            if self.eye_cover is not None and logit >= 0:
                logit -= self.eye_cover.penalty(features, score)
            score = float(1 / (1 + np.exp(-np.clip(logit, -60, 60))))
        return int(score >= 0.5), score

    def predict(self, image):
        # 폴더에 붙은 정답은 사진당 하나이므로 단일 얼굴 사진만 정답과 대조한다.
        boxes = self.detect_faces(image)
        if not boxes:
            return None, None, "no_face"
        if len(boxes) > 1:
            return None, None, "multiple_faces"
        prediction, score = self.predict_face(image, boxes[0])
        return prediction, score, "ok"


def read_image(path):
    try:
        data = np.fromfile(path, np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, cv2.error):
        return None


def image_result(path, root, predictor, registered):
    image = read_image(path)
    if image is None:
        prediction, score, status = None, None, "unreadable"
    else:
        prediction, score, status = predictor.predict(image)
    expected = next((LABELS[p.name] for p in path.parents if p.name in LABELS), None)
    correct = int(prediction == expected) if None not in (prediction, expected) else None
    mismatch = int(prediction != registered) if None not in (prediction, registered) else None
    return {
        "image": path.relative_to(root).as_posix(),
        "expected_glasses": expected,
        "predicted_glasses": prediction,
        "glasses_score": round(score, 6) if score is not None else None,
        "status": status,
        "correct": correct,
        "registered_glasses": registered,
        "registration_mismatch": mismatch,
        "weighted_mismatch": 10 * mismatch if mismatch is not None else None,
    }


def run(args):
    source = args.input.resolve()
    if source.is_dir():
        root = source
        paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
    elif source.is_file() and source.suffix.lower() in IMAGE_TYPES:
        root, paths = source.parent, [source]
    else:
        raise ValueError(f"사진 폴더 또는 이미지 파일 경로를 확인하세요: {source}")
    if not paths:
        raise ValueError(f"처리할 이미지가 없습니다: {source}")
    output = args.output.resolve()
    if output.suffix.lower() != ".csv":
        raise ValueError("--output에는 .csv 파일을 지정하세요.")

    predictor = GlassesPredictor(BASE / "models")
    counts, confusion = Counter(), Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = NamedTemporaryFile(
        dir=output.parent, mode="w", encoding="utf-8-sig", newline="", delete=False
    )
    temporary = Path(report.name)
    try:
        with report as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for path in paths:
                row = image_result(path, root, predictor, args.registered)
                writer.writerow(row)
                counts[row["status"]] += 1
                if row["correct"] is not None:
                    confusion[row["expected_glasses"], row["predicted_glasses"]] += 1
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"전체 {len(paths)}장 | 판정 {counts['ok']}장 | 보류 {len(paths) - counts['ok']}장")
    print(f"얼굴 없음 {counts['no_face']} | 여러 얼굴 {counts['multiple_faces']} | 읽기 실패 {counts['unreadable']}")
    if confusion:
        correct = confusion[0, 0] + confusion[1, 1]
        total = sum(confusion.values())
        print(f"정답이 있고 판정한 사진의 정확도 {correct}/{total} ({correct / total:.1%})")
        print(f"미착용을 착용으로 {confusion[0, 1]}장 | 착용을 미착용으로 {confusion[1, 0]}장")
    print(f"CSV 저장 위치: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE / "sy-data" / "images",
                        help="사진 폴더(하위 폴더 포함) 또는 사진 한 장")
    parser.add_argument("--output", type=Path, default=BASE / "results" / "glasses_predictions.csv",
                        help="결과 CSV 경로")
    parser.add_argument("--registered", type=int, choices=(0, 1),
                        help="입력 사진이 한 사람의 것일 때 지정할 사전 등록값(0 미착용, 1 착용)")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"테스트 실패: {error}\n")

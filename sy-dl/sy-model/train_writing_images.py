"""필기 사진의 특징으로 단일 클래스 판정기를 학습하고 모델별 결과를 비교한다."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import random

from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "sy-data" / "images"
OUTPUT_DIR = BASE / "models" / "writing_images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGE_SIZE = 224
CLASSES = {"not_writing": 0, "writing": 1}
MODEL_ORDER = ("convnext_tiny", "efficientnet_b0", "mobilenet_v3_large", "resnet18")
COMPARISON_FIELDS = (
    "model",
    "training_writing_count",
    "calibration_writing_count",
    "threshold",
    "writing_test_count",
    "true_positives",
    "false_negatives",
    "writing_detection_rate_pct",
    "not_writing_test_count",
    "false_positives",
    "false_positive_rate_pct",
)


def list_images(folder):
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_writing_images(paths, seed):
    """필기 사진을 학습용, 기준점 계산용, 평가용으로 약 70/15/15 분할한다."""
    if len(paths) < 3:
        raise ValueError("학습·기준점 계산·평가를 위해 필기 사진이 최소 3장 필요합니다.")
    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    holdout_count = max(1, round(len(shuffled) * 0.15))
    calibration = shuffled[:holdout_count]
    test = shuffled[holdout_count:2 * holdout_count]
    train = shuffled[2 * holdout_count:]
    return train, calibration, test


def build_image_transform(image_size=IMAGE_SIZE):
    return transforms.Compose([
        transforms.Resize((image_size, image_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


class WritingImages(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.transform = build_image_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                return self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"사진을 읽을 수 없습니다: {path}") from exc


def build_backbone(model_name, pretrained=True):
    weights = models.get_model_weights(model_name).DEFAULT if pretrained else None
    model = models.get_model(model_name, weights=weights)
    if model_name == "resnet18":
        model.fc = nn.Identity()
    else:
        model.classifier[-1] = nn.Identity()
    return model.eval()


@torch.inference_mode()
def extract_embeddings(model, loader, device):
    embeddings = []
    for images in loader:
        features = model(images.to(device))
        embeddings.append(nn.functional.normalize(features, dim=1).cpu())
    return torch.cat(embeddings)


def fit_writing_head(embeddings):
    from sklearn.svm import OneClassSVM

    gamma = 1.0
    estimator = OneClassSVM(kernel="rbf", gamma=gamma, nu=0.1)
    estimator.fit(embeddings.numpy())
    return {
        "support_vectors": torch.from_numpy(estimator.support_vectors_),
        "dual_coefficients": torch.from_numpy(estimator.dual_coef_[0]),
        "intercept": float(estimator.intercept_[0]),
        "gamma": gamma,
    }


def score_writing(embeddings, head):
    """저장된 SVM 파라미터로 새 이미지의 점수를 계산한다."""
    squared_distances = torch.cdist(embeddings.double(), head["support_vectors"]).square()
    kernel = torch.exp(-head["gamma"] * squared_distances)
    return kernel @ head["dual_coefficients"] + head["intercept"]


def evaluate_predictions(writing_predictions, not_writing_predictions):
    true_positives = sum(writing_predictions)
    false_positives = sum(not_writing_predictions)
    writing_count = len(writing_predictions)
    not_writing_count = len(not_writing_predictions)
    return {
        "writing_test_count": writing_count,
        "true_positives": true_positives,
        "false_negatives": writing_count - true_positives,
        "writing_detection_rate_pct": round(100 * true_positives / writing_count, 3),
        "not_writing_test_count": not_writing_count,
        "false_positives": false_positives if not_writing_count else None,
        "false_positive_rate_pct": (
            round(100 * false_positives / not_writing_count, 3) if not_writing_count else None
        ),
    }


def save_split(path, dataset_dir, splits):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "label", "image"))
        for split_name, label, paths in splits:
            for image in paths:
                writer.writerow((split_name, label, image.relative_to(dataset_dir).as_posix()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="writing 사진 폴더의 상위 경로")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="실행별 결과를 저장할 상위 경로")
    parser.add_argument("--batch-size", type=int, default=16, help="특징을 한 번에 뽑을 사진 수")
    parser.add_argument("--seed", type=int, default=42, help="데이터 분할에 쓸 난수 시드")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size는 1 이상이어야 합니다.")

    writing_dir = args.data_dir / "writing"
    writing = list_images(writing_dir)
    try:
        train, calibration, test = split_writing_images(writing, args.seed)
    except ValueError as exc:
        parser.error(f"{exc} 사진 폴더: {writing_dir.resolve()} (현재 {len(writing)}장)")
    negatives = list_images(args.data_dir / "not_writing")
    splits = (("train", 1, train), ("calibration", 1, calibration),
              ("test", 1, test), ("test", 0, negatives))
    loader = DataLoader(
        WritingImages(train + calibration + test + negatives),
        batch_size=args.batch_size,
        shuffle=False,
    )

    run_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)
    save_split(run_dir / "split.csv", args.data_dir, splits)
    (run_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"기기: {device} / 학습: {len(train)}장 / 기준점 계산: {len(calibration)}장 / 필기 평가: {len(test)}장")
    print(f"비필기 평가: {len(negatives)}장 / 결과 폴더: {run_dir.resolve()}")

    with (run_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        stream.flush()
        for model_name in MODEL_ORDER:
            print(f"[{model_name}] 이미지 특징 추출 및 학습", flush=True)
            backbone = build_backbone(model_name).to(device)
            features = extract_embeddings(backbone, loader, device)
            train_features, calibration_features, test_features, negative_features = features.split(
                (len(train), len(calibration), len(test), len(negatives))
            )
            head = fit_writing_head(train_features)
            calibration_scores = score_writing(calibration_features, head)
            threshold = float(torch.quantile(calibration_scores, 0.10, interpolation="lower"))
            metrics = evaluate_predictions(
                (score_writing(test_features, head) >= threshold).tolist(),
                (score_writing(negative_features, head) >= threshold).tolist(),
            )
            torch.save({
                "model": model_name,
                "backbone_state_dict": backbone.cpu().state_dict(),
                "head": head,
                "threshold": threshold,
                "classes": CLASSES,
                "image_size": IMAGE_SIZE,
            }, run_dir / f"{model_name}.pt")
            writer.writerow({
                "model": model_name,
                "training_writing_count": len(train),
                "calibration_writing_count": len(calibration),
                "threshold": threshold,
                **metrics,
            })
            stream.flush()
            fpr = metrics["false_positive_rate_pct"]
            fpr_text = f"{fpr:.2f}%" if fpr is not None else "미측정"
            print(f"  필기 검출률 {metrics['writing_detection_rate_pct']:.2f}% / 오탐률 {fpr_text}")
            del backbone

    print(f"비교표: {(run_dir / 'comparison.csv').resolve()}")


if __name__ == "__main__":
    main()

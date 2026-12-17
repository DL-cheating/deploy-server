"""
오른쪽 귀(안경) 만지기 - YOLO 분류 모델 학습

  cj-data/images/<클래스>/*.jpg  (collect.py로 수집)
     → cj-data/yolo/{train,val}/<클래스>/  (세션 단위 분할)
     → YOLO11 분류 학습
     → models/rightear_cls.pt + models/classes.txt

사용 예)
  python train.py                    # 기본 50 epoch
  python train.py --epochs 80 --model yolo11s-cls.pt

★ 좌우 반전 증강(fliplr)은 반드시 0
  뒤집으면 '오른쪽 귀 만지기'가 '왼쪽 귀 만지기'로 바뀌어 라벨이 틀어짐
"""
import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

from common import BASE, IMG_DIR, MODEL_DIR, TARGET_CLASS, YOLO_DIR, load_yolo

OUT_NAME = "rightear_cls.pt"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def session_of(p: Path):
    """collect.py 파일명 '<날짜_시각>_ID<n>_<번호>.jpg' → 세션 '<날짜_시각>'
    다른 이름 규칙(직접 모은 사진 등)은 파일 하나를 한 그룹으로 취급"""
    parts = p.stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 4 and parts[2].startswith("ID") else p.stem


def split_dataset(val_ratio, seed):
    classes = sorted(d.name for d in IMG_DIR.iterdir()
                     if d.is_dir() and any(f.suffix.lower() in IMG_EXT for f in d.iterdir()))
    if len(classes) < 2:
        raise SystemExit(f"클래스가 2개 이상 필요합니다. 현재: {classes} ({IMG_DIR})")
    if TARGET_CLASS not in classes:
        raise SystemExit(f"'{TARGET_CLASS}' 폴더에 이미지가 없습니다.")

    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    rng = random.Random(seed)
    print(f"{'class':<10} {'sessions':>8} {'train':>6} {'val':>5}")
    for c in classes:
        groups = defaultdict(list)
        for f in (IMG_DIR / c).iterdir():
            if f.suffix.lower() in IMG_EXT:
                groups[session_of(f)].append(f)
        keys = sorted(groups)
        rng.shuffle(keys)
        if len(keys) >= 2:
            # 세션 단위로 val 배정 (연속 프레임이 train/val에 섞이지 않게)
            n_val = max(1, round(len(keys) * val_ratio))
            val_files = [f for k in keys[:n_val] for f in groups[k]]
            train_files = [f for k in keys[n_val:] for f in groups[k]]
        else:
            # 세션이 1개뿐이면 어쩔 수 없이 시간 순서 뒤쪽을 val로 (앞뒤로 나눠 겹침 최소화)
            files = sorted(groups[keys[0]])
            n_val = max(1, int(len(files) * val_ratio))
            val_files, train_files = files[-n_val:], files[:-n_val]
            print(f"  ※ {c}: 세션이 1개뿐 → val 점수가 실제보다 높게 나올 수 있음. 여러 번 나눠 녹화 권장")
        for split, files in (("train", train_files), ("val", val_files)):
            d = YOLO_DIR / split / c
            d.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, d / f.name)
        print(f"{c:<10} {len(keys):>8} {len(train_files):>6} {len(val_files):>5}")
    return classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n-cls.pt", help="사전학습 분류 모델 (models/ 에 없으면 자동 다운로드)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="예: cpu, 0 (기본: 자동)")
    args = ap.parse_args()

    split_dataset(args.val_ratio, args.seed)

    model = load_yolo(MODEL_DIR / args.model)
    model.train(
        data=str(YOLO_DIR), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, seed=args.seed, patience=15,
        project=str(BASE / "runs"), name="rightear", exist_ok=True,
        fliplr=0.0,          # ★ 좌우 반전 금지
        erasing=0.1,         # 기본 0.4는 귀 옆 손을 지워버릴 수 있어 낮춤
        hsv_v=0.4, degrees=5, translate=0.1, scale=0.3,
    )

    best = BASE / "runs" / "rightear" / "weights" / "best.pt"
    MODEL_DIR.mkdir(exist_ok=True)
    shutil.copy2(best, MODEL_DIR / OUT_NAME)
    trained = load_yolo(MODEL_DIR / OUT_NAME)
    names = [trained.names[i] for i in sorted(trained.names)]
    (MODEL_DIR / "classes.txt").write_text("\n".join(names), encoding="utf-8")

    metrics = trained.val(data=str(YOLO_DIR), imgsz=args.imgsz, split="val", verbose=False,
                          project=str(BASE / "runs"), name="rightear_val", exist_ok=True)
    print("\n=== 결과 ===")
    print(f"모델: {MODEL_DIR / OUT_NAME}")
    print(f"클래스: {names}")
    print(f"val top1 정확도: {metrics.top1:.3f}")
    print(f"혼동행렬 등 그래프: {BASE / 'runs' / 'rightear'}")


if __name__ == "__main__":
    main()

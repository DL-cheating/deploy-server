"""최종 모델 추론 속도 측정 (다른 학습/평가가 없는 유휴 상태에서 실행).

분류기(ConvNeXt-T, 224, 배치 1)와 사람 검출기(Faster R-CNN R50-FPN v2, 긴 변 800)를 MPS·CPU 에서 각각 측정하고,
교실 화면 1프레임(검출 1회 + 응시자 N명 분류) 기준 처리 시간을 추정한다.
    ../.venv/bin/python models/v2/runs/measure_latency.py   # -> models/v2/final_eval/latency.json
"""
import json
import os
import platform
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from train_v2 import load_ckpt_v2  # noqa: E402


def bench(fn, n, warm=5, sync=None):
    for _ in range(warm):
        fn()
    if sync:
        sync()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    if sync:
        sync()
    return (time.perf_counter() - t) / n * 1000


@torch.no_grad()
def main():
    import torchvision
    ck_path = "models/v2/final_model_v2.pt"
    res = dict(device=platform.platform(), torch=torch.__version__, checkpoint_mb=os.path.getsize(ck_path) / 2**20)
    model, ck = load_ckpt_v2(ck_path)
    res["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
    w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    det = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=w, box_score_thresh=0.5).eval()
    frame = torch.rand(3, 450, 800)  # 1920x1080 을 긴 변 800 으로 줄인 크기 (predict_v2 와 동일)
    for dev in (["mps"] if torch.backends.mps.is_available() else []) + ["cpu"]:
        sync = torch.mps.synchronize if dev == "mps" else None
        m = model.to(dev).eval()
        x = torch.rand(1, 3, ck["img"], ck["img"], device=dev)
        res[f"cls_ms_{dev}"] = bench(lambda: m(x), 50 if dev == "mps" else 20, sync=sync)
        x8 = torch.rand(8, 3, ck["img"], ck["img"], device=dev)
        res[f"cls_ms_per_img_b8_{dev}"] = bench(lambda: m(x8), 10 if dev == "mps" else 5, sync=sync) / 8
        d = det.to(dev)
        f = frame.to(dev)
        res[f"det_ms_{dev}"] = bench(lambda: d([f]), 10 if dev == "mps" else 3, warm=2, sync=sync)
    rows = []
    for dev in (["mps"] if "cls_ms_mps" in res else []) + ["cpu"]:
        nm = "Apple GPU (MPS)" if dev == "mps" else "CPU"
        rows.append([f"분류기 1장 · {nm}", f"{res[f'cls_ms_{dev}']:.1f} ms ({1000 / res[f'cls_ms_{dev}']:.0f} FPS)"])
        rows.append([f"분류기 8명 묶음 1장당 · {nm}", f"{res[f'cls_ms_per_img_b8_{dev}']:.1f} ms"])
        rows.append([f"사람 검출 1프레임 · {nm}", f"{res[f'det_ms_{dev}']:.0f} ms"])
        for n in (2, 30):
            per = res[f"det_ms_{dev}"] + n * res[f"cls_ms_per_img_b8_{dev}" if n > 2 else f"cls_ms_{dev}"]
            rows.append([f"교실 1프레임 (검출 + {n}명 분류) · {nm}", f"{per:.0f} ms ({1000 / per:.1f} 프레임/초)"])
    rows.append(["파라미터 / 파일 크기", f"{res['params_m']:.1f} M / {res['checkpoint_mb']:.0f} MB"])
    res["rows"] = rows
    res["note"] = ("측정 장비: 개발용 노트북(M1 Pro, 16GB). 배포 장비에서 다시 측정 필요. 30명은 교실 전체 카메라 가정이며 "
                   "분류는 8명 묶음 처리 기준. 사람 검출이 전체 시간의 대부분을 차지함.")
    os.makedirs("models/v2/final_eval", exist_ok=True)
    json.dump(res, open("models/v2/final_eval/latency.json", "w"), ensure_ascii=False, indent=1)
    for r in rows:
        print(" | ".join(r))


if __name__ == "__main__":
    main()

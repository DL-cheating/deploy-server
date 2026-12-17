"""이미지 한 장 -> 행동 예측.

CLI (sj-model/ 에서):
    python src/inference/predict_v1.py path/to/image.jpg            # JSON 출력
    python src/inference/predict_v1.py path/to/dir --model models/final/best.pt
    python src/inference/predict_v1.py img.jpg --crop-person        # 전체 프레임이면 가장 큰 사람을 잘라 입력

코드 연동:
    from predict_v1 import Predictor
    pred = Predictor()                      # 기본: models/final_model.pt
    out = pred.predict(pil_or_path_or_bgr_ndarray)

출력 형식 (모든 Stage 공통, 5개 클래스 키 고정):
{
  "label": "normal",                 # 인식된 행동 (binary 모델이면 "normal" 또는 "suspicious")
  "confidence": 0.93,                # label 의 예측 확률
  "is_warning": 0,                   # 경고 행동 여부 (0/1)
  "warning_probability": 0.07,       # 1 - P(normal)
  "probabilities": {"normal": 0.93, "note": null, ...},   # 행동별 확률 (모델이 아직 학습하지 않은 행동은 null)
  "detected": {"normal": 1, "note": null, ...},           # 행동별 발생 여부 0/1 (미학습 행동 null)
  "model": {"name": ..., "task": ..., "classes": [...], "threshold": ...}
}
이미지 한 장에서 보이는 시각적 특징만 판단한다. 횟수/연속성/부정행위 확정은 후속 시스템 몫.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
from train_v1 import ALL_CLASSES, DEV, build_model, build_transforms  # noqa: E402

DEFAULT_MODEL = os.path.join(ROOT, "models", "final_model.pt")


class Predictor:
    def __init__(self, model_path=DEFAULT_MODEL, device=DEV, crop_person=False):
        self.device = device
        paths = model_path if isinstance(model_path, (list, tuple)) else [model_path]
        self.members = []
        for p in paths:
            ck = torch.load(R(p), map_location="cpu", weights_only=False)
            if "members" in ck:  # 앙상블 체크포인트
                for m in ck["members"]:
                    self.members.append(self._load(m))
                self.meta = {k: v for k, v in ck.items() if k != "members"}
            else:
                self.members.append(self._load(ck))
                self.meta = {k: ck[k] for k in ("model", "task", "names", "classes", "threshold")}
        self.names = self.members[0][1]["names"]
        self.threshold = self.meta.get("threshold")
        self.detector = None
        if crop_person:
            import torchvision
            w = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            self.detector = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=w).eval().to(device)

    def _load(self, ck):
        m = build_model(ck["model"], len(ck["names"]), pretrained=False, drop=0.0, img=ck["img"])
        m.load_state_dict(ck["state_dict"])
        m.to(self.device).eval()
        _, tf = build_transforms(ck["img"], ck["resize"], "none")
        return m, ck, tf

    @staticmethod
    def _to_pil(img):
        if isinstance(img, str):
            return Image.open(R(img)).convert("RGB")
        if isinstance(img, np.ndarray):  # OpenCV BGR 프레임
            return Image.fromarray(img[..., ::-1].copy())
        return img.convert("RGB")

    @torch.no_grad()
    def _crop(self, im):
        x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float().div(255).to(self.device)
        o = self.detector([x])[0]
        best = None
        for b, l, s in zip(o["boxes"], o["labels"], o["scores"]):
            if l.item() == 1 and s.item() > 0.5:
                a = (b[2] - b[0]) * (b[3] - b[1])
                if best is None or a > best[0]:
                    best = (a, b.tolist())
        if best is None:
            return im
        x1, y1, x2, y2 = best[1]
        pw, ph = (x2 - x1) * 0.08, (y2 - y1) * 0.05
        return im.crop((max(0, x1 - pw), max(0, y1 - ph), min(im.width, x2 + pw), min(im.height, y2 + ph)))

    @torch.no_grad()
    def probs(self, img):
        im = self._to_pil(img)
        if self.detector is not None:
            im = self._crop(im)
        ps = []
        for m, ck, tf in self.members:
            x = tf(im).unsqueeze(0).to(self.device)
            lo = m(x)
            ps.append(F.softmax(lo.float(), 1)[0].cpu().numpy())
        return np.mean(ps, 0)

    def predict(self, img):
        p = self.probs(img)
        names = self.names
        if names == ["normal", "suspicious"]:
            thr = self.threshold if self.threshold is not None else 0.5
            warn = float(p[1])
            label = "suspicious" if warn >= thr else "normal"
            conf = warn if label == "suspicious" else float(p[0])
            probs = {c: None for c in ALL_CLASSES}
            probs["normal"] = float(p[0])
            det = {c: None for c in ALL_CLASSES}
            det["normal"] = int(label == "normal")
        else:
            k = int(p.argmax())
            label, conf = names[k], float(p[k])
            warn = 1.0 - float(p[names.index("normal")]) if "normal" in names else None
            probs = {c: (float(p[names.index(c)]) if c in names else None) for c in ALL_CLASSES}
            det = {c: (int(c == label) if c in names else None) for c in ALL_CLASSES}
        return dict(label=label, confidence=round(conf, 4), is_warning=int(label != "normal"),
                    warning_probability=None if warn is None else round(warn, 4),
                    probabilities={k: (None if v is None else round(v, 4)) for k, v in probs.items()},
                    detected=det,
                    model=dict(name=self.meta.get("model"), task=self.meta.get("task"), classes=names,
                               threshold=self.threshold))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--crop-person", action="store_true")
    a = ap.parse_args()
    pred = Predictor(a.model, crop_person=a.crop_person)
    files = []
    for x in a.inputs:
        if os.path.isdir(R(x)):
            files += [os.path.join(x, f) for f in sorted(os.listdir(R(x))) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        else:
            files.append(x)
    out = {f: pred.predict(f) for f in files}
    print(json.dumps(out if len(files) > 1 else out[files[0]], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

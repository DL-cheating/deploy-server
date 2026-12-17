"""신규 데이터셋 실험(v2) 모델 추론. 출력 형식은 기존 predict.py 와 동일 (+ person_box).

    python src/inference/predict_v2.py img.png                                   # 기본: models/v2/final_model_v2.pt
    python src/inference/predict_v2.py frame.jpg --all-persons                   # 한 프레임의 모든 응시자 각각 판단
    from predict_v2 import PredictorV2; out = PredictorV2().predict(pil_or_path_or_bgr)

학습 때 사람 크롭(crop=person)을 쓴 모델은 추론 때도 같은 검출기(Faster R-CNN R50-FPN v2)와
같은 여백 규칙(train_v2.crop_person)으로 잘라서 넣는다 -> 학습/추론 프레이밍 일치.
모델 출력은 부정행위 확정이 아니라 '관찰된 행동 / 부정행위 의심 행동' 탐지 결과이다.

체크포인트에 normal_bias(b) 가 있으면 normal 확률에 exp(b) 를 곱해 다시 정규화한 뒤 판단한다
(operating_point_v2.py 로 val 에서 정한 판정 기준값; b>0 이면 정상 오탐↓·미탐↑). 출력 probabilities 는 이 보정 후 값.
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
from predict_v1 import Predictor  # noqa: E402
from train_v1 import ALL_CLASSES, DEV, build_model, build_transforms  # noqa: E402
from train_v2 import crop_person  # noqa: E402

DEFAULT_MODEL = os.path.join(ROOT, "models", "v2", "final_model_v2.pt")


class PredictorV2(Predictor):
    def __init__(self, model_path=DEFAULT_MODEL, device=DEV, person="largest"):
        self.device, self.person = device, person
        ck = torch.load(R(model_path), map_location="cpu", weights_only=False)
        if "members" in ck:
            self.members = [self._load(m) for m in ck["members"]]
            self.ens = ck["ensemble"]
            self.meta = {k: v for k, v in ck.items() if k != "members"}
        else:
            self.members = [self._load(ck)]
            self.ens = dict(method="soft", w=[1.0], temps=[1.0])
            self.meta = {k: ck.get(k) for k in ("model", "task", "names", "classes", "threshold")}
        self.normal_bias = float(ck.get("normal_bias", 0.0) or 0.0)
        self.names = self.members[0][1]["names"]
        assert self.names == ALL_CLASSES
        self.threshold = None
        self.need_crop = any(m[1].get("crop", "none") == "person" for m in self.members)
        self.detector = None
        if self.need_crop:
            import torchvision
            w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            self.detector = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=w, box_score_thresh=0.5).eval().to(device)

    def _load(self, ck):
        m = build_model(ck["model"], len(ck["names"]), pretrained=False, drop=0.0, img=ck["img"])
        m.load_state_dict(ck["state_dict"])
        m.to(self.device).eval()
        _, tf = build_transforms(ck["img"], ck["resize"], "none")
        return m, ck, tf

    @torch.no_grad()
    def person_boxes(self, im):
        from torchvision.transforms.functional import to_tensor
        W, H = im.size
        s = min(1.0, 800 / max(W, H))
        ims = im.resize((round(W * s), round(H * s))) if s < 1 else im
        o = self.detector([to_tensor(ims).to(self.device)])[0]
        keep = (o["labels"] == 1) & (o["scores"] >= 0.5)
        return [(*[int(v / s) for v in b], 1) for b in o["boxes"][keep].cpu().numpy().tolist()]

    def _choose(self, boxes, W, H):
        def area(b):
            return (b[2] - b[0]) * (b[3] - b[1])
        if self.person == "center":
            return max(boxes, key=lambda b: area(b) / (W * H) * (1 - 1.5 * abs((b[0] + b[2]) / 2 / W - 0.5)))
        return max(boxes, key=area)

    @torch.no_grad()
    def _probs_from(self, im, box):
        logits, ps = [], []
        for (m, ck, tf), t in zip(self.members, self.ens.get("temps", [1.0] * len(self.members))):
            x_im = crop_person(im, box, *ck.get("margins", [0.25, 0.12, 0.08])) if ck.get("crop") == "person" else im
            lo = m(tf(x_im).unsqueeze(0).to(self.device))[0].float().cpu().numpy()
            logits.append(lo)
            ps.append(F.softmax(torch.from_numpy(lo / (t if self.ens["method"] == "soft_cal" else 1.0)), 0).numpy())
        w = self.ens["w"]
        if self.ens["method"] == "logit":
            z = sum(wi * li for wi, li in zip(w, logits))
            p = F.softmax(torch.from_numpy(z), 0).numpy()
        else:
            p = sum(wi * pi for wi, pi in zip(w, ps))
        if self.normal_bias:
            p = p.copy()
            p[0] *= np.exp(self.normal_bias)
            p = p / p.sum()
        return p

    def probs(self, img):
        im = self._to_pil(img)
        box = None
        if self.need_crop:
            bs = self.person_boxes(im)
            box = self._choose(bs, *im.size) if bs else None
        self._last_box = box
        return self._probs_from(im, box)

    def predict(self, img):
        out = super().predict(img)
        out["person_box"] = None if self._last_box is None else list(self._last_box[:4])
        out["model"]["name"] = self.meta.get("model")
        out["model"]["normal_bias"] = self.normal_bias
        return out

    def predict_all_persons(self, img):
        """프레임 안의 모든 사람에 대해 각각 판단 (여러 응시자가 보이는 웹캠/교실 화면)."""
        im = self._to_pil(img)
        res = []
        for b in self.person_boxes(im) if self.detector is not None else []:
            p = self._probs_from(im, b)
            k = int(p.argmax())
            res.append(dict(person_box=list(b[:4]), label=ALL_CLASSES[k], confidence=round(float(p[k]), 4),
                            is_warning=int(k != 0), warning_probability=round(1 - float(p[0]), 4),
                            probabilities={c: round(float(p[i]), 4) for i, c in enumerate(ALL_CLASSES)},
                            detected={c: int(i == k) for i, c in enumerate(ALL_CLASSES)}))
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--person", default="largest", choices=["largest", "center"])
    ap.add_argument("--all-persons", action="store_true")
    a = ap.parse_args()
    pred = PredictorV2(a.model, person=a.person)
    files = []
    for x in a.inputs:
        if os.path.isdir(R(x)):
            files += [os.path.join(x, f) for f in sorted(os.listdir(R(x))) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        else:
            files.append(x)
    fn = pred.predict_all_persons if a.all_persons else pred.predict
    out = {f: fn(f) for f in files}
    print(json.dumps(out if len(files) > 1 else out[files[0]], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

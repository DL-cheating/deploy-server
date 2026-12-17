"""v3 (성능 개선 + 실시간 검증) 공통 모듈 — 기존 train.py / train_v2.py / predict_v2.py 는 수정하지 않고 재사용한다.

- 크롭 뷰(EXP 01): person(기존 사람 전체) / upper(상체 중심) / hands(손·책상 중심) / dual(전체+손·책상 2-스트림)
  모두 '사람 검출 박스' 에서 비율로 잘라낸다 (자세 추정·머리 각도 추정은 사용하지 않음 — 이미지 분류 방식 유지).
- 체크포인트 로더: v2(기존) · v3(신규) 형식 모두 지원
- Engine: 단일 모델 / 앙상블(soft · soft_cal · logit) 추론. 웹캠 앱과 평가 코드가 같은 경로를 사용한다.
- decide(): 판정 규칙 (argmax + normal bias  또는  클래스별 임계값)
"""
import glob
import io
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
from train_v1 import ALL_CLASSES, DEV, build_model, build_transforms  # noqa: E402
from train_v2 import crop_person  # noqa: E402

WARN = ALL_CLASSES[1:]
KO = dict(normal="정상", note="쪽지", passing="건네기", looking_around="두리번거리기", phone_use="휴대폰")

# 사람 박스(폭 w, 높이 h) 기준 비율: x = (왼쪽, 오른쪽), y = (위, 아래).  person 은 기존 crop_person 여백과 같다.
VIEWS = {
    "person": dict(x=(-0.25, 1.25), y=(-0.12, 1.08)),
    "upper": dict(x=(-0.25, 1.25), y=(-0.12, 0.65)),   # 머리 + 어깨 + 팔 (책상 위쪽까지)
    "hands": dict(x=(-0.25, 1.25), y=(0.35, 1.08)),    # 가슴 아래 ~ 책상 · 손 · 무릎
}
DUAL_VIEWS = ("person", "hands")


def crop_view(im, box, view="person", margins=(0.25, 0.12, 0.08)):
    """box = (x0, y0, x1, y1, found). 박스가 없으면 원본 그대로 (기존 규칙과 동일)."""
    if view == "person":
        return crop_person(im, box, *margins)
    if box is None or not box[4]:
        return im
    v = VIEWS[view]
    x0, y0, x1, y1 = box[:4]
    w, h = x1 - x0, y1 - y0
    W, H = im.size
    a, b = max(0, int(x0 + v["x"][0] * w)), max(0, int(y0 + v["y"][0] * h))
    c, d = min(W, int(x0 + v["x"][1] * w)), min(H, int(y0 + v["y"][1] * h))
    if c - a < 16 or d - b < 16:
        return im
    return im.crop((a, b, c, d))


def limit_side(im, side):
    """'단순 확대' 대조 실험용: 긴 변을 side 로 줄인 뒤 (이후 변환이 다시 확대) — 세부 정보는 224 수준으로 제한."""
    if not side or max(im.size) <= side:
        return im
    s = side / max(im.size)
    return im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BICUBIC)


class DualView(nn.Module):
    """전체(사람) 뷰 + 세부(손·책상) 뷰를 같은 backbone 으로 통과시켜 특징을 이어 붙인 뒤 분류 (가중치 공유 2-스트림)."""

    def __init__(self, name, nc, pretrained=True, drop=0.2, img=224):
        super().__init__()
        import timm
        kw = dict(pretrained=pretrained, num_classes=0)
        if any(k in name for k in ("vit", "swin", "deit", "eva")):
            kw["img_size"] = img
        self.backbone = timm.create_model(name, **kw)
        self.feat = self.backbone.num_features
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(2 * self.feat, nc)

    def forward(self, x):  # x: (B, 2, 3, H, W)
        B = x.shape[0]
        f = self.backbone(x.flatten(0, 1)).reshape(B, -1)
        return self.fc(self.drop(f))

    def get_classifier(self):
        return self.fc

    def init_from_single(self, state_dict):
        """단일 뷰 체크포인트(같은 backbone)에서 초기화: backbone 복사, 분류기는 [W/2, W/2] 로 복제 → 시작 출력이 두 뷰 평균과 같음."""
        own = self.backbone.state_dict()
        hw = hb = None
        for k, v in state_dict.items():
            if k in own and own[k].shape == v.shape:
                own[k] = v.clone()
            elif v.dim() == 2 and v.shape[1] == self.feat and v.shape[0] == self.fc.out_features:
                hw = v
            elif v.dim() == 1 and v.shape[0] == self.fc.out_features and k.endswith("bias") and "head" in k:
                hb = v
        self.backbone.load_state_dict(own)
        if hw is not None:
            with torch.no_grad():
                self.fc.weight.copy_(torch.cat([hw, hw], 1) / 2)
                if hb is not None:
                    self.fc.bias.copy_(hb)
        return dict(head_copied=hw is not None)


def model_from_ckpt(ck, pretrained=False, drop=0.0):
    if ck.get("view") == "dual":
        return DualView(ck["model"], len(ck["names"]), pretrained=pretrained, drop=drop, img=ck["img"])
    return build_model(ck["model"], len(ck["names"]), pretrained=pretrained, drop=drop, img=ck["img"])


def ckpt_source(path):
    """.pt 파일이 없고 나눠 올린 조각(<파일>.part_a, part_b, ...)이 있으면 메모리에서 합쳐 돌려준다 (GitHub 파일당 100MB 제한)."""
    p = R(path)
    parts = [] if os.path.exists(p) else sorted(glob.glob(glob.escape(p) + ".part_*"))
    if not parts:
        return p
    buf = io.BytesIO()
    for q in parts:
        with open(q, "rb") as fp:
            buf.write(fp.read())
    buf.seek(0)
    return buf


def load_ckpt(path, device=DEV):
    """v2 / v3 체크포인트 → (model.eval(), ck)."""
    ck = torch.load(ckpt_source(path), map_location="cpu", weights_only=False)
    m = model_from_ckpt(ck)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


class Member:
    def __init__(self, path, device=DEV):
        self.model, self.ck = load_ckpt(path, device)
        assert self.ck["names"] == ALL_CLASSES, self.ck["names"]
        self.device = device
        self.tf = build_transforms(self.ck["img"], self.ck.get("resize", "letterbox"), "none")[1]
        self.use_crop = self.ck.get("crop", "none") == "person"
        self.view = self.ck.get("view", "person")
        self.margins = tuple(self.ck.get("margins", (0.25, 0.12, 0.08)))
        self.upscale_from = self.ck.get("upscale_from")
        self.img = self.ck["img"]

    def views(self, im, box):
        """이 모델에 실제로 들어가는 크롭 이미지 목록 (dual 이면 2장)."""
        if not self.use_crop:
            return [im]
        names = DUAL_VIEWS if self.view == "dual" else (self.view,)
        return [limit_side(crop_view(im, box, v, self.margins), self.upscale_from) for v in names]

    def tensor(self, im, box):
        t = [self.tf(v) for v in self.views(im, box)]
        return torch.stack(t) if self.view == "dual" else t[0]

    @torch.no_grad()
    def logits(self, pairs):
        """pairs: [(PIL, box), ...] → (N, 5) logits."""
        x = torch.stack([self.tensor(im, b) for im, b in pairs]).to(self.device)
        return self.model(x).float().cpu().numpy()


def softmax_np(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def combine_logits(logit_list, method="soft", w=None, temps=None):
    """앙상블 결합. logit_list: [(N,5), ...]. soft = 확률 가중 평균, soft_cal = temperature 보정 후 확률 가중 평균, logit = logit 가중 평균.
    w 는 스칼라 목록 또는 클래스별 가중치 목록([[5개], ...]; 클래스별로 합이 1) 모두 가능."""
    n = len(logit_list)
    w = np.asarray(w if w is not None else [1.0 / n] * n, dtype=np.float64)
    temps = temps or [1.0] * n
    if method == "logit":
        z = sum((w[i] * logit_list[i]) for i in range(n))
        return softmax_np(z)
    ps = [softmax_np(l / (temps[i] if method == "soft_cal" else 1.0)) for i, l in enumerate(logit_list)]
    p = sum(w[i] * ps[i] for i in range(n))
    return p / p.sum(-1, keepdims=True)


def apply_bias(p, b):
    """normal 확률에 exp(b) 를 곱해 다시 정규화 (기존 operating_point_v2.apply_bias 와 같은 식)."""
    if not b:
        return p
    p = np.array(p, dtype=np.float64, copy=True)
    p[..., 0] *= np.exp(b)
    return p / p.sum(-1, keepdims=True)


def decide(p, mode="argmax", bias=0.0, thr=None):
    """판정 규칙. p: (5,) 또는 (N,5) 확률 (앙상블 결합 후, bias 적용 전).
    argmax    : normal bias 적용 후 argmax (기존 최종 모델 규칙)
    threshold : bias 적용 후, 임계값 thr[k] 이상인 경고 클래스 중 p_k / thr_k 가 가장 큰 것. 없으면 normal.
    반환: 클래스 인덱스 (정수 또는 배열)."""
    q = apply_bias(np.asarray(p, dtype=np.float64), bias)
    if mode == "argmax" or thr is None:
        return q.argmax(-1)
    t = np.asarray([thr[c] if isinstance(thr, dict) else thr[i] for i, c in enumerate(WARN)], dtype=np.float64)
    r = q[..., 1:] / np.maximum(t, 1e-6)
    k = r.argmax(-1) + 1
    return np.where(r.max(-1) >= 1.0, k, 0)


class Engine:
    """spec = dict(key, label, members=[dict(path, w=1.0, temp=1.0)], method='soft', normal_bias=0.0, mode='argmax', thresholds=None)."""

    def __init__(self, spec, device=DEV, cache=None):
        self.spec = spec
        cache = cache if cache is not None else {}
        self.members = []
        for m in spec["members"]:
            p = m["path"] if os.path.isabs(m["path"]) else os.path.join(ROOT, m["path"])
            if p not in cache:
                cache[p] = Member(p, device)
            self.members.append(cache[p])
        self.w = [m.get("w", 1.0 / len(spec["members"])) for m in spec["members"]]
        self.temps = [m.get("temp", 1.0) for m in spec["members"]]
        self.method = spec.get("method", "soft")
        self.need_crop = any(m.use_crop for m in self.members)

    def input_images(self, im, box):
        return self.members[0].views(im, box)

    def probs_batch(self, pairs):
        return combine_logits([m.logits(pairs) for m in self.members], self.method, self.w, self.temps)

    def probs(self, im, box):
        return self.probs_batch([(im, box)])[0]


class PersonDetector:
    """학습 데이터 크롭에 쓴 것과 같은 검출기 (Faster R-CNN R50-FPN v2, 긴 변 800, score ≥ 0.5)."""

    def __init__(self, device=DEV):
        import torchvision
        w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.net = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=w, box_score_thresh=0.5).eval().to(device)
        self.device = device

    @torch.no_grad()
    def boxes(self, im):
        from torchvision.transforms.functional import to_tensor
        W, H = im.size
        s = min(1.0, 800 / max(W, H))
        ims = im.resize((round(W * s), round(H * s))) if s < 1 else im
        o = self.net([to_tensor(ims).to(self.device)])[0]
        keep = (o["labels"] == 1) & (o["scores"] >= 0.5)
        return [(*[int(v / s) for v in b], 1) for b in o["boxes"][keep].cpu().numpy().tolist()]

    @staticmethod
    def choose(boxes, W, H, rule="center"):
        if not boxes:
            return None

        def area(b):
            return (b[2] - b[0]) * (b[3] - b[1])
        if rule == "center":  # predict_v2 와 같은 규칙: 크고 화면 중앙에 가까운 사람
            return max(boxes, key=lambda b: area(b) / (W * H) * (1 - 1.5 * abs((b[0] + b[2]) / 2 / W - 0.5)))
        return max(boxes, key=area)

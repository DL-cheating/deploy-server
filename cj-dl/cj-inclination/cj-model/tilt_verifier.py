"""
몸 기울기 2단계 검증 — 규칙(tilt.py)이 잡은 행동 구간을 1D CNN 이 시계열로 보고 한 번 더 판정

  규칙은 '기준 자세 대비 변화량이 임계값을 넘었나'만 봄 → 팔을 올리거나 자세를 고쳐 앉는 순간도 잡힘
  1D CNN 은 구간 전체의 움직임 모양(얼마나 천천히·오래·어느 부위가 먼저 움직였나)을 학습해서 구분

  입력: 행동 구간 앞뒤 PAD 초를 포함해 T칸으로 맞춘 시계열 (F개 특징) + 지속시간
    특징 (프레임마다, TiltDetector 가 기록):
      roll  어깨 기울기 변화(도, EMA) / 10     bow   머리 높이 변화(어깨 너비 대비, EMA)
      lat   머리 좌우 이동(EMA)                dx/dy 어깨 중심 이동 (구간 직전 3초 대비, 어깨 너비 단위)
      dsw   어깨 너비 변화 비율 (앞뒤로 기댐)   face  얼굴 가림 (0/1)   arm  팔 올림 (0/1)
      wrist 손목이 어깨보다 얼마나 위인가 (어깨 너비 단위, 두 손 중 높은 쪽)
  모델: Conv1d 2층 → 평균·최대 풀링 → 지속시간 결합 → 확률
  학습: cj-eval/train_tilt_cnn.py (규칙만 / LightGBM / 1D CNN 을 사람 단위로 빼고 비교)
  모델 파일(models/tilt_verifier.pt)이 없으면 검증 없이 규칙만 사용
"""
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"
VERIFIER_PATH = MODEL_DIR / "tilt_verifier.pt"
SEQ_FEATURES = ("roll", "bow", "lat", "dx", "dy", "dsw", "face", "arm", "wrist")
MIRROR_SIGN = np.array([-1, 1, -1, -1, 1, 1, 1, 1, 1], np.float32)   # 좌우 반전 시 부호가 바뀌는 특징
T_LEN, PAD, REF_SEC = 32, 1.0, 3.0
HIST_SEC = 90.0                     # 학생별 기록 보관 시간 (이보다 긴 행동은 앞부분이 잘림)

# 기록 한 줄: (t, roll, bow, lat, mid_x, mid_y, sw, face, arm, wrist) — 픽셀 값은 창을 만들 때 상대값으로 바꿈
RAW_LEN = 10


def frame_record(t, kp, conf, deviation, face_hidden, arm_up, kp_conf=0.5):
    """TiltDetector.update 한 번의 결과 → 기록 한 줄 (어깨가 안 보이면 None)"""
    LSH, RSH, LWR, RWR = 5, 6, 9, 10
    if min(conf[LSH], conf[RSH]) < kp_conf:
        return None
    mid = (kp[LSH] + kp[RSH]) / 2
    sw = float(np.linalg.norm(kp[LSH] - kp[RSH]))
    if sw < 1e-3:
        return None
    ups = [(kp[sh][1] - kp[wr][1]) / sw for wr, sh in ((LWR, LSH), (RWR, RSH)) if conf[wr] >= kp_conf]
    g = deviation.get
    nan = float("nan")
    return (t, g("shoulder_roll", nan) / 10.0, g("bow", nan), g("lateral", nan), float(mid[0]), float(mid[1]), sw,
            float(face_hidden), float(arm_up), max(ups) if ups else nan)


def make_window(hist, start_t, end_t):
    """기록 목록 → (T_LEN, F) 배열 + 지속시간. 구간 안 기록이 3개 미만이면 None"""
    H = np.asarray(hist, np.float64)
    if len(H) == 0:
        return None
    t = H[:, 0]
    a, b = start_t - PAD, end_t + PAD
    inside = (t >= a) & (t <= b)
    if inside.sum() < 3:
        return None
    ref = H[(t >= a - REF_SEC) & (t < a)]
    ref = ref if len(ref) >= 2 else H[inside][:2]
    mx, my, sw0 = np.nanmedian(ref[:, 4]), np.nanmedian(ref[:, 5]), np.nanmedian(ref[:, 6])
    W = H[inside]
    cols = [W[:, 1], W[:, 2], W[:, 3], (W[:, 4] - mx) / sw0, (W[:, 5] - my) / sw0, W[:, 6] / sw0 - 1.0,
            W[:, 7], W[:, 8], W[:, 9]]
    grid = np.linspace(a, b, T_LEN)
    out = np.zeros((T_LEN, len(SEQ_FEATURES)), np.float32)
    for j, c in enumerate(cols):
        ok = ~np.isnan(c)
        if ok.sum() >= 1:
            out[:, j] = np.interp(grid, W[ok, 0], c[ok])
    return out, float(end_t - start_t)


def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_net(n_feat=len(SEQ_FEATURES), ch=24, p=0.3):
    torch, nn = _torch()

    class TiltCNN(nn.Module):
        """(배치, 특징, 시간) → 로짓. 작은 2층 1D CNN (데이터가 적어 일부러 작게)"""

        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(n_feat, ch, 5, padding=2), nn.ReLU(), nn.Dropout(p),
                nn.Conv1d(ch, ch, 5, padding=4, dilation=2), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(2 * ch + 1, 16), nn.ReLU(), nn.Dropout(p), nn.Linear(16, 1))

        def forward(self, x, dur):
            h = self.conv(x)
            z = torch.cat([h.mean(2), h.amax(2), torch.log1p(dur).unsqueeze(1)], 1)
            return self.head(z).squeeze(1)

    return TiltCNN()


class TiltVerifier:
    """학습된 1D CNN 앙상블. 파일이나 torch 가 없으면 available=False"""

    def __init__(self, path=VERIFIER_PATH, threshold=None):
        self.available = False
        path = Path(path)
        if not path.exists():
            return
        try:
            torch, _ = _torch()
        except ImportError:
            print("[기울기 검증] torch 가 없어 규칙만 사용")
            return
        d = torch.load(path, map_location="cpu", weights_only=False)
        if tuple(d["features"]) != SEQ_FEATURES or d["T"] != T_LEN:
            print("[기울기 검증] 모델의 특징 구성이 코드와 다름 → 다시 학습 필요. 규칙만 사용")
            return
        self.nets = []
        for sd in d["states"]:
            net = build_net(ch=d.get("ch", 24))
            net.load_state_dict(sd)
            net.eval()
            self.nets.append(net)
        self.mu, self.sd = np.asarray(d["mu"], np.float32), np.asarray(d["sd"], np.float32)
        self.threshold = threshold if threshold is not None else d["threshold"]
        self.torch = torch
        self.available = True
        print(f"[기울기 검증] 1D CNN 사용 (기준 {self.threshold:.2f}, 학습 행동 {d.get('n_events', '?')}개)")

    def prob(self, window, duration):
        torch = self.torch
        x = torch.tensor(((window - self.mu) / self.sd).T[None], dtype=torch.float32)
        d = torch.tensor([duration], dtype=torch.float32)
        with torch.no_grad():
            return float(np.mean([torch.sigmoid(n(x, d)).item() for n in self.nets]))

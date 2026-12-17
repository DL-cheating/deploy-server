"""옷 만지기 시간 흐름 모델 (12/13) — 우리 녹화로 직접 학습한 1D-CNN

한 장면만 보면 '손이 다른 곳(얼굴·책상 밑·쪽지)으로 가다가 가슴을 스치는 순간'과 '옷을 만지는 순간'이 똑같아 보임
→ 그 순간 앞 1.2초 ~ 뒤 0.6초 관절 움직임(10장면/초, 19장면)을 보고 '옷 만지기' 확률을 냄.
뒤 0.6초를 봐야 해서 옷 만지기 판정은 0.6초 늦게 나옴 (기록 시각은 원래 시각으로 맞춤).

입력: 장면마다 코·어깨2·팔꿈치2·손목2 (어깨 가운데 원점, 어깨 너비 1, 보는 손목 쪽이 +x) x,y,보임 → 21개
모델: 1D-CNN (Conv1d 21→32 → 32, 최대 풀링, 선형) 3개 평균
학습: jh_train_touch.py (학습용 녹화, '높은 카메라 각도 흉내' 변형 포함) → models/jh_touch_seq.pt (GitHub 에 안 올라감)
없으면 이 단계는 건너뜀
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(HERE, "models", "jh_touch_seq.pt")
HZ, PAST, FUT = 10, 1.2, 0.6
STEPS = int(round((PAST + FUT) * HZ)) + 1   # 19
NEAR = 0.15      # 이 시간 안의 장면이 없으면 '안 보임'(0)으로 채움
SEQ_THR = 0.5    # 이 확률 이상이어야 셈 (임의값. 조원 영상: 0.3~0.7 모두 0.76~0.78, 12/13)

_nets = None
_ready = None


def build():
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(s, d=21, h=32):
            super().__init__()
            s.c = nn.Sequential(nn.Conv1d(d, h, 3, padding=1), nn.ReLU(), nn.Conv1d(h, h, 3, padding=1), nn.ReLU(),
                                nn.AdaptiveMaxPool1d(1))
            s.o = nn.Sequential(nn.Dropout(0.3), nn.Linear(h, 1))

        def forward(s, x):
            return s.o(s.c(x.transpose(1, 2)).squeeze(2)).squeeze(1)
    return Net()


def ready():
    global _nets, _ready
    if _ready is None:
        try:
            import torch
            if not os.path.exists(MODEL):
                raise FileNotFoundError(MODEL)
            _nets = []
            for sd in torch.load(MODEL, weights_only=True):
                n = build()
                n.load_state_dict(sd)
                n.eval()
                _nets.append(n)
            _ready = True
        except Exception as e:
            print(f"[옷 만지기 흐름 모델] 사용 안 함 ({type(e).__name__}: {e})")
            _ready = False
    return _ready


def norm(person, j):
    """장면 하나 → 21개 숫자 (어깨가 안 보이면 None)"""
    if person is None:
        return None
    k, kc = person["kxy"], person["kc"]
    if min(kc[5], kc[6]) < 0.5:
        return None
    sw = abs(k[5][0] - k[6][0])
    o = (k[5] + k[6]) / 2
    sgn = np.sign(k[j][0] - o[0]) or 1
    order = (0, 5, 6, 7, 8, 9, 10) if j == 9 else (0, 6, 5, 8, 7, 10, 9)
    v = []
    for q in order:
        v += [(k[q][0] - o[0]) / sw * sgn, (k[q][1] - o[1]) / sw, 1.0] if kc[q] >= 0.4 else [0, 0, 0]
    return np.array(v, np.float32)


def window(series, t, j):
    """series: [(시각, 사람 또는 None)] 시간순 → t 기준 (STEPS, 21)"""
    ts = np.array([s[0] for s in series])
    out = []
    for dt in np.arange(-PAST, FUT + 1e-6, 1 / HZ):
        i = int(np.argmin(abs(ts - (t + dt))))
        v = norm(series[i][1], j) if abs(ts[i] - (t + dt)) < NEAR else None
        out.append(v if v is not None else np.zeros(21, np.float32))
    return np.array(out)


def prob(series, t, j):
    if not ready():
        return None
    import torch
    x = torch.tensor(window(series, t, j)[None])
    with torch.no_grad():
        return float(np.mean([torch.sigmoid(n(x)).item() for n in _nets]))


class Delay:
    """자리 하나의 옷 만지기 판정을 FUT 초 늦춰서 냄 (뒤 장면까지 보고 판단).
    push(t, 사람, 후보 손목들, skip) → 이제 판정이 끝난 [(원래 시각, 결과, skip)]"""

    def __init__(self):
        self.hist = []      # (t, 사람)
        self.pending = []   # (t, 후보 손목들, skip)

    def push(self, t, person, cands, skip=False):
        self.hist.append((t, person))
        self.pending.append((t, cands, skip))
        out = []
        while self.pending and self.pending[0][0] <= t - FUT + 1e-6:
            tp, cs, sk = self.pending.pop(0)
            v = False
            for j in cs:
                p = prob(self.hist, tp, j)
                if p is None or p >= SEQ_THR:  # 모델이 없으면 이 단계 건너뜀
                    v = True
                    break
            out.append((tp, v, sk))
        while self.hist and self.hist[0][0] < t - (PAST + FUT + 1.0):
            self.hist.pop(0)
        return out

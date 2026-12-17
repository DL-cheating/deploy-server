"""옷 만지기 — 교실 영상으로 학습한 두 모델의 평균 (12/15)

예전 방식(영역 + MediaPipe 손 모양 + 손 사진 모델 + 1D-CNN 순서대로 통과)은 새 촬영 영상에서 F1 약 0.35.
평가 영상 9개(정답표 있음)로 직접 학습한 두 모델을 평균 내는 방식으로 바꿈.
  1) 관절 위치 모델: GradientBoosting, 손목마다 19개 숫자 (win_feat) — 같은 쪽 손목·팔꿈치, 반대쪽 손목·팔꿈치 위치
     (어깨 가운데 원점, 어깨 너비 1) + 12/15 추가: 보임 여부, 손목-코 거리, 팔꿈치 각도, 손목 속도(지금·앞 1.2초 평균),
     뒤 0.6초 이동, 몸 가운데에서 떨어진 정도, 코보다 아래 정도, 두 손목 사이 거리
  2) 관절 흐름 모델: 1D-CNN, 앞 1.2초 ~ 뒤 0.6초 관절 움직임 (jh_touch_seq.norm 과 같은 21개 숫자 × 19장면)
  두 모델 모두 12/15 부터 0라운드 정상 영상(results/collect/normal_*.npz)을 '아님'으로 같이 학습
  → 0.1초마다 (위치 모델 두 손목 중 큰 값 + 흐름 모델 두 손목 중 큰 값) / 2 → 앞뒤 1초 평균 → THR 이상이면 '만지는 중'
  → 1초 안에 이어지면 한 덩어리. 덩어리가 LONG_SEC 이상이면 1회(만짐),
     짧은 덩어리는 REP_WIN 초 안에 REP_N 번 모이면 1회(반복 터치) — 잠깐 무의식적으로 스치는 건 안 셈.
영상을 하나씩 빼고 학습해 뺀 영상으로 시험하면 (영상 9개, 셈: 2초 이상 + 1초 이하 반복) F1 0.62 (12/15, 반복 4번/120초. 정상·관절 특징 넣기 전 0.54, 예전 방식 0.35).
기준값 근거는 각 값 옆 주석 참고 (12/15).

학습: jh_train_touch_video.py → models/jh_touch_gbm.joblib, models/jh_touch_seq9.pt (GitHub 에 안 올라감)
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GBM_PATH = os.path.join(HERE, "models", "jh_touch_gbm.joblib")
SEQ_PATH = os.path.join(HERE, "models", "jh_touch_seq9.pt")

HZ, PAST, FUT = 10, 1.2, 0.6
NEAR = 0.15      # 이 시간 안의 장면이 없으면 '안 보임'(0)으로 채움
SMOOTH = 1.0     # 12/15: 앞뒤 이 시간(합계) 평균. 가장 짧게 잡을 동작(SHORT_SEC 1초)보다 길면 짧은 터치가 묻힘
THR = 0.5        # 12/15: 시작·끝 모두 0.5 (끝 0.3 시험 → 오탐만 크게 늚)
MERGE = 1.0      # 12/15: 덩어리 사이가 이 초 이하면 이어 붙임 (손을 1초 이하로 뗐다 다시 대면 같은 행동)
#   알고 있는 한계: 짧은 터치 두 번이 1초 안에 붙으면 1~2초 덩어리가 돼서 안 셈
LONG_SEC = 2.0   # 12/15: 2초 이상 이어지면 '만짐' 1회
SHORT_SEC = 1.0  # 12/15: 1초 이하 짧은 덩어리만 '반복 터치' 후보 (1~2초 사이는 안 셈)
REP_N, REP_WIN = 4, 120.0  # 12/15: 짧은 덩어리가 REP_WIN 초 안에 REP_N 번이면 '반복 터치' 1회
#   근거: 평가 영상 9개의 '평소' 구간(정답 앞뒤 2초 뺀 94분)에서 1초 이하 덩어리 1분에 0.44개 →
#   정상 응시자가 잘못 잡히는 횟수(1인 1시간): 2번/60초 7.0, 3번/60초 1.9, 4번/60초·4번/120초 0.6 →
#   같은 오탐이면 넓은 창(120초)이 천천히 반복하는 경우도 잡음. 데이터가 적어 대략값

_gbm = _nets = None
_ready = None


def build():
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(s, d=21, h=48):
            super().__init__()
            s.c = nn.Sequential(nn.Conv1d(d, h, 3, padding=1), nn.ReLU(), nn.Conv1d(h, h, 3, padding=1), nn.ReLU(),
                                nn.Conv1d(h, h, 3, padding=2, dilation=2), nn.ReLU(), nn.AdaptiveMaxPool1d(1))
            s.o = nn.Sequential(nn.Dropout(0.3), nn.Linear(h, 1))

        def forward(s, x):
            return s.o(s.c(x.transpose(1, 2)).squeeze(2)).squeeze(1)
    return Net()


def ready():
    global _gbm, _nets, _ready
    if _ready is None:
        try:
            import joblib
            import torch
            _gbm = joblib.load(GBM_PATH)
            _nets = []
            for sd in torch.load(SEQ_PATH, weights_only=True):
                n = build()
                n.load_state_dict(sd)
                n.eval()
                _nets.append(n)
            _ready = True
        except Exception as e:
            print(f"[옷 만지기 영상 학습 모델] 사용 안 함 ({type(e).__name__}: {e})")
            _ready = False
    return _ready


def win_feat(W):
    """흐름 창 (n, 19, 21) → 관절 위치 모델 입력 (n, 19). 21개 = 코·같은쪽 어깨·반대 어깨·같은 팔꿈치·반대 팔꿈치·같은 손목·반대 손목 (x, y, 보임)"""
    W = np.asarray(W, np.float32)
    c0 = int(round(PAST * HZ))
    c = W[:, c0]

    def P(a, q):
        return a[:, 3 * q:3 * q + 2], a[:, 3 * q + 2] > 0

    wr, wv = P(c, 5)
    el, ev = P(c, 3)
    wo, wov = P(c, 6)
    eo, _ = P(c, 4)
    no, nv = P(c, 0)
    sh, shv = P(c, 1)

    def dist(a, b, va, vb):
        return np.where(va & vb, np.hypot(*(a - b).T), -1)
    u, v = sh - el, wr - el
    cos = np.where(shv & ev & wv, (u * v).sum(1) / (np.hypot(*u.T) * np.hypot(*v.T) + 1e-6), 2)
    wp, wpv = P(W[:, c0 - 2], 5)
    sp = np.where(wv & wpv, np.hypot(*(wr - wp).T) / 0.2, -1)
    allw, allv = W[:, :c0 + 1, 15:17], W[:, :c0 + 1, 17] > 0
    d = np.hypot(*np.diff(allw, axis=1).transpose(2, 0, 1))
    dv = allv[:, 1:] & allv[:, :-1]
    msp = np.where(dv.sum(1) > 0, (d * dv).sum(1) / np.maximum(dv.sum(1), 1) * HZ, -1)
    wf, wfv = P(W[:, -1], 5)
    fut = np.where(wv & wfv, np.hypot(*(wf - wr).T), -1)
    return np.column_stack([wr, el, wo, eo, wv, ev, nv, dist(wr, no, wv, nv), cos, sp, msp, fut,
                            np.where(wv, np.abs(wr[:, 0]), -1), np.where(wv & nv, wr[:, 1] - no[:, 1], -9),
                            dist(wr, wo, wv, wov)]).astype(np.float32)


def seq_feat(person, j):
    from jh_rules.jh_touch_seq import norm
    return norm(person, j)


def window(ts, feats, t):
    out = []
    for dt in np.arange(-PAST, FUT + 1e-6, 1 / HZ):
        i = int(np.argmin(abs(ts - (t + dt))))
        v = feats[i] if abs(ts[i] - (t + dt)) < NEAR else None
        out.append(v if v is not None else np.zeros(21, np.float32))
    return np.array(out, np.float32)


def episodes_to_events(eps):
    """덩어리 [(시작, 끝)] → 기록할 [(시작, 끝, 'long'|'rep')]"""
    out, short = [], []
    for a, b in eps:
        if b - a >= LONG_SEC:
            out.append((a, b, "long"))
        elif b - a <= SHORT_SEC:
            short.append((a, b))
    i = 0
    while i + REP_N - 1 < len(short):
        if short[i + REP_N - 1][0] - short[i][0] <= REP_WIN:
            out.append((short[i][0], short[i + REP_N - 1][1], "rep"))
            i += REP_N
        else:
            i += 1
    return sorted(out)


class Seat:
    """자리 하나. push(t, 사람) 를 장면마다 부르고, 끝나면 finish(). 결과는 log 에 기록.
    판정은 뒤 장면까지 봐야 해서 약 1.1초 늦게 나오고, 덩어리는 끝난 뒤에 기록됨 (기록 시각은 원래 시각)."""

    def __init__(self, seat, log, tap_name, hold_name):
        from jh_rules.jh_common import fmt
        self.fmt = fmt
        self.seat, self.log, self.tap_name, self.hold_name = seat, log, tap_name, hold_name
        self.hist = []        # (t, 사람)
        self.next_t = None    # 다음 판정 시각 (0.1초 간격, 장면 시각 기준)
        self.samples = []     # (t, 확률)
        self.sm_i = 0         # 평균을 아직 안 낸 첫 샘플
        self.eps = []         # 덩어리 [시작, 끝]
        self.short = []       # 아직 '반복'으로 안 묶인 짧은 덩어리
        self.count = self.long = 0
        self.active = False

    def _prob(self, i):
        ts = np.array([h[0] for h in self.hist])
        t, p = self.hist[i]
        import torch
        g = q = None
        for j in (9, 10):
            if seq_feat(p, j) is None:
                continue
            feats = [seq_feat(h[1], j) for h in self.hist]
            w = window(ts, feats, t)[None]
            gj = float(_gbm.predict_proba(win_feat(w))[0, 1])
            with torch.no_grad():
                qj = float(np.mean([torch.sigmoid(n(torch.tensor(w))).item() for n in _nets]))
            g = gj if g is None else max(g, gj)
            q = qj if q is None else max(q, qj)
        if q is None:
            return None
        return (g + q) / 2

    def push(self, t, person, skip=False):
        if not ready():
            return
        self.hist.append((t, None if skip else person))
        # 뒤 FUT 초까지 들어온 장면을 0.1초 간격으로 판정
        for i, (tp, p) in enumerate(self.hist):
            if tp > t - FUT + 1e-6:
                break
            if self.next_t is not None and tp < self.next_t - 1e-6:
                continue
            self.next_t = tp + 0.1
            pr = self._prob(i)
            if pr is not None:
                self.samples.append((tp, pr))
        self._smooth(t - FUT - SMOOTH / 2)
        while self.hist and self.hist[0][0] < t - (PAST + FUT + 2.0):
            self.hist.pop(0)

    def _smooth(self, upto):
        """upto 시각까지의 샘플은 앞뒤 평균을 낼 수 있음 → 덩어리 만들기"""
        while self.sm_i < len(self.samples) and self.samples[self.sm_i][0] <= upto + 1e-6:
            t0 = self.samples[self.sm_i][0]
            vals = [p for t, p in self.samples if t0 - SMOOTH / 2 <= t <= t0 + SMOOTH / 2]
            on = np.mean(vals) >= THR
            self.active = on
            if on:
                if self.eps and t0 - self.eps[-1][1] <= MERGE:
                    self.eps[-1][1] = t0
                else:
                    self._close_old(t0)
                    self.eps.append([t0, t0])
            self.sm_i += 1
        # 오래된 샘플 정리
        keep_from = (self.samples[self.sm_i][0] if self.sm_i < len(self.samples) else upto) - SMOOTH
        drop = 0
        while drop < self.sm_i and self.samples[drop][0] < keep_from:
            drop += 1
        del self.samples[:drop]
        self.sm_i -= drop

    def _close_old(self, now):
        """끝난 덩어리를 기록"""
        while self.eps and (now is None or now - self.eps[0][1] > MERGE):
            a, b = self.eps.pop(0)
            if b - a >= LONG_SEC:
                self._write(a, b, self.hold_name)
                self.long += 1
            elif b - a <= SHORT_SEC:
                self.short.append((a, b))
                self.short = [s for s in self.short if a - s[0] <= REP_WIN]
                if len(self.short) >= REP_N:
                    self._write(self.short[0][0], self.short[-1][1], self.tap_name)
                    self.short = []
            if now is None and not self.eps:
                break

    def _write(self, a, b, kind):
        self.count += 1
        self.log.append([self.seat["id"], self.seat["exam_no"], kind, self.fmt(a), self.fmt(b), round(b - a, 1)])

    def close(self, t=None):
        self.finish()

    def finish(self):
        if not ready():
            return
        if self.hist:
            t = self.hist[-1][0]
            for i, (tp, _) in enumerate(self.hist):
                if self.next_t is not None and tp < self.next_t - 1e-6:
                    continue
                self.next_t = tp + 0.1
                pr = self._prob(i)
                if pr is not None:
                    self.samples.append((tp, pr))
            self._smooth(t + 99)
        self._close_old(None)
        self.active = False

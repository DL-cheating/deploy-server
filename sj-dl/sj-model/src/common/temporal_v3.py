"""연속 프레임 기반 예측 안정화 (EXP 06) — 학습은 이미지 단위 그대로, 추론 단계에서만 사용.

BehaviorTracker 하나가 한 사람의 시간 순 예측을 받아:
  1) 최근 smooth_s 초의 확률을 이동평균 → 일시적인 오분류 완화
  2) 판정 규칙(common_v3.decide)으로 프레임별 행동 결정
  3) 행동별 상태 기계: min_on_s 초 이상 이어지면 '행동 시작', min_off_s 초 이상 끊기면 '행동 종료'
     → 같은 행동이 이어지는 동안은 1회로만 센다 (중복 카운트 방지)
  4) 출력: 쪽지·건네기·휴대폰 = 한 번이라도 확정되면 1 (래치), 두리번거리기 = 확정된 구간 수(누적 횟수)

시간 기준(초)으로 동작하므로 웹캠(수십 fps)과 평가셋(초당 2프레임) 모두 같은 코드로 처리한다.
"""
import os
import sys
import collections

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R  # noqa: E402
from common_v3 import ALL_CLASSES, WARN, decide

DEFAULTS = dict(smooth_s=1.0, min_on_s=1.0, min_off_s=1.0)


class BehaviorTracker:
    def __init__(self, mode="argmax", bias=0.0, thr=None, smooth_s=1.0, min_on_s=1.0, min_off_s=1.0):
        self.mode, self.bias, self.thr = mode, bias, thr
        self.smooth_s, self.min_on_s, self.min_off_s = smooth_s, min_on_s, min_off_s
        self.reset()

    def reset(self):
        self.buf = collections.deque()          # (t, prob)
        self.on_since = {c: None for c in WARN}  # 후보 구간 시작 시각
        self.last_seen = {c: None for c in WARN}
        self.active = {c: False for c in WARN}   # 확정된 행동이 진행 중인가
        self.counts = {c: 0 for c in WARN}       # 확정된 구간 수
        self.events = []                         # dict(label, start, end)
        self.t_last = None

    def update(self, t, prob):
        """t: 초 단위 시각(단조 증가), prob: (5,) → dict(label, smooth, started=[...], ended=[...])."""
        prob = np.asarray(prob, dtype=np.float64)
        self.buf.append((t, prob))
        while self.buf and t - self.buf[0][0] > self.smooth_s + 1e-9:
            self.buf.popleft()
        sm = np.mean([p for _, p in self.buf], axis=0)
        k = int(decide(sm, self.mode, self.bias, self.thr))
        lab = ALL_CLASSES[k]
        started, ended = [], []
        for c in WARN:
            if lab == c:
                if self.on_since[c] is None:
                    self.on_since[c] = t
                self.last_seen[c] = t
                if not self.active[c] and t - self.on_since[c] >= self.min_on_s - 1e-9:
                    self.active[c] = True
                    self.counts[c] += 1
                    self.events.append(dict(label=c, start=self.on_since[c], end=None))
                    started.append(c)
            else:
                gap = None if self.last_seen[c] is None else t - self.last_seen[c]
                if self.active[c]:
                    if gap is not None and gap >= self.min_off_s - 1e-9:
                        self.active[c] = False
                        self.on_since[c] = None
                        for e in reversed(self.events):
                            if e["label"] == c and e["end"] is None:
                                e["end"] = self.last_seen[c]
                                break
                        ended.append(c)
                elif self.on_since[c] is not None and (gap is None or gap >= min(self.min_off_s, 0.5) - 1e-9):
                    self.on_since[c] = None      # 확정 전 후보가 끊기면 버림 (일시적 오분류 제거)
        self.t_last = t
        return dict(label=lab, smooth=sm, started=started, ended=ended)

    def outputs(self):
        """최종 출력 형식: 쪽지/건네기/휴대폰 0·1, 두리번거리기 누적 횟수."""
        return dict(note=int(self.counts["note"] > 0), passing=int(self.counts["passing"] > 0),
                    phone_use=int(self.counts["phone_use"] > 0), looking_around_count=int(self.counts["looking_around"]))

    def close(self):
        for e in self.events:
            if e["end"] is None:
                e["end"] = self.last_seen[e["label"]]
        return self.events


def run_sequence(times, probs, **kw):
    """한 사람의 시계열 전체를 처리 → (프레임별 라벨 인덱스 배열, 이벤트 목록, 출력)."""
    tr = BehaviorTracker(**kw)
    labs = [ALL_CLASSES.index(tr.update(float(t), p)["label"]) for t, p in zip(times, probs)]
    return np.array(labs), tr.close(), tr.outputs()

"""
몸 기울기 변화 감지 모듈 (YOLO-pose 키포인트 기반, 학습 불필요)

전제: 카메라는 교실 앞 벽 높은 곳(시계 위치)에서 학생들을 내려다봄
      평소 자세 = 고개를 숙이고 문제를 푸는 자세

흐름: 키포인트 → 머리 키포인트별 '어깨 대비 높이'(어깨 너비로 정규화)
      → 처음 N초로 개인 기준값 보정 (문제 푸는 자세가 기준)
      → 기준보다 더 많이 숙였는지 / 몸을 기울였는지 판단
      → 지속시간 + 히스테리시스 상태머신으로 '횟수' 집계

위에서 내려다보는 카메라 특성:
  - 깊게 숙이면 코·눈이 머리에 가려져 안 보임 → '얼굴 가림'도 깊은 숙임 증거로 사용
  - 보이는 키포인트 조합이 프레임마다 바뀌어도 값이 튀지 않도록
    키포인트마다 따로 기준값을 두고, '기준 대비 변화량'의 평균을 사용

cv2/torch 의존성이 없어서 다른 모델(왼쪽·오른쪽 귀 만지기)과 병합할 때 그대로 import 가능.
※ predict.py가 이 파일을 import 하므로 병합 시 반드시 함께 포함할 것.
"""
import math
from dataclasses import dataclass, field

import numpy as np

# COCO 17 keypoints 인덱스 (YOLO-pose 기본)
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH = 0, 1, 2, 3, 4, 5, 6
LWR, RWR = 9, 10
HEAD_KPS = (NOSE, LEYE, REYE, LEAR, REAR)
FACE_KPS = (NOSE, LEYE, REYE)

# 특징 → (변화량 음수일 때 이름, 양수일 때 이름). 좌/우는 학생 본인 기준
FEATURE_LABELS = {
    "bow":           ("bow_deep", "head_up"),      # 머리 높이 (어깨 대비)
    "shoulder_roll": ("lean_right", "lean_left"),  # 어깨 기울기 (몸 좌우 기울임)
    "lateral":       ("shift_right", "shift_left"),# 머리가 어깨 중심에서 좌우로 이동
}


@dataclass
class TiltConfig:
    kp_conf: float = 0.5          # 이 신뢰도 이상인 키포인트만 사용
    face_hidden_conf: float = 0.3 # 코·두 눈이 모두 이 값 미만이면 '얼굴 가림'
    ema_alpha: float = 0.7        # 스무딩 (작을수록 부드럽지만 반응 느림). CPU 4~5 FPS라 0.4면 짧은 숙임이 묻혀서 0.7
    calib_sec: float = 3.0        # 기준 자세(문제 푸는 자세) 보정 시간(초)
    z_th: float = 3.0             # 기준 흔들림(std)의 몇 배를 넘으면 이상으로 볼지

    # 기준 대비 최소 변화량 (std가 아주 작을 때 과민 반응 방지)
    min_dev: dict = field(default_factory=lambda: {
        "bow": 0.2,              # 어깨 너비의 20%만큼 머리가 더 내려감 (다리 보기·아래 훑기 ≈ 0.3~0.6)
        "shoulder_roll": 8.0,    # 도 (12/14: 6도·0.7초 → 8도·1.5초. 어깨만 기운 오탐(팔 뻗기·기지개)이 오탐의 절반이었음)
        "lateral": 0.2,          # 어깨 너비 대비 (고개를 옆으로 빼서 옆자리·옆 바닥 보기)
    })
    # 이 시간(초) 이상 지속돼야 1회. 필기하며 잠깐 숙이는 건 무시하도록 bow는 길게
    min_dur: dict = field(default_factory=lambda: {
        "bow": 0.4, "shoulder_roll": 1.5, "lateral": 1.0,   # bow: 아래를 순간적으로 훑는 것도 잡도록 짧게
    })
    # 어느 방향만 셀지: "neg"(음수만), "pos"(양수만), "both"
    #   bow는 '더 숙임'(음수)만. 고개 드는 건(칠판·시계 보기) 정상이라 안 셈
    sided: dict = field(default_factory=lambda: {
        "bow": "neg", "shoulder_roll": "both", "lateral": "both",
    })
    enabled: tuple = ("bow", "shoulder_roll", "lateral")

    release_ratio: float = 0.7    # 임계값의 이 비율 아래로 돌아와야 정상 복귀
    face_hidden_as_bow: bool = True  # 보정 땐 얼굴이 보였는데 지금 가려지면 깊은 숙임으로 판단
    adapt_rate: float = 0.002     # 정상 상태일 때 기준값을 아주 천천히 갱신 (장시간 자세 변화 대응)
    lost_reset_sec: float = 1.0   # 이 시간 이상 사람을 놓치면 진행 중이던 판정 초기화
    # 보정 안정성: 보정 동안 흔들림(std)이 이보다 크면 '움직이는 중'으로 보고 보정을 다시 함 (최대 calib_retries 회)
    #   (보정 중 움직이면 std가 커져 임계값 = z_th×std 가 크게 잡히고, 이후 내내 둔감해지던 문제)
    calib_max_std: dict = field(default_factory=lambda: {"roll": 3.0, "v": 0.08, "h": 0.08})
    calib_retries: int = 3
    th_cap: float = 1.25          # 임계값 상한 = min_dev × th_cap (흔들림이 커도 이 이상 둔감해지지 않음)
    # 한 번의 행동 = 1건: 몸 기울기·숙임이 겹쳐서(또는 merge_gap 초 안에 이어서) 일어나면 하나로 묶어 기록
    #   (몸을 크게 기울이면 머리도 내려가고, 깊이 숙이면 어깨도 기울어 같은 동작이 2건으로 세지던 문제)
    merge_gap: float = 2.0     # 1.0이면 기울였다 잠깐 돌아와 다시 기울인 한 동작이 2건으로 나뉨 (12/11 5인 영상)
    roll_max: float = 60.0        # 어깨 기울기 변화가 이보다 크면 키포인트 오검출(좌우 어깨 뒤바뀜)로 보고 무시
    # 팔을 올리면(귀·머리·안경 만지기, 턱 괴기) 그쪽 어깨가 따라 올라가 어깨 기울기로 잡힘
    #   → 손목이 어깨선보다 (어깨 너비 × arm_up) 넘게 위면 그 프레임은 어깨 기울기 판단을 쉼 (None = 끔)
    #   음수 = 어깨선보다 조금 아래까지 '올린 팔'로 봄 (위에서 내려다보는 카메라라 머리에 손을 대도 손목이 어깨선 근처)
    #   (12/14 개발 영상: 0~+0.2 효과 없음, -0.2 정밀도 56→61% 재현율 그대로, -0.3부터 맞던 기록도 빠짐 → 여유 두고 -0.2)
    arm_up: float = -0.2
    # 기준 자세 = 최근 base_window 초 동안 자세의 중앙값 (None = 처음 보정값 고정 + adapt_rate 로 아주 천천히만 갱신)
    #   (12/14 검증 영상: 처음 3초 허리 펴고 앉았다가 숙여 쓰면, 평소 필기 자세가 내내 bow_deep 으로 잡혀 30~110초 기록)
    #   중앙값이라 창의 절반보다 짧은 행동은 기준을 끌고 가지 못함. 창이 base_min_sec 만큼 찰 때까지는 처음 보정값 사용
    base_window: float = 90.0     # (12/14 학습 영상 30~120초 비교: 90초가 재현율 33/39 그대로, 정밀도 35→41%, 정상 영상 3.6→2.8건/분)
    base_min_sec: float = 10.0


def extract_raw(kp: np.ndarray, conf: np.ndarray, cfg: TiltConfig):
    """
    kp: (17,2) 픽셀 좌표, conf: (17,)
    반환: (raw dict, face_hidden) / 어깨가 안 보이면 (None, False)
      raw 키: "v{i}" 머리 키포인트 i의 어깨 위 높이 / 어깨너비
              "h{i}" 머리 키포인트 i의 어깨 중심 대비 좌우 위치 / 어깨너비
              "roll" 어깨선 각도(도)
    """
    if min(conf[LSH], conf[RSH]) < cfg.kp_conf:
        return None, False
    ls, rs = kp[LSH], kp[RSH]
    mid = (ls + rs) / 2
    sw = float(np.linalg.norm(ls - rs))
    if sw < 1e-3:
        return None, False

    # 이미지 y는 아래로 증가. 정면에서 보면 학생의 왼쪽 어깨가 화면 오른쪽
    raw = {"roll": math.degrees(math.atan2(ls[1] - rs[1], ls[0] - rs[0]))}
    for i in HEAD_KPS:
        if conf[i] >= cfg.kp_conf:
            raw[f"v{i}"] = float((mid[1] - kp[i][1]) / sw)
            raw[f"h{i}"] = float((kp[i][0] - mid[0]) / sw)
    face_hidden = all(conf[i] < cfg.face_hidden_conf for i in FACE_KPS)
    return raw, face_hidden


class _FeatureState:
    """특징 하나에 대한 NORMAL/ALERT 상태머신"""

    def __init__(self, sided="both"):
        self.sided = sided
        self.state = "NORMAL"
        self.over_since = None
        self.count = 0
        self.direction = 0
        self.alert_start = None   # 행동이 실제로 시작된 시각 (임계값을 처음 넘은 순간)
        self.peak = 0.0           # 행동 중 최대 강도 (임계값 대비 배수)

    def magnitude(self, dev):
        if self.sided == "neg":
            return -dev
        if self.sided == "pos":
            return dev
        return abs(dev)

    def step(self, dev, th, t, min_dur, release_ratio):
        """반환: 'start'(행동 확정·카운트) / 'end'(정상 복귀) / None"""
        mag = self.magnitude(dev)
        if self.state == "NORMAL":
            if mag > th:
                if self.over_since is None:
                    self.over_since = t
                if t - self.over_since >= min_dur:
                    self.state = "ALERT"
                    self.count += 1
                    self.direction = -1 if dev < 0 else 1
                    self.alert_start = self.over_since
                    self.peak = mag / th
                    return "start"
            else:
                self.over_since = None
        else:
            self.peak = max(self.peak, mag / th)
            if mag < th * release_ratio:
                self.state, self.over_since = "NORMAL", None
                return "end"
        return None


class TiltDetector:
    """학생 1명당 1개 사용 (추적 ID별로 생성)

    verifier : tilt_verifier.TiltVerifier (2단계 1D CNN 검증). 주면 끝난 행동마다 확률을 매겨
               기준 미만이면 ended 대신 out["rejected"] 로 보내고 횟수에서 뺌
    keep_hist: 시계열 기록 보관 (검증·학습 데이터 수집용. verifier 를 주면 자동으로 켜짐)
    """

    def __init__(self, cfg: TiltConfig = None, verifier=None, keep_hist=False):
        self.cfg = cfg or TiltConfig()
        self.verifier = verifier if verifier is not None and verifier.available else None
        self.keep_hist = keep_hist or self.verifier is not None
        self.hist = []
        self.reset()

    def reset(self):
        """기준 자세 재보정 (카운트도 초기화)"""
        self.calib_buf, self.calib_start = {}, None
        self.calib_face_visible = 0
        self.calib_frames = 0
        self.calib_tries = 0
        self.base, self.std = None, None
        self.face_in_base = False
        self.ema = {}
        self.states = {k: _FeatureState(self.cfg.sided.get(k, "both")) for k in self.cfg.enabled}
        self.last_seen = None
        self.win, self.win_next = [], None     # base_window 용 (t, raw) 기록, 다음 기준 갱신 시각
        self.episode = None          # 진행 중인 행동 묶음 {labels, start_t, peak, active, quiet_since}
        self.n_episodes = 0

    @property
    def calibrated(self):
        return self.base is not None

    # ---- 기준 대비 변화량 계산 ---------------------------------------------
    def _avg_dev(self, raw, prefix):
        """보이는 머리 키포인트들의 '기준 대비 변화량' 평균 (+ 사용한 키 목록, 평균 std)"""
        keys = [f"{prefix}{i}" for i in HEAD_KPS if f"{prefix}{i}" in raw and f"{prefix}{i}" in self.base]
        if not keys:
            return None, [], None
        dev = float(np.mean([raw[k] - self.base[k] for k in keys]))
        std = float(np.mean([self.std[k] for k in keys]))
        return dev, keys, std

    def _th(self, feature, std):
        """임계값 = z_th × 기준 흔들림, 단 min_dev ~ min_dev × th_cap 범위로 제한"""
        lo = self.cfg.min_dev[feature]
        return float(np.clip(self.cfg.z_th * std, lo, lo * self.cfg.th_cap)) if std is not None else lo

    def _unstable(self, std):
        """보정 중 흔들림이 큰 항목 목록 (켜진 감지 항목에 해당하는 것만)"""
        lim, cfg, bad = self.cfg.calib_max_std, self.cfg, []
        if "shoulder_roll" in cfg.enabled and std.get("roll", 0.0) > lim["roll"]:
            bad.append(f"roll {std['roll']:.1f}deg")
        for f, pre in (("bow", "v"), ("lateral", "h")):
            vals = [v for k, v in std.items() if k.startswith(pre)]
            if f in cfg.enabled and vals and float(np.mean(vals)) > lim[pre]:
                bad.append(f"{pre} {float(np.mean(vals)):.2f}")
        return bad

    def _roll_base(self, raw, t):
        """최근 base_window 초 자세의 중앙값으로 기준 갱신 (1초마다). 각도는 현재 기준 대비 차이로 중앙값"""
        cfg = self.cfg
        self.win.append((t, raw))
        while self.win and self.win[0][0] < t - cfg.base_window:
            self.win.pop(0)
        if self.win_next is not None and t < self.win_next:
            return
        self.win_next = t + 1.0
        if t - self.win[0][0] < min(cfg.base_min_sec, cfg.base_window):
            return
        need = max(5, len(self.win) // 3)
        for k in self.base:
            vals = [r[k] for _, r in self.win if k in r]
            if len(vals) < need:
                continue
            if k == "roll":
                d = [(v - self.base[k] + 180.0) % 360.0 - 180.0 for v in vals]
                self.base[k] += float(np.median(d))
            else:
                self.base[k] = float(np.median(vals))

    def _arm_up(self, kp, conf):
        """손목이 같은 쪽 어깨보다 어깨 너비 × cfg.arm_up 넘게 위에 있나"""
        if self.cfg.arm_up is None:
            return False
        sw = float(np.linalg.norm(kp[LSH] - kp[RSH]))
        for wr, sh in ((LWR, LSH), (RWR, RSH)):
            if conf[wr] >= self.cfg.kp_conf and kp[sh][1] - kp[wr][1] > self.cfg.arm_up * sw:
                return True
        return False

    def _deviations(self, raw, face_hidden, arm_up=False):
        """특징별 (변화량, 임계값, 기여한 raw 키들)"""
        cfg, out = self.cfg, {}
        if "bow" in cfg.enabled:
            dev, keys, std = self._avg_dev(raw, "v")
            th = self._th("bow", std)
            if face_hidden and cfg.face_hidden_as_bow and self.face_in_base:
                # 보정 땐 얼굴이 보였는데 지금은 가려짐 → 깊게 숙인 것으로 간주
                dev = min(dev if dev is not None else 0.0, -2.0 * th)
            if dev is not None:
                out["bow"] = (dev, th, keys)
        if "lateral" in cfg.enabled:
            dev, keys, std = self._avg_dev(raw, "h")
            if dev is not None:
                out["lateral"] = (dev, self._th("lateral", std), keys)
        if "shoulder_roll" in cfg.enabled and "roll" in self.base and not arm_up:
            dev = (raw["roll"] - self.base["roll"] + 180.0) % 360.0 - 180.0   # ±180° 경계 넘김 보정
            # 앉은 사람이 어깨를 60도 넘게 기울일 수는 없음 → 왼쪽·오른쪽 어깨 키포인트가 뒤바뀐 오검출로 보고 이번 프레임은 건너뜀
            #   (12/11 갤탭 테스트: 손으로 귀를 만질 때 어깨가 뒤바뀌어 162도로 튀며 lean_right 1회 오탐)
            if abs(dev) <= cfg.roll_max:
                out["shoulder_roll"] = (dev, self._th("shoulder_roll", self.std["roll"]), ["roll"])
        return out

    # ---- 메인 --------------------------------------------------------------
    def update(self, kp, conf, t: float):
        """
        한 프레임 처리. t는 초 단위 시간(실시간: time.time() 기반, 영상: frame_idx / fps)
        반환 dict:
          status: 'no_person' | 'calibrating' | 'normal' | 'alert'
          deviation / threshold: 특징별 기준 대비 변화량과 임계값
          events: 이번 프레임에 새로 확정된 행동 (겹친 특징은 하나로 묶음, feature = "tilt")
                  [{feature, label, start_t(시작 시각), t(확정 시각)}]
          ended:  이번 프레임에 끝난 행동. label = 묶인 특징들 (예: "lean_right+bow_deep")
                  [{feature, label, start_t, end_t, duration(초), peak(최대 강도, 임계값 배수)}]
          feature_events / feature_ended: 묶기 전 특징별 이벤트 (디버그용)
          counts: 누적 횟수, active: 진행 중인 행동, face_hidden: 얼굴 가림 여부
        """
        cfg = self.cfg
        out = {"status": "no_person", "deviation": {}, "threshold": {}, "events": [], "ended": [], "rejected": [],
               "counts": self.counts(), "active": [], "face_hidden": False}

        raw = None
        if kp is not None:
            raw, face_hidden = extract_raw(np.asarray(kp), np.asarray(conf), cfg)
        if raw is None:
            if self.last_seen is not None and t - self.last_seen > cfg.lost_reset_sec:
                for s in self.states.values():
                    s.over_since = None
            out["ended"], out["rejected"] = self._verify(self._episode_step([], [], t))
            out["counts"] = self.counts()
            return out
        self.last_seen = t
        out["face_hidden"] = face_hidden

        # 1) 기준 자세 보정 (문제 푸는 자세)
        if not self.calibrated:
            if self.calib_start is None:
                self.calib_start = t
            for k, v in raw.items():
                self.calib_buf.setdefault(k, []).append(v)
            self.calib_frames += 1
            self.calib_face_visible += int(not face_hidden)
            out["status"] = "calibrating"
            out["calib_progress"] = min(1.0, (t - self.calib_start) / cfg.calib_sec)
            if t - self.calib_start >= cfg.calib_sec:
                # 보정 시간의 절반 이상 보인 키포인트만 기준으로 채택
                need = max(3, self.calib_frames // 2)
                buf = {k: v for k, v in self.calib_buf.items() if len(v) >= need}
                # 움직임 판단은 std (자세가 바뀌는 중이면 다시 보정)
                # 임계값용 흔들림은 MAD (잠깐 움직인 몇 프레임 때문에 둔감해지지 않게)
                std = {k: float(np.std(v)) for k, v in buf.items()}
                mad = {k: float(1.4826 * np.median(np.abs(np.asarray(v) - np.median(v)))) for k, v in buf.items()}
                bad = self._unstable(std)
                if bad and self.calib_tries < cfg.calib_retries:
                    # 움직이는 중 → 이번 보정은 버리고 다시 (가만히 있을 때의 자세를 기준으로)
                    self.calib_tries += 1
                    self.calib_buf, self.calib_start = {}, t
                    self.calib_frames = self.calib_face_visible = 0
                    out["calib_retry"] = (self.calib_tries, bad)
                    return out
                self.base = {k: float(np.median(v)) for k, v in buf.items()}
                self.std = mad
                self.face_in_base = self.calib_face_visible >= self.calib_frames * 0.7
                out["calib_done"] = bad      # 빈 리스트 = 안정적으로 보정됨
            return out

        # 2) 기준 대비 변화량 + 스무딩 → 3) 상태머신
        if cfg.base_window:
            self._roll_base(raw, t)
        any_alert = False
        arm_up = self._arm_up(np.asarray(kp), np.asarray(conf))
        out["arm_up"] = arm_up
        for k, (dev, th, keys) in self._deviations(raw, face_hidden, arm_up).items():
            self.ema[k] = dev if k not in self.ema else cfg.ema_alpha * dev + (1 - cfg.ema_alpha) * self.ema[k]
            d = self.ema[k]
            out["deviation"][k], out["threshold"][k] = d, th
            st = self.states[k]
            ev = st.step(d, th, t, cfg.min_dur[k], cfg.release_ratio)
            if ev == "start":
                out["events"].append({"feature": k, "label": self.label(k, st.direction),
                                      "start_t": st.alert_start, "t": t})
            elif ev == "end":
                out["ended"].append(self._ended(k, st, t))
            any_alert |= st.state == "ALERT"

            # 정상 범위 안에서 조용히 있을 때만 기준값을 천천히 따라가게 함 (base_window 를 쓰면 그쪽이 기준을 정함)
            if not cfg.base_window and cfg.adapt_rate > 0 and st.state == "NORMAL" and abs(d) < th * 0.5:
                for rk in keys:
                    if rk in raw:
                        diff = raw[rk] - self.base[rk]
                        if rk == "roll":
                            diff = (diff + 180.0) % 360.0 - 180.0
                        self.base[rk] += cfg.adapt_rate * diff

        if self.keep_hist:
            from tilt_verifier import HIST_SEC, frame_record
            r = frame_record(t, np.asarray(kp), np.asarray(conf), out["deviation"], face_hidden, arm_up, cfg.kp_conf)
            if r is not None:
                self.hist.append(r)
                keep_from = min(t - HIST_SEC, self.episode["start_t"] - 5.0) if self.episode else t - HIST_SEC
                while self.hist and self.hist[0][0] < keep_from:
                    self.hist.pop(0)

        out["feature_events"], out["feature_ended"] = out["events"], out["ended"]
        out["events"], out["ended"] = [], []
        out["ended"], out["rejected"] = self._verify(
            self._episode_step(out["feature_events"], out["feature_ended"], t, out["events"]))
        out["status"] = "alert" if any_alert else "normal"
        out["counts"] = self.counts()
        out["active"] = [self.label(k, s.direction) for k, s in self.states.items() if s.state == "ALERT"]
        return out

    # ---- 행동 묶기 ------------------------------------------------------
    def _episode_step(self, f_events, f_ended, t, new_events=None):
        """특징별 시작·종료 → 묶음 단위 시작·종료. 반환: 끝난 묶음 목록 (new_events에 시작 묶음 추가)"""
        ep = self.episode
        for ev in f_events:
            if ep is None:                                # 새 행동 시작 → 1건
                ep = self.episode = {"labels": [ev["label"]], "start_t": ev["start_t"], "peak": 0.0,
                                     "active": set(), "quiet_since": None}
                self.n_episodes += 1
                if new_events is not None:
                    new_events.append({"feature": "tilt", "label": ev["label"], "start_t": ev["start_t"], "t": ev["t"]})
            else:                                         # 같은 행동에 다른 특징이 겹침 → 이름만 추가
                if ev["label"] not in ep["labels"]:
                    ep["labels"].append(ev["label"])
                ep["start_t"] = min(ep["start_t"], ev["start_t"])
            ep["active"].add(ev["feature"])
            ep["quiet_since"] = None
        for e in f_ended:
            if ep is None:
                continue
            ep["active"].discard(e["feature"])
            ep["peak"] = max(ep["peak"], e["peak"])
            if not ep["active"]:
                ep["quiet_since"] = e["end_t"]
        if ep is not None and not ep["active"] and ep["quiet_since"] is not None \
                and t - ep["quiet_since"] >= self.cfg.merge_gap:
            return [self._finish_episode()]
        return []

    def _verify(self, ended):
        """끝난 행동 → (통과, 탈락). 검증기가 없거나 기록이 부족하면 모두 통과"""
        if self.verifier is None or not ended:
            return ended, []
        from tilt_verifier import make_window
        keep, rej = [], []
        for e in ended:
            w = make_window(self.hist, e["start_t"], e["end_t"])
            if w is not None:
                e["verify"] = self.verifier.prob(*w)
                if e["verify"] < self.verifier.threshold:
                    self.n_episodes -= 1
                    rej.append(e)
                    continue
            keep.append(e)
        return keep, rej

    def _finish_episode(self, end_t=None):
        ep, self.episode = self.episode, None
        end_t = ep["quiet_since"] if ep["quiet_since"] is not None else end_t
        return {"feature": "tilt", "label": "+".join(ep["labels"]), "start_t": ep["start_t"],
                "end_t": end_t, "duration": end_t - ep["start_t"], "peak": ep["peak"]}

    def _ended(self, k, st, end_t):
        return {"feature": k, "label": self.label(k, st.direction), "start_t": st.alert_start,
                "end_t": end_t, "duration": end_t - st.alert_start, "peak": st.peak}

    def close_open(self, end_t=None):
        """진행 중인 행동을 강제로 종료 처리 (프로그램 종료·학생이 화면에서 사라졌을 때)
        end_t를 안 주면 마지막으로 보인 시각으로 종료"""
        end_t = end_t if end_t is not None else self.last_seen
        f_ended = []
        for k, st in self.states.items():
            if st.state == "ALERT" and end_t is not None:
                f_ended.append(self._ended(k, st, end_t))
                st.state, st.over_since = "NORMAL", None
        if self.episode is None:
            return []
        done = self._episode_step([], f_ended, end_t if end_t is not None else 0.0)
        if self.episode is None:
            return self._verify(done)[0]
        return self._verify([self._finish_episode(end_t)])[0]   # 아직 묶음 대기 중이어도 지금 마감 (검증 탈락은 제외)

    @staticmethod
    def label(k, direction):
        neg, pos = FEATURE_LABELS[k]
        return neg if direction < 0 else pos

    def counts(self):
        return {k: s.count for k, s in self.states.items()}

    def total(self):
        """행동 횟수 (겹친 특징은 1건으로 묶은 수)"""
        return self.n_episodes

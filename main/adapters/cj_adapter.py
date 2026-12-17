"""cj: 귀 만지기(2단계 검증 포함) + 몸 기울기. 자리 번호(D01…)도 cj가 매기고 다른 팀원 결과를 이 자리에 붙인다.

채점 코드(cj-eval/run_eval.py)의 포즈 캐시·자리 배정·기울기 설정을 그대로 써서 채점 때와 같은 결과가 나오게 한다.
"""
from collections import defaultdict

import numpy as np

import run_eval as R                    # paths.add_paths() 뒤에 import
from ear_detector import EarDetector

MODULE = "cj"
EAR_WAIT = 0.5      # 귀: 시작 확정 뒤 이만큼 기다리고, 그동안 2단계 검증 확률 평균이 기준 이상일 때 경고
                    # 12/16 개발 영상(부정행위5인) 비교: 바로 경고 43% 취소 / 0.3초 8% / 0.5초 3% / 1초부터 미리 경고 놓침


class _StrictFinder:
    """--cache-only: 손가락 검색 결과가 캐시에 없으면 멈춤 (MediaPipe 없이 캐시만)"""
    available = True

    def find(self, *a, **k):
        from adapters.frame_cache import CacheMiss
        raise CacheMiss("[cj] 손가락 캐시에 없는 장면")


class _VerifyCache:
    """2단계 검증 확률을 (프레임 번호, 사람·귀 위치) 기준으로 저장 → main/cache/cj_verify/. 영상 없이 다시 돌릴 수 있게"""

    def __init__(self, verifier, path):
        import pickle
        self.v, self.path, self.i, self.dirty = verifier, path, None, False
        self.memo = pickle.load(open(path, "rb")) if path.exists() else {}
        if self.memo:
            print(f"[cj] 검증 캐시 {len(self.memo)}개 사용: {path.name}")

    def __getattr__(self, k):
        return getattr(self.v, k)

    def probs(self, frame, items):
        key = (self.i, tuple((side, round(float(kp[0][0]), 1), round(float(kp[0][1]), 1)) for kp, conf, side, _ in items))
        if key not in self.memo:
            from adapters.frame_cache import FrameCache, CacheMiss
            if FrameCache.STRICT:
                raise CacheMiss(f"[cj] 검증 캐시에 없는 장면 (프레임 {self.i})")
            self.memo[key] = self.v.probs(frame, items)
            self.dirty = True
        return self.memo[key]

    def save(self):
        if self.dirty:
            import pickle
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pickle.dump(self.memo, open(self.path, "wb"))
            self.dirty = False


class CjAdapter:
    def __init__(self, name, video, stride, ans=None, live=False, fingers=True):
        import paths
        from adapters.frame_cache import FrameCache
        self.name, self.video, self.live = name, video, live
        if live:                                                   # 웹캠 실시간: 포즈·자리는 live.py 가 프레임마다 채움 (캐시·영상 없음)
            self.data, self.start, self.frames = {"frames": []}, 0.0, {}
        else:
            self.data = R.load_data(name, video, stride, ans)      # 포즈·자리 (캐시 없으면 YOLO로 새로 계산)
            self.start = self.data.get("start", 0.0)
            self.frames = {i: (t, rows) for i, t, rows in self.data["frames"]}
        strict = FrameCache.STRICT
        if strict:                                                 # --cache-only: 검증 모델의 이미지 특징 추출기는 안 불러옴
            import verifier as V
            V.Embedder = lambda: None
        self.ear = EarDetector(verify=True, finger_conf=R.FINGER_CONF, fingers=fingers and not strict)
        self.cf = None
        suf = "" if R.FINGER_CONF == 0.3 else "_c" + str(R.FINGER_CONF).replace(".", "")
        if (self.ear.finder is not None or strict) and not live:   # 실시간은 프레임 번호가 영상과 무관 → 캐시 안 씀
            self.cf = R.CachedFinder(self.ear.finder or _StrictFinder(),
                                     R.EVAL / "cache" / f"{name}_{R.POSE.stem}_{R.IMGSZ}_s{stride}_fingers{suf}.pkl")
            self.ear.finder = self.cf
        self.vc = None
        if self.ear.verifier is not None and not live:
            th = f"{self.ear.verifier.threshold:.2f}".replace(".", "")
            self.vc = _VerifyCache(self.ear.verifier, paths.MAIN / "cache" / "cj_verify" / f"{name}_s{stride}_c{suf}_th{th}.pkl")
            self.ear.verifier = self.vc
        self.tilt = {}
        self.events = []
        self.rows = []                   # 가장 최근 cj 프레임의 사람들 → 다른 모듈의 자리 찾기에 씀
        self.now = 0.0                   # 지금 처리 중인 시각
        # 실시간 알림: cj 는 행동이 끝나고 검증까지 마쳐야 기록됨 → 그 전에 '시작 확정'(검증 전) 순간에 먼저 경고.
        # 끝나고 검증 통과 = 그 경고가 맞음 (alert_sec = 시작 확정 시각), 탈락 = 경고 취소 (self.cancelled).
        # 판정·기록(시작·끝·건수)은 그대로라 채점 결과는 안 바뀜
        self.pending = defaultdict(list)  # (자리, 'tilt' 또는 귀 좌우) → [{t0 시작 확정, start, alert 경고 시각|None}]
        self.cancelled = []

    def wants(self, i):
        return i in self.frames

    def update(self, i, frame):
        t, rows = self.frames[i]
        self.rows, self.now = rows, t
        for sid, pid, box, kp, cf in rows:
            if sid is None:
                continue
            d = self.tilt.setdefault(sid, R.tilt_detector())
            r = d.update(kp, cf, t)
            for ev in r["events"]:
                self.pending[(sid, "tilt")].append(dict(t0=ev["t"], start=ev["start_t"], alert=ev["t"]))   # 기울기는 바로 (취소 0건)
            for e in r["ended"]:
                self._add(sid, e, "tilt")
            for e in r.get("rejected", []):
                self._cancel(sid, e, "tilt")
        people = [(sid, kp, c) for sid, pid, box, kp, c in rows if sid is not None]
        if people:
            if self.cf:
                self.cf.frame_idx = i
            if self.vc:
                self.vc.i = i
            out = self.ear.update(frame, t, people)
            for sid, ev in out["events"]:
                self.pending[(sid, ev["label"])].append(dict(t0=ev["t"], start=ev["start_t"], alert=None))
            self._gate_ear(t)
            for sid, e in out["ended"]:
                self._add(sid, e, "ear")
            for sid, e in out.get("rejected", []):
                self._cancel(sid, e, "ear")

    def close(self):
        for sid, d in self.tilt.items():
            for e in d.close_open():
                self._add(sid, e, "tilt")
        for sid, e in self.ear.close():
            self._add(sid, e, "ear")
        if self.cf:
            self.cf.save()
        if self.vc:
            self.vc.save()
        for (sid, key), lst in self.pending.items():    # 경고했는데 끝까지 확정 안 된 것 (영상 끝에서 검증 탈락 등)
            for p in lst:
                if p["alert"] is not None:
                    self.cancelled.append(dict(seat_id=sid, behavior="tilt" if key == "tilt" else "ear_touch",
                                               start_sec=p["start"], end_sec=self.now, alert_sec=p["alert"],
                                               module=MODULE, detail="영상 끝까지 확정 안 됨"))
        return self.events

    def _gate_ear(self, t):
        """귀 경고: 시작 확정 + EAR_WAIT 초가 지났고, 시작부터 지금까지 검증 확률 평균이 기준 이상이면 경고"""
        v = self.ear.verifier
        for (sid, key), lst in self.pending.items():
            if key == "tilt":
                continue
            for p in lst:
                if p["alert"] is not None or t < p["t0"] + EAR_WAIT:
                    continue
                ps = [q for ts, q in self.ear.vprob.get((sid, key), []) if p["start"] - 0.05 <= ts <= t + 0.05]
                if v is None or (ps and sum(ps) / len(ps) >= v.threshold):
                    p["alert"] = t

    def _early(self, sid, e, kind):
        """끝난 행동과 짝인 미리 경고 시각 (가장 오래된 것부터). 미리 경고를 못 했으면 None"""
        lst = self.pending.get((sid, "tilt" if kind == "tilt" else e["label"]))
        return lst.pop(0)["alert"] if lst else None

    def _cancel(self, sid, e, kind):
        a = self._early(sid, e, kind)
        if a is not None:                                  # 미리 경고했던 것만 '취소'로 남김
            self.cancelled.append(dict(seat_id=sid, behavior="ear_touch" if kind == "ear" else "tilt",
                                       start_sec=e["start_t"], end_sec=self.now, alert_sec=a, module=MODULE,
                                       detail=f"{e['label']} 검증 탈락 ({e.get('verify', 0):.2f}) → {self.now:.1f}초에 취소"))

    def _add(self, sid, e, kind):
        detail = e["label"]
        if kind == "ear" and "verify" in e:
            detail += f" (검증 {e['verify']:.2f})"
        early = self._early(sid, e, kind)
        detail += f" / 확정 {self.now:.1f}초"
        self.events.append(dict(seat_id=sid, behavior="ear_touch" if kind == "ear" else "tilt",
                                start_sec=e["start_t"], end_sec=e["end_t"], module=MODULE, detail=detail,
                                alert_sec=early if early is not None else self.now))   # 알림 = 시작 확정 순간


# ---------------------------------------------------------------- 자리 찾기 (다른 팀원 박스 → cj 자리)
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def seat_of_person_box(box, rows, min_iou=0.3):
    """사람 박스 → IoU가 가장 큰 cj 학생의 자리"""
    best, sid = min_iou, None
    for s, pid, b, kp, cf in rows:
        if s is None:
            continue
        v = iou(box, b)
        if v >= best:
            best, sid = v, s
    return sid


def head_height(kp, cf):
    """(어깨 중앙 y - 코·눈 y) / 어깨 너비. 작을수록 고개를 숙임. 못 재면 None"""
    if min(cf[5], cf[6]) < 0.3:
        return None
    pts = [kp[j][1] for j in (0, 1, 2) if cf[j] >= 0.3]
    sw = abs(kp[5][0] - kp[6][0])
    if not pts or sw < 5:
        return None
    return float(((kp[5][1] + kp[6][1]) / 2 - np.mean(pts)) / sw)


def seat_of_face_box(box, rows, with_dist=False):
    """얼굴 박스 → 코(없으면 눈)가 얼굴 박스 안에 있고 중심에 가장 가까운 cj 학생의 자리"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w = max(box[2] - box[0], 1.0)
    best, sid = 1.0 * w, None                    # 얼굴 너비 이상 떨어지면 다른 사람
    for s, pid, b, kp, cf in rows:
        if s is None:
            continue
        pts = [kp[j] for j in (0, 1, 2) if cf[j] >= 0.3]
        if not pts:
            continue
        px, py = np.mean(pts, axis=0)
        d = float(np.hypot(px - cx, py - cy))
        if d < best:
            best, sid = d, s
    return (sid, best) if with_dist else sid

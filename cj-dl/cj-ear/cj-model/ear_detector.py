"""
귀 만지기 감지 부품 (왼쪽·오른쪽 한 번에) — 팀 통합 프로그램에서 import 해서 쓰는 용도

통합 프로그램이 할 일 (카메라·자세 인식·자리 번호는 통합 쪽에서 한 번만):
    from ear_detector import EarDetector
    ear = EarDetector()
    매 프레임:
        people = [(책상번호, kp(17,2), conf(17,)), ...]     # YOLO-pose 결과 중 자리에 배정된 학생만
        out = ear.update(frame, t, people)                  # t = 초 단위 시간
        for sid, ev in out["events"]: ...   # 행동 확정 (시작)  ev: {feature, label, start_t, t}
        for sid, e in out["ended"]:  ...    # 행동 종료        e : {feature, label, start_t, end_t, duration, peak}
    끝날 때:
        for sid, e in ear.close(): ...      # 진행 중이던 행동 마감

  label(행동 이름): "left_ear" / "right_ear" — 학생 본인 기준 좌우
  이벤트 형식은 cj-inclination(tilt.py)과 같음 → 같은 기록기(EventRecorder)로 모아서 저장 가능

판단 방식 (cj-leftear / cj-rightear 와 같은 규칙):
  - 학생마다 귀 주변을 MediaPipe 손 모델로 다시 봐서 실제 손가락 끝 위치 확인 (양쪽 귀를 한 번에 검색)
  - 손가락이 어느 귀에 더 가까운지로 왼쪽/오른쪽 구분, 턱·입·볼은 제외
  - 손가락 모델이 없거나 손을 못 찾으면 팔꿈치→손목 방향으로 손끝을 추정 (포즈 키포인트만 사용)
  - 점수(0~1) → 학생·좌우별 TouchCounter 로 '지속시간 + 손 뗀 뒤 여유' 기준 횟수 집계
  - (2단계, models/ear_verifier.pkl 이 있으면) 후보 프레임마다 손 모양 좌표 + 귀 주변 이미지로 학습 모델이
    '진짜 귀 만지기' 확률을 매기고, 행동이 끝날 때 평균이 기준 미만이면 버림 (out["rejected"], 횟수에서 뺌)
    → 안경 벗기·머리 넘기기·턱 괴기 오탐 감소. 시작 알림(events)은 검증 전이라 최종 판정은 ended 기준
"""
import numpy as np

from common import SIDES, FingerFinder, TouchCounter, finger_search_area, rule_score
from verifier import EarVerifier, frame_features

EAR_SIDES = tuple(SIDES)          # ("left_ear", "right_ear")
BOTH_REACH = 2.4                  # 손가락 검색 범위 (얼굴 폭 배수). 양쪽 귀를 한 번에 볼 땐 두 귀 거리의 절반만큼 넓힘


class EarDetector:
    """
    on / off  : 점수가 on 이상이면 '만지는 중', off 아래로 내려오면 종료 후보
    dur       : on 이상이 이 시간(초) 이어지면 1회로 확정 (짧을수록 빨리 잡음)
    release   : 손 뗀 상태가 이 시간(초) 이어져야 종료 (잠깐 떨어졌다 다시 만지면 같은 1회)
    forget    : 이 시간(초) 이상 안 보인 학생은 진행 중인 행동을 마감하고 정리
    fingers   : MediaPipe 손가락 모델 사용 여부 (설치 안 돼 있으면 자동으로 끔)
    finger_max: 프레임당 손가락 검색 최대 인원 (1명 약 20ms). 손이 머리 근처인 학생 먼저, 나머지는 돌아가며
    verify    : 2단계 검증 모델 사용 (모델 파일이 없으면 자동으로 끔)
    verify_th : 검증 기준 (None = 모델에 저장된 값). 높이면 오탐↓ 놓침↑
    finger_conf: 손가락 모델 확신도 기준 (12/15: 0.3→0.2. 손 후보를 넓게 찾고 2단계 검증이 걸러냄)
    """

    VERIFY_MIN = 0.4              # 규칙 점수가 이 이상인 프레임만 검증 모델에 넣음 (학습 때와 같은 조건)
    HOLD_NO_WRIST = 1.0           # 만지는 중 손목이 잠깐 안 보이면(소매·머리카락에 가림) 이 시간(초)까지는 '판단 불가'로 유지
                                  #   (0점으로 처리하면 한 번 만진 게 두 번으로 나뉨. 1.5초는 따로 만진 두 번이 합쳐짐 — 12/11 카메라 테스트)

    def __init__(self, on=0.6, off=0.4, dur=0.2, release=0.5, forget=10.0, fingers=True, finger_max=8,
                 verify=True, verify_th=None, finger_conf=0.2):
        self.on, self.off, self.dur, self.release, self.forget = on, off, dur, release, forget
        self.finger_max = finger_max
        self.finder = FingerFinder(conf=finger_conf) if fingers else None
        if self.finder is not None and not self.finder.available:
            self.finder = None
        self.counters = {}            # (책상번호, side) → TouchCounter
        self.last_seen = {}           # 책상번호 → 마지막으로 보인 시각
        self.finger_cache = {}        # 책상번호 → (시각, 손가락 결과)
        self.finger_last = {}         # 책상번호 → 마지막 검색 시각
        self.verifier = EarVerifier(threshold=verify_th) if verify else None
        if self.verifier is not None and not self.verifier.available:
            self.verifier = None
        self.vprob = {}               # (책상번호, side) → [(시각, 검증 확률)]
        self.last_touch = {}          # (책상번호, side) → 마지막으로 손이 귀 근처였던 시각

    # ------------------------------------------------------------------ 내부
    def _counter(self, pid, side):
        key = (pid, side)
        if key not in self.counters:
            self.counters[key] = TouchCounter(label=side, on_th=self.on, off_th=self.off,
                                              min_dur=self.dur, release=self.release)
        return self.counters[key]

    def _search_fingers(self, frame, t, people):
        """학생별 손가락 21점 목록 {책상번호: [손별 (21,2)]}. 양쪽 귀를 한 번에 검색 (학생당 1회)"""
        if self.finder is None:
            return {}
        cand = []
        for pid, kp, conf in people:
            areas = [a for a in (finger_search_area(kp, conf, s) for s in EAR_SIDES) if a is not None]
            if not areas:
                continue                                   # 두 손 모두 확실히 책상·무릎 → 건너뜀
            priority = any(a[2] for a in areas)            # 손목이 머리 근처로 보이는 학생 먼저
            face_w = areas[0][1]
            if len(areas) == 2:                            # 두 귀 가운데를 중심으로 양쪽 귀가 다 들어가게
                center = (areas[0][0] + areas[1][0]) / 2
                reach = BOTH_REACH + 0.5 * float(np.linalg.norm(areas[0][0] - areas[1][0])) / face_w
            else:
                center, reach = areas[0][0], BOTH_REACH
            cand.append((not priority, self.finger_last.get(pid, -1e9), pid, center, face_w, reach))
        found = {}
        for k, (_, _, pid, center, face_w, reach) in enumerate(sorted(cand, key=lambda c: (c[0], c[1]))):
            if k < self.finger_max:
                found[pid] = self.finder.find(frame, center, face_w, reach)
                self.finger_cache[pid], self.finger_last[pid] = (t, found[pid]), t
            elif pid in self.finger_cache and t - self.finger_cache[pid][0] <= 0.5:
                found[pid] = self.finger_cache[pid][1]     # 이번에 못 본 학생은 0.5초 안의 이전 결과
        return found

    # ------------------------------------------------------------------ 공개
    def update(self, frame, t, people):
        """
        frame : BGR 이미지 (손가락 검색용)
        t     : 초 단위 시간
        people: [(책상번호, kp(17,2), conf(17,))] — 자리에 배정된 학생만
        반환 dict:
          events: [(책상번호, ev)]  이번 프레임에 확정된 행동  ev = {feature, label, start_t, t}
          ended : [(책상번호, e)]   이번 프레임에 끝난 행동    e  = {feature, label, start_t, end_t, duration, peak}
          info  : [{pid, side, score, p, state, count, dist, reason, dbg}]  화면 표시·진단 기록용
        """
        out = {"events": [], "ended": [], "info": [], "rejected": []}
        fingers_of = self._search_fingers(frame, t, people)
        seen, scored, vitems = set(), [], []
        for pid, kp, conf in people:
            seen.add(pid)
            self.last_seen[pid] = t
            for side in EAR_SIDES:
                score, dist, dbg = rule_score(kp, conf, side, fingers=fingers_of.get(pid))
                scored.append((pid, side, score, dist, dbg))
                if self.verifier is not None and score is not None and score >= self.VERIFY_MIN:
                    f = frame_features(kp, conf, side, score, dbg)
                    if f is not None:
                        vitems.append((pid, side, (kp, conf, side, f)))
        if vitems:
            for (pid, side, _), pr in zip(vitems, self.verifier.probs(frame, [v[2] for v in vitems])):
                if pr is not None:
                    h = self.vprob.setdefault((pid, side), [])
                    h.append((t, pr))
                    c = self.counters.get((pid, side))
                    cut = min(t - 60, c.alert_start) if c is not None and c.state == "ALERT" else t - 60
                    while h and h[0][0] < cut:          # 행동으로 이어지지 않은 오래된 기록 정리
                        h.pop(0)
        for pid, side, score, dist, dbg in scored:
            c = self._counter(pid, side)
            if score is not None and score >= self.off:
                self.last_touch[(pid, side)] = t
            elif (dbg["reason"] == "no wrist" and c.state == "ALERT"
                  and t - self.last_touch.get((pid, side), -1e9) <= self.HOLD_NO_WRIST):
                score = None                       # 손목이 가려진 것 → 손을 뗐다고 보지 않음
            r = c.update(score, t)
            out["events"] += [(pid, ev) for ev in r["events"]]
            self._finish(out, pid, side, r["ended"])
            out["info"].append({"pid": pid, "side": side, "score": score, "p": r["p"], "state": c.state,
                                "count": c.count, "dist": dist, "reason": dbg["reason"], "dbg": dbg})
        # 이번 프레임에 안 보인 학생: 판단 불가로 처리, 오래 안 보이면 마감
        for (pid, side), c in self.counters.items():
            if pid not in seen and pid in self.last_seen:
                c.update(None, t)
        for pid in [p for p, ts in self.last_seen.items() if t - ts > self.forget]:
            self.last_seen.pop(pid)
            for side in EAR_SIDES:
                if (pid, side) in self.counters:
                    self._finish(out, pid, side, self.counters[(pid, side)].close_open())
        return out

    def _finish(self, out, pid, side, ended):
        """끝난 행동을 검증 → 통과는 out["ended"], 탈락은 out["rejected"] (횟수에서 뺌)"""
        hist = self.vprob.get((pid, side), [])
        for e in ended:
            ps = [p for ts, p in hist if e["start_t"] - 0.05 <= ts <= e["end_t"] + 0.05]
            if self.verifier is not None and ps:
                e["verify"] = float(sum(ps) / len(ps))
                if e["verify"] < self.verifier.threshold:
                    self.counters[(pid, side)].count -= 1
                    out["rejected"].append((pid, e))
                    continue
            out["ended"].append((pid, e))
        if ended and hist:                       # 끝난 행동 이전 기록은 정리
            last = max(e["end_t"] for e in ended)
            self.vprob[(pid, side)] = [h for h in hist if h[0] > last]

    def close(self):
        """프로그램 종료 시 진행 중인 행동 마감 → [(책상번호, e)] (검증 탈락은 제외)"""
        out = {"ended": [], "rejected": []}
        for (pid, side), c in self.counters.items():
            self._finish(out, pid, side, c.close_open())
        return out["ended"]

    def counts(self):
        """{책상번호: {"left_ear": n, "right_ear": n}}"""
        res = {}
        for (pid, side), c in self.counters.items():
            res.setdefault(pid, {s: 0 for s in EAR_SIDES})[side] = c.count
        return res

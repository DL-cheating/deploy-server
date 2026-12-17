"""sy: 안경 쓰기·벗기 + 필기. sy 코드는 그대로 부르고, sy의 사람 번호(#n)를 cj 자리 번호로 바꾼다.

- 안경: sy webcam/test.py 처럼 1초에 한 번 collect_observations → GlassesTracker.update
- 필기: sy webcam/test_writing_efficientnet.py 의 WebcamWritingPredictor.predict_frame (기본 0.2초마다)
"""
from collections import Counter, defaultdict

from dataclasses import replace
from math import isfinite

import numpy as np

from adapters.cj_adapter import head_height, seat_of_face_box, seat_of_person_box

MODULE = "sy"


def _seat(votes, ident):
    c = votes.get(ident)
    return c.most_common(1)[0][0] if c else None


class SyGlassesAdapter:
    """bow_skip: 고개를 평소보다 이만큼 이상 숙인 순간의 안경 점수는 '판단 불가'로 넘김 (None = 끔).
    12/15 부정행위5인: 벗기 오인식 9건 중 6건이 고개 숙임(-0.07~-0.23), 실제 벗기 3건은 고개를 듦(+0.19 이상)
    by_seat : sy 추적 번호 대신 cj 자리로 사람 구분. 부정행위5인 벗기 오인식 9 → 3(숙임 거르기) → 1(자리 구분), 실제 3건 유지"""
    BASE_SEC, BASE_MIN = 90.0, 10        # 평소 고개 높이 = 지난 90초 중앙값 (기록 10개 이상일 때만 거름)

    def __init__(self, bow_skip=0.05, by_seat=True, detector="auto", wearers=None, cache_name=None):
        import cv2
        from glasses_tracker import GlassesTracker, collect_observations
        from glasses_transitions import GlassesState
        self.State, self.by_seat, self.states = GlassesState, by_seat, {}
        # wearers: 시험 시작 때 안경 쓴 자리 집합 (프론트 입력 / 답지 '# 안경:'). 주면 그 자리는 '씀'에서 시작하고
        #          나머지 자리는 안경 판정을 하지 않음 (안 쓰는 학생의 오인식 제거). None = 모름 (첫 확실한 점수로 시작)
        self.wearers = None if wearers is None else set(wearers)
        from test import make_detectors                    # sy-dl/webcam/test.py
        from adapters.frame_cache import FrameCache
        cv2.setNumThreads(1)
        self.collect = collect_observations
        if FrameCache.STRICT:                              # --cache-only: 모델 없이 캐시(1초마다 얼굴·안경 점수)만
            self.predictor = self.person_detector = self.fallback = None
            self.detector_name = "GroupGlassesPredictor" if detector == "yunet" else "ScrfdGlassesPredictor"
        elif detector == "yunet":                            # SCRFD 파일이 있어도 YuNet (비교용)
            from group_faces import GroupGlassesPredictor
            from test import MODEL_DIR
            self.predictor = GroupGlassesPredictor(MODEL_DIR / "models")
            self.person_detector, self.fallback = self.predictor.person_detector, None
        else:                                              # auto: %LOCALAPPDATA%/sy-DL/research-models 에 SCRFD 가 있으면 SCRFD
            self.predictor, self.person_detector, self.fallback = make_detectors()
        if self.predictor is not None:
            self.detector_name = type(self.predictor).__name__
        # 캐시: 1초마다의 얼굴·안경 점수 관측(collect_observations 결과)만 저장. 숙임 거르기·자리 판정은 매번 그대로
        from adapters.frame_cache import FrameCache
        self.cache = FrameCache("sy_glasses", cache_name, self.detector_name)
        self.tracker = GlassesTracker()
        self.last_sec = -1
        self.votes = defaultdict(Counter)                  # sy 사람 번호 → 자리 투표
        self.raw = []                                      # (sy 번호, 변화)
        self.events = []
        self.bow_skip = bow_skip
        self.heads = defaultdict(list)                     # 자리 → [(t, 고개 높이)]
        self.skipped = 0

    def wants(self, t):
        return int(t) > self.last_sec

    def _bowed(self, t, cj_rows):
        """지금 고개를 평소보다 bow_skip 이상 숙인 자리들"""
        out = set()
        for sid, pid, box, kp, cf in cj_rows:
            if sid is None:
                continue
            hh = head_height(kp, cf)
            if hh is None:
                continue
            h = self.heads[sid]
            h.append((t, hh))
            while h and h[0][0] < t - self.BASE_SEC:
                h.pop(0)
            if self.bow_skip is not None and len(h) >= self.BASE_MIN:
                if hh < float(np.median([v for _, v in h])) - self.bow_skip:
                    out.add(sid)
        return out

    def update(self, t, frame, cj_rows):
        self.last_sec = int(t)
        obs = self.cache.get(t, lambda: self.collect(frame, self.predictor, self.person_detector, self.fallback))
        bowed = self._bowed(t, cj_rows)
        if bowed:
            new = []
            for o in obs:
                if o.wearing_score is not None and seat_of_face_box(o.box, cj_rows) in bowed:
                    o = replace(o, wearing_score=None)      # 숙인 얼굴은 안경이 안 보여 '벗음'으로 오인 → 판단 불가
                    self.skipped += 1
                new.append(o)
            obs = new
        if self.by_seat:
            self._update_by_seat(t, obs, cj_rows)
            return
        views, changes = self.tracker.update(obs, t)
        for v in views:
            if v.box is not None and v.observed:
                sid = seat_of_face_box(v.box, cj_rows)
                if sid is not None:
                    self.votes[v.person][sid] += 1
        self.raw += changes

    def _update_by_seat(self, t, obs, cj_rows):
        """sy 추적 번호 대신 cj 자리로 사람 구분 (12/15: 이웃이 고개를 들 때 sy 번호가 뒤바뀌어 남의 점수가 붙는 오인식).
        판정 규칙은 sy GlassesTracker.update 와 같음: 처음 확실한 점수로 시작 상태, 눌린 얼굴의 '벗음' 무시, 3번 연속 확인"""
        best = {}                                          # 자리 → (거리, 관측)
        for o in obs:
            if o.wearing_score is None and o.box == o.anchor:
                continue                                   # 얼굴 없이 사람 박스만 있는 관측
            sid, d = seat_of_face_box(o.box, cj_rows, with_dist=True)
            if sid is not None and (sid not in best or d < best[sid][0]):
                best[sid] = (d, o)
        seats = {r[0] for r in cj_rows if r[0] is not None} | set(self.states)
        for sid in sorted(seats):
            if self.wearers is not None and sid not in self.wearers:
                continue                                   # 안경 안 쓰는 학생
            o = best.get(sid, (None, None))[1]
            score = o.wearing_score if o is not None else None
            observed = score is not None and isfinite(score)
            st = self.states.get(sid)
            if st is None:
                st = self.states[sid] = self.State(initial_state=1 if self.wearers is not None else None)
            if st.state is None and observed and (score <= st.removal_max_score or score >= .60):
                st = self.states[sid] = self.State(initial_state=int(score >= .50))
            evidence = score
            if st.state == 1 and observed and score <= st.removal_max_score:
                left, top, right, bottom = o.box
                if bottom - top < .75 * (right - left):
                    evidence = None
            ch = st.update(t, evidence)
            if ch is not None:
                self.raw.append((sid, ch))

    def close(self):
        self.cache.save()
        for ident, ch in self.raw:
            sid = ident if self.by_seat else _seat(self.votes, ident)
            start = ch.evidence_times[0] if ch.evidence_times else ch.confirmed_at
            self.events.append(dict(seat_id=sid, behavior="glasses_on" if ch.current else "glasses_off",
                                    start_sec=start, end_sec=ch.confirmed_at, module=MODULE,
                                    alert_sec=ch.confirmed_at,     # 알림 = 연속 확인으로 바뀜이 확정된 순간
                                    detail=("자리추적" if self.by_seat else f"sy#{ident}") +
                                           f" {ch.previous}->{ch.current}"))
        return self.events


class SyWritingAdapter:
    def __init__(self, every=0.2, gap=1.0):
        import cv2
        from test_writing_efficientnet import WebcamWritingPredictor, latest_checkpoint
        cv2.setNumThreads(1)
        ckpt = latest_checkpoint(require_grip=True)
        if ckpt is None:
            raise FileNotFoundError("sy 필기 체크포인트(efficientnet_b0.pt + 손 판정 모델)를 찾을 수 없습니다")
        self.ckpt = ckpt
        self.pred = WebcamWritingPredictor(ckpt)
        self.every, self.gap = every, gap
        self.last_t = -1e9
        self.votes = defaultdict(Counter)
        self.open = {}                                     # sy 번호 → [시작, 마지막 1 시각, 횟수]
        self.spans = []                                    # (sy 번호, 시작, 끝, 횟수)
        self.ids = None

    def wants(self, t):
        return t - self.last_t >= self.every - 1e-6

    def update(self, t, frame, cj_rows):
        self.last_t = t
        boxes, labels = self.pred.predict_frame(frame, t)
        ids = self._ids_for(boxes)
        for ident, box, lab in zip(ids, boxes, labels):
            sid = seat_of_person_box(box, cj_rows)
            if sid is not None:
                self.votes[ident][sid] += 1
            if lab == 1:
                o = self.open.get(ident)
                if o is None:
                    self.open[ident] = [t, t, 1]
                else:
                    o[1], o[2] = t, o[2] + 1
        for ident in list(self.open):                    # 1초 넘게 필기가 아니면 구간 마감
            if t - self.open[ident][1] > self.gap:
                self.spans.append((ident, *self.open.pop(ident)))

    def _ids_for(self, boxes):
        """predict_frame 이 track_boxes 로 매긴 번호를 박스와 짝지음 (마지막 갱신 시각·박스가 같은 추적)"""
        out = []
        for b in boxes:
            best = None
            for ident, tr in self.pred.tracker.tracks.items():
                if tr.last_seen == self.last_t and (tr.box == b).all():
                    best = ident
                    break
            out.append(best)
        return out

    def close(self):
        for ident in list(self.open):
            self.spans.append((ident, *self.open.pop(ident)))
        # sy 추적 번호가 중간에 바뀌어도(같은 사람 #9→#11) 자리가 같으면 gap 초 안의 구간을 하나로 이음
        merged = []                                        # [자리, 시작, 끝, 횟수, {sy 번호}]
        for ident, s, e, n in sorted(self.spans, key=lambda x: x[1]):
            sid = _seat(self.votes, ident)
            prev = next((m for m in reversed(merged) if m[0] == sid and sid is not None), None)
            if prev is not None and s - prev[2] <= self.gap:
                prev[2], prev[3] = max(prev[2], e), prev[3] + n
                prev[4].add(ident)
            else:
                merged.append([sid, s, e, n, {ident}])
        return [dict(seat_id=sid, behavior="writing", start_sec=s, end_sec=e, module=MODULE,
                     detail="sy#" + ",".join(map(str, sorted(ids))) + f" {n}회")
                for sid, s, e, n, ids in merged]


class SyExamEndWriting:
    """시험 종료 신호 뒤에도 필기 중인지 (12/15 결정: 필기는 평소엔 안 돌리고 종료 시점에만 판정 → 계산량 대폭 감소)

    exam_end 초부터 window 초 동안 every 초마다 sy WebcamWritingPredictor 판정. warmup 초 전부터 미리 돌려 sy 판정 이력 안정.
    자리마다 필기(1) 판정이 min_sec 초 이상 쌓이면 writing_after_end. 실시간에서는 프론트 '시험 종료' 버튼이 exam_end.
    """

    def __init__(self, exam_end, window=5.0, every=0.2, warmup=2.0, min_sec=1.0, pred=None):
        import cv2
        from test_writing_efficientnet import WebcamWritingPredictor, latest_checkpoint
        cv2.setNumThreads(1)
        ckpt = latest_checkpoint(require_grip=True)
        if ckpt is None:
            raise FileNotFoundError("sy 필기 체크포인트(efficientnet_b0.pt + 손 판정 모델)를 찾을 수 없습니다")
        self.ckpt, self.pred = ckpt, pred or WebcamWritingPredictor(ckpt)   # pred: 미리 불러 둔 모델 (서버가 시험 시작 때 준비)
        self.end, self.window, self.every, self.warmup, self.min_sec = exam_end, window, every, warmup, min_sec
        self.last_t = -1e9
        self.seen, self.hits, self.first = Counter(), Counter(), {}

    def wants(self, t):
        return (self.end - self.warmup <= t <= self.end + self.window) and t - self.last_t >= self.every - 1e-6

    def update(self, t, frame, cj_rows):
        self.last_t = t
        boxes, labels = self.pred.predict_frame(frame, t)
        if t < self.end:
            return                                         # 준비 구간: 판정 이력만 쌓음
        for box, lab in zip(boxes, labels):
            sid = seat_of_person_box(box, cj_rows)
            if sid is None:
                continue
            self.seen[sid] += 1
            if lab == 1:
                self.hits[sid] += 1
                self.first.setdefault(sid, t)

    def ready(self):
        """지금까지 필기가 min_sec 초 이상 쌓인 자리 (실시간 알림용: 쌓이는 즉시 경고). close 와 같은 기준"""
        return [sid for sid in sorted(self.seen) if self.hits[sid] * self.every >= self.min_sec]

    def close(self):
        print(f"[종료 후 필기] 종료 {self.end:.1f}초부터 {self.window:.0f}초, {self.every}초마다 판정 (자리: 필기/관측)")
        print("   " + ", ".join(f"{s} {self.hits[s]}/{self.seen[s]}" for s in sorted(self.seen)))
        out = []
        for sid in sorted(self.seen):
            if self.hits[sid] * self.every >= self.min_sec:
                out.append(dict(seat_id=sid, behavior="writing_after_end", start_sec=self.first[sid],
                                end_sec=self.end + self.window, module=MODULE,
                                detail=f"종료 후 필기 {self.hits[sid]}/{self.seen[sid]}회"))
        return out

"""sj: 사람별 행동 분류 (쪽지 note, 건네기 passing, 두리번 looking_around, 휴대폰 phone_use).
sj 코드(exam_api.ExamBackend · 모델 final_v4)는 고치지 않고 그대로 부른다.

- 판정 간격: sj 영상 점검 모드(exam_api --video, prepare_t1.frames)와 같은 1초 3장 (같은 프레임 번호)
- 행동 구간: sj BehaviorTracker 가 확정한 구간(events: 시작·끝) 그대로
- 다른 모델 신호: signals 를 주면 sj 판정 때마다(1초 3번) 그 자리의 신호 상태를 sj ExamBackend.signals() 로 보냄
  (sj 규칙: 신호를 받은 사람은 두리번=기울기, 휴대폰·쪽지=손목, 건네기=기울기 또는 손목 이 3초 안에 함께 있어야 확정).
  signals 가 없으면 sj 단독 판정 (신호를 받은 적 없는 사람은 sj 모델만으로 확정)
- 자리 번호: sj 사람 박스와 IoU 가 가장 큰 cj 학생 자리를 판정 때마다 투표해 가장 많이 나온 자리
- 캐시: 장면마다 sj 사람 검출 박스와 분류 확률을 main/cache/sj/<영상>_<모델>.pkl 에 저장. 다음 실행부터는 모델을 돌리지 않고
  저장한 값을 sj ExamBackend 에 그대로 넣으므로 결과가 같다 (영상·모델이 바뀌면 파일을 지우고 다시 만듦)
"""
import os
import pickle
import sys
from collections import Counter, defaultdict

import paths
from adapters.cj_adapter import seat_of_person_box

MODULE = "sj"
BEHAVIOR = {"note": "note", "passing": "passing", "looking_around": "looking_around", "phone_use": "phone_use"}
PHONE_MIN_SEC = 3.0   # 휴대폰은 이 시간 이상 이어진 것만 경고 (12/16 사용자 요청: 살짝 숙여도 휴대폰으로 뜨는 짧은 오탐).
                      # 값은 sj 자체 확정 시간(CONFIRM_S 3초)과 같게. 실시간 경고 시각도 시작 + 3초 이후


class _Cached:
    """sj 의 PersonDetector · Engine 자리에 끼워 넣는 캐시. 없는 장면만 진짜 모델을 (처음 필요할 때) 불러 계산"""

    def __init__(self, spec, store):
        self.spec, self.store, self.t = spec, store, None
        self.det = self.eng = None
        self.miss = 0

    def boxes(self, im):
        if self.t in self.store:
            return [tuple(b) for b in self.store[self.t][0]]
        from adapters.frame_cache import FrameCache, CacheMiss
        if FrameCache.STRICT:
            raise CacheMiss(f"[sj] 캐시에 없는 장면 {self.t}초")
        if self.det is None:
            from common_v3 import PersonDetector
            self.det = PersonDetector()
        b = self.det.boxes(im)
        self.store[self.t] = [b, None]
        return b

    def probs_batch(self, items):
        rec = self.store[self.t]
        if rec[1] is not None and len(rec[1]) == len(items):
            return rec[1]
        from adapters.frame_cache import FrameCache, CacheMiss
        if FrameCache.STRICT:
            raise CacheMiss(f"[sj] 캐시에 없는 분류 {self.t}초")
        if self.eng is None:
            from common_v3 import Engine
            self.eng = Engine(self.spec)
        self.miss += 1
        rec[1] = [list(map(float, q)) for q in self.eng.probs_batch(items)]
        return rec[1]


class SjAdapter:
    def __init__(self, fps, fps_out=3.0, model="final_v4", cache_name=None, signals=None):
        cwd = os.getcwd()
        if str(paths.SJ_SRC) not in sys.path:
            sys.path.insert(0, str(paths.SJ_SRC))
        self.cache_file = (paths.MAIN / "cache" / "sj" / f"{cache_name}_{model}.pkl") if cache_name else None
        store = {}
        if self.cache_file and self.cache_file.exists():
            store = pickle.load(open(self.cache_file, "rb"))
            print(f"[sj] 캐시 {len(store)}장 사용: {self.cache_file.name}")
        try:
            import project_paths  # noqa: F401  (src/ 아래 모듈 경로 추가)
            import json
            from exam_api import HERE, ExamBackend
            spec = {x["key"]: x for x in json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8"))}[model]
            self.cache = _Cached(spec, store)
            self.be = ExamBackend(model, engine=self.cache, detector=self.cache)
        finally:
            os.chdir(cwd)
        self._saved = len(store)
        self.signals = signals                            # 자리 → [(sj 신호 이름, 시작, 끝)]
        self.sent = 0
        # sj 는 모델이 경고한 구간(tracker.events)과 확정 횟수(Person.counts)를 따로 셈.
        # 확정 횟수가 늘면 그 행동의 가장 최근 경고 구간이 확정된 것 → 확정된 구간만 내보냄
        self.counts_seen = {}                             # 사람 번호 → 지난번 counts
        self.confirmed = defaultdict(set)                 # 사람 번호 → 확정된 events 순번
        self.alert = {}                                   # (사람 번호, events 순번) → 확정된 시각 (실시간 알림 시각)
        self.now = 0.0
        self.model = model
        self.fps, self.step = fps, fps / fps_out
        self.nxt, self.last_t, self.first_t, self.n = 0.0, None, None, 0
        self.votes = defaultdict(Counter)                 # sj 사람 번호 → cj 자리 투표

    def wants(self, t):
        # prepare_t1.frames 와 같은 규칙: 프레임 번호 i >= round(nxt) 이면 쓰고 nxt += step
        i = round(t * self.fps)
        if i >= round(self.nxt):
            while round(self.nxt) <= i:
                self.nxt += self.step
            return True
        return False

    def _send_signals(self, t):
        for p in self.be.people:
            v = self.votes.get(p.id)
            if not v:
                continue
            sid = v.most_common(1)[0][0]
            ivs = self.signals.get(sid, [])
            d = {k: int(any(name == k and s0 <= t <= s1 for name, s0, s1 in ivs)) for k in ("wrist_off_desk", "body_tilt", "absent")}
            self.be.signals(p.id, d, t)
            self.sent += 1
        self._mark_confirmed()

    def _mark_confirmed(self):
        """sj 확정(counts 증가) → 그 경고 구간을 확정으로 표시하고, 확정된 순간을 알림 시각으로 남김"""
        for p in self.be.people:
            old = self.counts_seen.get(p.id, {c: 0 for c in p.counts})
            for c, n in p.counts.items():
                for _ in range(n - old.get(c, 0)):
                    idx = [i for i, e in enumerate(p.tracker.events) if e["label"] == c and i not in self.confirmed[p.id]]
                    if idx:
                        self.confirmed[p.id].add(idx[-1])
                        self.alert[(p.id, idx[-1])] = self.now
            self.counts_seen[p.id] = dict(p.counts)

    def update(self, t, frame, cj_rows):
        self.now = t
        if self.signals is not None and self.be.people:
            self._send_signals(t)                         # 이번 장면 판정 전에, 지금 시각의 다른 모델 상태를 알림
        self.cache.t = round(t, 3)
        self.be.process(frame, t)
        self._mark_confirmed()
        if self.cache_file and len(self.cache.store) - self._saved >= 60:   # 중간에 끊겨도 계산한 만큼은 남김
            self._save()
        self.last_t, self.n = t, self.n + 1
        self.first_t = t if self.first_t is None else self.first_t
        for p in self.be.people:
            if p.visible:
                sid = seat_of_person_box(p.box[:4], cj_rows)
                if sid is not None:
                    self.votes[p.id][sid] += 1

    def _save(self):
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_file.with_suffix(".tmp")
        pickle.dump(self.cache.store, open(tmp, "wb"))
        os.replace(tmp, self.cache_file)
        self._saved = len(self.cache.store)

    def close(self):
        if self.cache_file and len(self.cache.store) != self._saved:
            self._save()
        if self.n:
            print(f"[sj] 판정 {self.n}장 ({self.first_t:.2f}~{self.last_t:.2f}초), 새로 계산 {self.cache.miss}장")
        out, self.unconfirmed, self.short_phone = [], 0, 0
        for p in self.be.people:
            if p.seen < 2:                                # sj 출력 규칙: 한 번만 잡힌 박스는 내보내지 않음
                continue
            v = self.votes.get(p.id)
            sid = v.most_common(1)[0][0] if v else None
            share = v.most_common(1)[0][1] / sum(v.values()) if v else 0.0   # 자리 투표에서 1등 비율 (겹침 정리 때 씀)
            for i, ev in enumerate(p.tracker.close()):      # sj 마감 규칙: 열린 구간의 끝 = 마지막으로 보인 시각
                if i not in self.confirmed[p.id]:
                    self.unconfirmed += 1
                    continue                              # 다른 모델 신호가 없어 확정 안 된 경고
                end = ev["end"] if ev["end"] is not None else ev["start"]
                alert = self.alert.get((p.id, i), end)
                if BEHAVIOR[ev["label"]] == "phone_use":
                    if end - ev["start"] < PHONE_MIN_SEC:
                        self.short_phone += 1
                        continue
                    alert = max(alert, ev["start"] + PHONE_MIN_SEC)
                out.append(dict(seat_id=sid, behavior=BEHAVIOR[ev["label"]], start_sec=ev["start"], end_sec=end,
                                module=MODULE, detail=f"sj #{p.id} {self.model}",
                                alert_sec=alert, _share=share))
        out = self._merge_overlaps(out)
        if self.signals is not None:
            print(f"[sj] 신호로 확정 안 된 경고 {self.unconfirmed}건은 뺌")
        print(f"[sj] {PHONE_MIN_SEC:.0f}초 안 된 휴대폰 경고 {self.short_phone}건은 뺌")
        print(f"[sj] 겹친 사람에게 같은 시각으로 뜬 경고 {self.merged}건은 하나로 합침")
        return out

    def _merge_overlaps(self, out):
        """같은 행동이 시작·끝까지 똑같이(0.1초 단위) 여러 자리에 뜨면 하나만 (12/17 사용자 요청).
        앞뒤로 겹쳐 앉은 두 사람의 박스가 겹쳐 sj 가 같은 장면을 두 사람 판정에 다 쓴 경우 (test3 D03·D05 휴대폰).
        남길 자리 = sj 사람 번호가 그 자리로 가장 꾸준히 맞춰진 쪽 (자리 투표 1등 비율)"""
        groups = defaultdict(list)
        for e in out:
            groups[(e["behavior"], round(e["start_sec"], 1), round(e["end_sec"], 1))].append(e)
        keep, self.merged = [], 0
        for g in groups.values():
            if len({e["seat_id"] for e in g}) > 1:
                best = max(g, key=lambda e: e["_share"])
                self.merged += len(g) - 1
                others = ", ".join(sorted(str(e["seat_id"]) for e in g if e is not best))
                g = [dict(best, detail=best["detail"] + f" / 같은 시각 {others} 와 합침")]
            keep += g
        for e in keep:
            e.pop("_share", None)
        return keep

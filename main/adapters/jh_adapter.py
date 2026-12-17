"""jh: 자리비움 + 손목 책상 밑. jh 판정 코드(jh_exam_monitor.py · jh_rules/)는 고치지 않고 그대로 부른다.

- 포즈: jh 설정 그대로 yolo11s-pose, imgsz 1280, 멀리 있는 사람 확대(zoom_refine), 2프레임마다
  (모델 파일은 cj-ear/cj-model/models/yolo11s-pose.pt 를 같이 씀 — 같은 공식 가중치)
- 자리: jh 의 scan_seats(팀 공통 seats.py + 책상 윗면·평소 팔 자세 학습)를 별도 스레드에서 처음 scan_sec 초 동안 돌림.
  jh 단독 실행은 훑은 뒤 영상을 처음으로 되감아 판정하지만, 통합은 영상을 한 번만 읽으므로 훑는 동안(처음 5초)은 판정 안 함
- 자리 번호: jh 자리 위치에서 가장 가까운 cj 자리로 바꿈 (같은 자리 규칙이라 대부분 번호도 같음)
"""
import os
import pickle
import queue
import sys
import threading
from argparse import Namespace
from collections import defaultdict

import numpy as np

import paths

MODULE = "jh"
BEHAVIOR = {"absent": "absent", "wrist": "wrist_under_desk"}


class JhAdapter:
    def __init__(self, fps, scan_sec=5.0, model_path=None, every_sec=None, judge_imgsz=1280, judge_zoom=True, cache_name=None):
        if str(paths.JH_MODEL) not in sys.path:
            sys.path.insert(0, str(paths.JH_MODEL))
        import jh_exam_monitor as M
        from jh_rules import jh_common, jh_wrist_off
        from adapters.frame_cache import FrameCache
        self.M, self.C, self.W = M, jh_common, jh_wrist_off
        self.strict = FrameCache.STRICT                   # --cache-only: 모델 없이 캐시만 (자리 훑기 결과도 캐시)
        self.scan_file = paths.MAIN / "cache" / "jh" / f"{cache_name}_scan.pkl" if cache_name else None
        if self.strict:
            self.model = None
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(model_path or paths.CJ / "cj-ear" / "cj-model" / "models" / "yolo11s-pose.pt"))
        self.fps = fps
        self.args = Namespace(scan_sec=scan_sec, imgsz=1280, no_zoom=False, no_show=True)
        self.items = M.ITEMS                              # 옷 만지기는 jh 가 12/15 에 뺌 (USE_TOUCH=False)
        # 판정 간격: 기본은 jh 원래(PREDICT_EVERY 프레임). every_sec 를 주면 그 초마다 (자리 훑기는 항상 원래대로 촘촘히)
        self.every = M.PREDICT_EVERY if not every_sec else max(1, round(every_sec * fps))
        # 판정 단계 속도 옵션 (jh 단독 실행의 --imgsz / --no-zoom 과 같음). 자리 훑기는 항상 1280 + 확대
        self.judge_imgsz, self.judge_zoom = judge_imgsz, judge_zoom
        # 캐시: 판정 장면의 포즈 결과(사람 목록·확대 후 관절)만 저장. 자리 훑기(처음 5초)는 캐시 없이 매번 계산
        from adapters.frame_cache import FrameCache
        self.cache = FrameCache("jh", cache_name, f"{self.every}f_{judge_imgsz}_{'zoom' if judge_zoom else 'nozoom'}")
        self.seats = self.seatmap = None
        self.eps = {}
        self.records = []                                 # (jh 자리, 종류 키, 시작, 끝)
        self.idx = -1
        # 자리 훑기: jh scan_seats 는 read() 로 프레임을 직접 당겨 가므로 스레드 + 큐로 연결
        self._q, self._done = queue.Queue(maxsize=1), threading.Event()
        self._scan_out = None
        if self.strict:
            from adapters.frame_cache import CacheMiss
            if not (self.scan_file and self.scan_file.exists()):
                raise CacheMiss(f"[jh] 자리 훑기 캐시 없음 ({self.scan_file.name if self.scan_file else '-'})")
            self._scan_idx, self._scan_saved = pickle.load(open(self.scan_file, "rb"))
            self._done.set()
            print(f"[jh] 자리 훑기 캐시 사용: {self.scan_file.name}")
            return
        self._t = threading.Thread(target=self._scan, daemon=True)
        self._t.start()

    # ---------------------------------------------------------------- 자리 훑기
    def _scan(self):
        cwd = os.getcwd()
        out = paths.OUTPUTS / "jh"                        # SeatMap 이 results/ 에 자리 사진을 저장 → outputs/jh/results/
        out.mkdir(parents=True, exist_ok=True)

        def read():
            return self._q.get()                          # None = 영상 끝

        try:
            os.chdir(out)
            self._scan_out = self.M.scan_seats(read, self.model, self.args, self.fps, False, "seating.csv")
        finally:
            os.chdir(cwd)
            self._done.set()

    def wants(self, t):
        return True                                       # 프레임 번호를 직접 세야 해서 매 프레임 받음

    def update(self, t, frame, cj_rows):
        self.idx += 1
        if self.strict and self.seats is None:            # 캐시: 자리 훑기가 끝났던 프레임에서 그 결과로 시작
            if self.idx == self._scan_idx:
                self._scan_out = pickle.loads(self._scan_saved)
                self._start(t)
            return
        if not self._done.is_set():
            self._q.put(frame)
            # scan_seats 가 다음 프레임을 달라고 하거나 끝날 때까지 기다림 (한 번에 한 프레임씩)
            while not self._done.is_set() and not self._q.empty():
                self._done.wait(0.001)
            if self._done.is_set() and self.seats is None:
                if self.scan_file:                        # 자리 훑기 결과 저장 (--cache-only 용)
                    self.scan_file.parent.mkdir(parents=True, exist_ok=True)
                    pickle.dump((self.idx, pickle.dumps(self._scan_out)), open(self.scan_file, "wb"))
                self._start(t)
            return
        if self.seats is None:
            return
        if self.idx % self.every == 0:
            self._judge(t, frame)

    def _start(self, t):
        seats, sm = self._scan_out or (None, None)
        if not seats:
            print("[jh] 자리를 찾지 못해 jh 판정을 하지 않습니다")
            self.seats = []
            return
        self.seats, self.seatmap = seats, sm
        rec = self.records

        class Ep(self.C.Episode):                        # 판정은 jh Episode 그대로, 끝날 때 시각을 실수로도 남김
            def update(self, cond, tt):
                was = self.active
                super().update(cond, tt)
                if self.active and not was:
                    self.alert = tt                       # 알림 시각 = jh 가 '시작'을 알리는 순간 (min_sec 이어진 뒤)

            def close(self, tt):
                if self.active:
                    rec.append((self.seat["id"], self.key, self.since, tt, getattr(self, "alert", tt)))
                super().close(tt)

        log = []
        self.eps = {}
        for s in seats:
            self.eps[s["id"]] = {}
            for key, mod, sec, _, _ in self.items:
                e = Ep(s, mod.NAME, sec, log)
                e.key = key
                self.eps[s["id"]][key] = e
        print(f"[jh] 자리 {len(seats)}개, {t:.1f}초부터 판정: " + ", ".join(s["id"] for s in seats))

    def _judge(self, t, frame):
        """jh_exam_monitor.main() 의 판정 부분과 같음 (화면·녹화·옷 만지기 제외)"""
        C, W = self.C, self.W
        def pose():
            r = self.model(frame, imgsz=self.judge_imgsz, verbose=False)[0]
            pp, low = C.person_list(r), C.person_list(r, C.ABSENT_CONF)
            if self.judge_zoom:
                pp = C.zoom_refine(self.model, frame, pp)
            return pp, low
        people, low_people = self.cache.get(t, pose)
        sids = self.seatmap.update(frame, t, [(j, p["box"], p["kxy"], p["kc"]) for j, p in enumerate(people)]) or {}
        assigned = {sid: people[j] for j, sid in sids.items() if sid}
        assigned = C.seated_fix(assigned, people, self.seatmap.seats)
        W.PEOPLE, W.NOW = people, t
        for s in self.seats:
            p = assigned.get(s["id"])
            hidden = p is not None and C.occluded(p, people) > C.OCC_MAX
            for key, mod, _, _, _ in self.items:
                e = self.eps[s["id"]][key]
                if hidden and key == "wrist":
                    e.update(W.judge_hidden(p, s), t)
                    continue
                if (key == "absent" and p is None and s["id"] in self.seatmap.seats
                        and C.someone_at_seat(low_people, self.seatmap.seats[s["id"]])):
                    e.update(False, t)
                    continue
                e.update(mod.judge(p, s), t)
        self.last_t = t

    # ---------------------------------------------------------------- 마감
    def close(self, cj_seat_points=None):
        self.cache.save()
        if not self._done.is_set():
            self._q.put(None)
            self._done.wait(5)
        t = getattr(self, "last_t", 0.0)
        for per in self.eps.values():
            for e in per.values():
                e.close(t)
        mapping = self._map_seats(cj_seat_points or {})
        out = []
        for sid, key, s0, s1, al in sorted(self.records, key=lambda r: r[2]):
            out.append(dict(seat_id=mapping.get(sid), behavior=BEHAVIOR[key], start_sec=s0, end_sec=s1,
                            module=MODULE, detail=f"jh {sid} {s1 - s0:.1f}초", alert_sec=al))
        return out

    def _map_seats(self, cj_pts):
        """jh 자리 → 위치가 가장 가까운 cj 자리 (자리 크기의 0.6배 이내)"""
        if self.seatmap is None:
            return {}
        m = {}
        for sid, (x, y, size) in self.seatmap.seats.items():
            best, bd = None, 0.6 * size
            for cid, (cx, cy) in cj_pts.items():
                d = float(np.hypot(cx - x, cy - y))
                if d < bd:
                    best, bd = cid, d
            m[sid] = best
        diff = {k: v for k, v in m.items() if k != v}
        if diff:
            print("[jh] 자리 번호 맞춤 (jh → cj): " + ", ".join(f"{k}→{v}" for k, v in diff.items()))
        return m


def cj_seat_points(cj_frames):
    """cj 포즈 기록 → 자리별 어깨 가운데 위치 중앙값 (jh 자리와 맞추는 데 씀)"""
    from seats import seat_point
    pts = defaultdict(list)
    for t, rows in cj_frames.values():
        for sid, pid, box, kp, cf in rows:
            if sid is None:
                continue
            p = seat_point(box, kp, cf)
            if p is not None:
                pts[sid].append(p[:2])
    return {sid: tuple(np.median(np.array(v), axis=0)) for sid, v in pts.items()}

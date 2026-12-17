#!/usr/bin/env python3
"""시험 감독 백엔드 (시험 중): 교실 화면의 여러 사람을 자리별로 판정해 프론트 규격으로 내보낸다. webcam/webcam_test.py 와 별개.

    .venv/bin/python sj-model/src/inference/exam_api.py                              # HTTP 서버, 기본 모델 final_v4
    .venv/bin/python sj-model/src/inference/exam_api.py --model final_v3
    .venv/bin/python sj-model/src/inference/exam_api.py --video 영상.mp4 --seconds 20   # 서버 없이 영상으로 점검

HTTP (기본 127.0.0.1:8770)
    POST /frame?t=초     본문 = JPEG/PNG 한 장(원본 해상도 권장) → 판정 후 상태 JSON. t 를 빼면 현재 시각
    GET  /state          마지막 상태 JSON
    POST /signals        {"person": 1, "t": 초(선택), "signals": {"wrist_off_desk": 1, "body_tilt": 0, "absent": 0}}  다른 모델의 신호
    POST /reset          새 시험 시작 (자리 · 횟수 초기화)

사람별 값
    post_exam_writing 0/1 · note 0/1 · passing 0/1 · phone_use 0/1 : 시험 중 한 번이라도 확정되면 1 (reset 전까지 유지)
    looking_around : 확정된 횟수
    warnings : 화면에 띄울 경고문구. check : 우리 모델만 경고해 확인이 필요한 행동

주의
    - post_exam_writing 은 이 모델에 없는 행동이다. 외부에서 signals 로 1 을 보내지 않는 한 늘 0 이고 unsupported 에 표시된다.
    - 다른 모델의 신호를 한 번이라도 받은 사람은 NEED 의 신호가 CONFIRM_S 초 안에 함께 있어야 확정된다. 받은 적이 없으면 우리 모델만으로 확정한다.
    - 출력은 부정행위 확정이 아니다. 독립평가셋 3 · 4라운드에서 final_v4 는 부정행동의 21% 에만, 정상 이미지의 8% 에도 경고했다 (sj-model/experiments/notes.md 12.8).
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CWD = os.getcwd()   # sj-model 을 불러오면 작업 폴더가 바뀌므로 먼저 저장
sys.path.insert(0, os.path.dirname(HERE))
import project_paths  # noqa: E402,F401  (src/ 아래 모듈을 불러올 수 있게 한다)
from common_v3 import WARN, Engine, PersonDetector  # noqa: E402
from temporal_v3 import BehaviorTracker  # noqa: E402

TEXT = dict(post_exam_writing="종료 후 작성이 의심됩니다.", note="쪽지 사용이 의심됩니다.", passing="물건을 건네는 행동이 의심됩니다.",
            phone_use="휴대폰 사용이 의심됩니다.", looking_around="두리번거리는 행동이 {n}회 감지되었습니다.")
NEED = dict(note=("wrist_off_desk",), phone_use=("wrist_off_desk",), passing=("body_tilt", "wrist_off_desk"), looking_around=("body_tilt",))
SIGNALS = ("wrist_off_desk", "body_tilt", "absent", "post_exam_writing")
CONFIRM_S = 3.0


def dedupe(boxes, thr=0.7):
    """한 사람에게 겹쳐 나온 박스 제거: 작은 박스의 70% 이상이 먼저 나온(점수 높은) 박스와 겹치면 버린다."""
    keep = []
    for b in boxes:
        area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
        inter = lambda q: max(0, min(b[2], q[2]) - max(b[0], q[0])) * max(0, min(b[3], q[3]) - max(b[1], q[1]))
        if all(inter(q) < thr * max(1, min(area(b), area(q))) for q in keep):
            keep.append(b)
    return keep


class Person:
    def __init__(self, pid, box, tracker):
        self.id, self.box, self.tracker = pid, box, tracker
        self.seen, self.visible = 1, True
        self.counts = {c: 0 for c in WARN}   # 확정 횟수
        self.pending = {}                    # 행동 → 우리 모델이 마지막으로 경고한 시각 (아직 미확정)
        self.sig_t, self.sig_now, self.linked = {}, {}, False
        self.writing = 0

    def signal(self, t, d):
        for k, v in d.items():
            self.sig_now[k] = bool(v)
            if v:
                self.sig_t[k] = t
        self.linked = self.linked or any(k in d for k in ("wrist_off_desk", "body_tilt"))
        self.writing = int(self.writing or bool(d.get("post_exam_writing")))
        self.confirm(t)

    def update(self, t, prob):
        for c in self.tracker.update(t, prob)["started"]:
            self.pending[c] = t
        for c in self.pending:
            if self.tracker.active[c]:
                self.pending[c] = t
        self.confirm(t)

    def confirm(self, t):
        for c, tc in list(self.pending.items()):
            if not self.linked or any(self.sig_now.get(s) or abs(tc - self.sig_t.get(s, -1e9)) <= CONFIRM_S for s in NEED[c]):
                self.counts[c] += 1
                del self.pending[c]
            elif t - tc > CONFIRM_S:
                del self.pending[c]

    def out(self):
        n = self.counts
        v = dict(post_exam_writing=self.writing, note=int(n["note"] > 0), passing=int(n["passing"] > 0), phone_use=int(n["phone_use"] > 0),
                 looking_around=n["looking_around"])
        return dict(person=self.id, box=[int(x) for x in self.box[:4]], visible=self.visible, absent=bool(self.sig_now.get("absent")), **v,
                    warnings=[TEXT[k].format(n=x) for k, x in v.items() if x], check=sorted(self.pending))


class ExamBackend:
    def __init__(self, model="final_v4", engine=None, detector=None):
        with open(os.path.join(HERE, "models.json"), encoding="utf-8") as fp:
            self.spec = {s["key"]: s for s in json.load(fp)}[model]
        self.engine = engine or Engine(self.spec)
        self.detector = detector or PersonDetector()
        self.lock = threading.RLock()
        self.reset()

    def reset(self):
        with self.lock:
            self.people, self.next_id, self.t = [], 1, None
            return self.state()

    def _tracker(self):
        s = self.spec
        return BehaviorTracker(s.get("mode", "argmax"), float(s.get("normal_bias", 0)), s.get("thresholds"),
                               *(float(s.get(k, 1.0)) for k in ("smooth_s", "min_on_s", "min_off_s")))

    def _assign(self, boxes):
        """고정 카메라 · 앉은 사람: 박스를 가장 가까운 자리에 1:1 로 배정하고, 남은 박스는 새 자리로 둔다."""
        mid = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        pairs = sorted((float(np.linalg.norm(mid(b) - mid(p.box)) / max(1, p.box[3] - p.box[1])), i, j)
                       for i, b in enumerate(boxes) for j, p in enumerate(self.people))
        hit, used = {}, set()
        for d, i, j in pairs:
            if d < 0.6 and i not in hit and j not in used:
                hit[i] = self.people[j]
                used.add(j)
        for j, p in enumerate(self.people):
            p.visible = j in used
        for i, b in enumerate(boxes):
            if i in hit:
                hit[i].box, hit[i].seen = b, hit[i].seen + 1
            else:
                hit[i] = Person(self.next_id, b, self._tracker())
                self.next_id += 1
                self.people.append(hit[i])
        return [hit[i] for i in range(len(boxes))]

    def process(self, frame_bgr, t=None):
        with self.lock:
            t = time.time() if t is None else float(t)
            if self.t is not None and t <= self.t:
                raise ValueError("t 는 이전 프레임보다 커야 합니다 (새 시험이면 /reset)")
            im = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            boxes = dedupe(self.detector.boxes(im))
            self.t = t
            who = [p for p in self._assign(boxes) if not p.sig_now.get("absent")]
            if who:
                for p, q in zip(who, self.engine.probs_batch([(im, p.box) for p in who])):
                    p.update(t, q)
            return self.state()

    def signals(self, person, d, t=None):
        bad = set(d) - set(SIGNALS)
        if bad:
            raise ValueError(f"모르는 신호: {sorted(bad)}")
        with self.lock:
            p = next((p for p in self.people if p.id == int(person)), None)
            if p is None:
                raise ValueError(f"없는 사람 번호: {person}")
            p.signal(float(t) if t is not None else (self.t if self.t is not None else time.time()), d)
            return self.state()

    def state(self):
        with self.lock:
            return dict(status="시험 중", model=self.spec["key"], t=self.t, unsupported=["post_exam_writing"],
                        people=[p.out() for p in self.people if p.seen >= 2])   # 한 번만 잡힌 박스는 내보내지 않음


def make_handler(be):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, d, code=200):
            b = json.dumps(d, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._json(be.state()) if urlparse(self.path).path == "/state" else self._json(dict(error="not found"), 404)

        def do_POST(self):
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 20_000_000:
                    raise ValueError("본문이 너무 큽니다")
                body = self.rfile.read(n)
                if u.path == "/frame":
                    im = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
                    if im is None:
                        raise ValueError("이미지를 읽을 수 없습니다")
                    self._json(be.process(im, parse_qs(u.query).get("t", [None])[0]))
                elif u.path == "/signals":
                    d = json.loads(body)
                    self._json(be.signals(d["person"], d["signals"], d.get("t")))
                elif u.path == "/reset":
                    self._json(be.reset())
                else:
                    self._json(dict(error="not found"), 404)
            except (ValueError, KeyError, TypeError) as e:
                self._json(dict(error=str(e)), 400)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="final_v4")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--video")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--fps", type=float, default=3)
    a = ap.parse_args()
    be = ExamBackend(a.model)
    if a.video:
        from prepare_t1 import frames
        video = os.path.join(CWD, a.video)
        if not os.path.isfile(video):
            sys.exit(f"영상이 없습니다: {video}")
        t0, n = time.time(), 0
        for _, t, im in frames(video, a.fps):
            if t > a.seconds:
                break
            be.process(im, t)
            n += 1
        print(json.dumps(be.state(), ensure_ascii=False, indent=1))
        print(f"{n}장, 장당 {(time.time() - t0) / max(n, 1):.2f}초")
        return
    print(f"백엔드(시험 중): http://{a.host}:{a.port}/state  모델 {a.model}  (종료: Ctrl+C)", flush=True)
    try:
        ThreadingHTTPServer((a.host, a.port), make_handler(be)).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

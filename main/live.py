"""웹캠 실시간 엔진 — 녹화 영상 대신 카메라 프레임을 받아 그 자리에서 판정한다 (12/17).

- 프레임 입력: 브라우저가 웹캠 화면을 JPEG 로 server.py(/api/live/frame)에 계속 보냄 → push()
- 책상(자리) 찾기: 영상 방식은 사람이 그린 좌석 영역(seat-map.json)을 썼지만, 여기서는 카메라가 직접 찾음
    1) 시작 후 scan_sec 초 동안 같은 곳에 반복해 보이는 사람 위치를 자리로 확정 (cj-seat/seats.py SeatMap, 영상 방식과 같은 규칙)
    2) 찾은 자리들의 배치(줄·열)로 프론트 좌석(A1…) 영역을 스스로 계산 → auto_map()
- 판정: cj(귀 만지기·몸 기울기) 를 영상 방식과 같은 코드(adapters/cj_adapter.py)로 돌림. 경고는 확정되는 순간 바로 events 에 쌓임
- 아직 실시간이 아닌 것: jh(자리비움·손목), sy(안경·종료 후 필기), sj(쪽지·휴대폰 …) — 모델이 느리거나 영상 되감기가 필요해서
"""
import threading
import time

import cv2
import numpy as np

import paths

paths.add_paths()
import run_eval as R  # noqa: E402
from seats import SeatMap  # noqa: E402
from adapters.cj_adapter import CjAdapter  # noqa: E402

MODULE = "cj"
BODY_Y = 0.3          # front_seats.BODY_Y 와 같음 (사람 박스 위에서 30% = 상반신)


def _row_clusters(pts, tol):
    """[(x, y)] → 줄(위→아래)별 점 목록. y 가 tol 이내면 같은 줄"""
    rows = []
    for p in sorted(pts, key=lambda p: p[1]):
        if rows and abs(p[1] - np.mean([q[1] for q in rows[-1]])) <= tol:
            rows[-1].append(p)
        else:
            rows.append([p])
    return rows


def fit_area(points, n_cols, n_rows):
    """찾은 자리 점들(영상 대비 0~1) → 좌석 영역 네 꼭짓점 (프론트 seat-map 의 area 와 같은 형식).
    맨 윗줄·맨 아랫줄의 왼쪽 끝·오른쪽 끝 자리를 모서리 칸 중심으로 보고, 칸 반 개만큼 바깥으로 넓힘.
    줄이 1개거나 열이 1개라 모양을 못 정하면 None (호출한 쪽이 기본 영역을 씀)"""
    if len(points) < 2 or n_cols < 1 or n_rows < 1:
        return None
    ys = [p[1] for p in points]
    rows = _row_clusters(points, tol=max(0.04, (max(ys) - min(ys)) / (2 * max(n_rows, 2))))
    top, bot = rows[0], rows[-1]
    tl, tr = min(top), max(top)
    bl, br = min(bot), max(bot)
    if len(rows) == 1:                                   # 한 줄만 보임: 세로는 가로 칸 크기만큼
        h = max((tr[0] - tl[0]) / max(len(top) - 1, 1), 0.08)
        tl, tr = (tl[0], tl[1] - h), (tr[0], tr[1] - h)
        n_rows_used = 2
    else:
        n_rows_used = max(n_rows, len(rows))
    cols_top = max(len(top), 2)
    cols_bot = max(len(bot), 2)
    # 가로 한 칸 / 세로 한 칸 (맨 윗줄·아랫줄 각각)
    ct = np.subtract(tr, tl) / (cols_top - 1) if tr != tl else np.array([0.1, 0.0])
    cb = np.subtract(br, bl) / (cols_bot - 1) if br != bl else np.array([0.1, 0.0])
    rl = np.subtract(bl, tl) / max(len(rows) - 1, 1)
    rr = np.subtract(br, tr) / max(len(rows) - 1, 1)
    c = lambda a: [float(np.clip(a[0], -0.2, 1.2)), float(np.clip(a[1], -0.2, 1.2))]
    if abs(tr[0] - tl[0]) < 0.1 or abs(br[0] - bl[0]) < 0.1 or abs(bl[1] - tl[1]) < 0.08:
        return None                                      # 윗줄·아랫줄이 한두 명뿐이라 모양을 못 정함
    return dict(topLeft=c(np.array(tl) - ct / 2 - rl / 2), topRight=c(np.array(tr) + ct / 2 - rr / 2),
                bottomRight=c(np.array(br) + cb / 2 + rr / 2), bottomLeft=c(np.array(bl) - cb / 2 + rl / 2))


class LiveEngine:
    def __init__(self, scan_sec=5.0, imgsz=None, max_fps=8.0, load_pose=True, fingers=True):
        self.pose = None
        if load_pose:                                       # False = 모델 없이 ingest() 만 (캐시된 자세로 점검할 때)
            from ultralytics import YOLO
            pose = R.POSE
            pose.parent.mkdir(parents=True, exist_ok=True)  # 가중치가 없으면 ultralytics 가 이 위치로 내려받음
            print(f"[실시간] 자세 모델 불러오는 중: {pose.name}")
            self.pose = YOLO(str(pose))
        self.imgsz = imgsz or R.IMGSZ
        self.scan_sec, self.min_gap = scan_sec, 1.0 / max_fps
        self.lock = threading.Lock()
        self.cv = threading.Condition()
        self.latest = None
        self.t0 = time.time()
        self.off = 0.0
        self.W = self.H = 0
        self.fingers = fingers                              # False = 손가락 모델(MediaPipe) 없이 (귀 판정이 팔 방향 추정으로만)
        self.frame = None                                   # 마지막 처리 프레임 (점검 사진용)
        self.reset()
        self.stats = dict(frames=0, dropped=0, ms=0.0)
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------ 상태
    def _clock(self):
        return time.time() - self.t0

    def now(self):
        """경고·기록에 쓰는 시각 = 녹화를 시작한 뒤 흐른 시간 (녹화 영상의 시각과 같음. 녹화 전에는 서버 시작부터)"""
        return self._clock() - self.off

    def mark_recording(self):
        """지금을 영상 시각 0 으로 (감독관 화면이 녹화를 시작할 때). 탐지기 내부 시계는 그대로 둠"""
        self.off = self._clock()

    def reset(self):
        """자리 찾기부터 다시 (카메라를 옮겼거나 새 시험). 기존 경고·자리·추적을 모두 비움"""
        with self.lock:
            self.seatmap = SeatMap(scan_sec=self.scan_sec, match=1.0)
            self.cj = CjAdapter("live", None, 1, None, live=True, fingers=self.fingers)
            if self.pose is not None:
                self.pose.predictor = None                  # 추적(ByteTrack) 번호 초기화
            self.scanning, self.people_seen, self.i = True, 0, -1
            self.boxes, self.rows = {}, []
            self.events, self.cancelled = [], []
            self._n_cancelled = 0
            self.scan_started = self._clock()

    def status(self):
        with self.lock:
            return dict(live=True, ready=not self.scanning, scanning=self.scanning, people=self.people_seen,
                        seats=sorted(self.seatmap.seats), W=self.W, H=self.H, fps=round(self.fps(), 1),
                        frames=self.stats["frames"], ms=round(self.stats["ms"]))

    def fps(self):
        return 1000.0 / self.stats["ms"] if self.stats["ms"] else 0.0

    # ------------------------------------------------------------ 프레임 입력
    def push(self, frame):
        """최신 프레임 하나만 보관 (처리가 늦으면 중간 프레임은 버림 → 지연이 쌓이지 않음)"""
        with self.cv:
            if self.latest is not None:
                self.stats["dropped"] += 1
            self.latest = frame
            self.cv.notify()

    def _loop(self):
        last = 0.0
        while True:
            with self.cv:
                while self.latest is None:
                    self.cv.wait()
                frame, self.latest = self.latest, None
            if time.time() - last < self.min_gap:
                continue
            last = time.time()
            t0 = time.time()
            try:
                self._process(frame)
            except Exception as e:                          # 한 프레임 오류로 전체가 멈추지 않게
                print(f"[실시간] 프레임 처리 오류: {type(e).__name__}: {e}", flush=True)
            ms = (time.time() - t0) * 1000
            self.stats["ms"] = ms if not self.stats["ms"] else 0.8 * self.stats["ms"] + 0.2 * ms
            self.stats["frames"] += 1

    # ------------------------------------------------------------ 한 프레임
    def _process(self, frame):
        t = self._clock()
        res = self.pose.track(frame, imgsz=self.imgsz, persist=True, verbose=False, tracker=str(R.TRACKER))[0]
        people = []
        if res.boxes is not None and res.keypoints is not None and res.boxes.id is not None:
            people = list(zip(res.boxes.id.int().cpu().tolist(), res.boxes.xyxy.cpu().numpy(),
                              res.keypoints.xy.cpu().numpy(), res.keypoints.conf.cpu().numpy()))
        self.ingest(frame, t, people)

    def ingest(self, frame, t, people):
        """자세 인식 결과 한 프레임 → 책상 찾기·판정. people = [(추적번호, 박스, 키포인트, 신뢰도)]"""
        H, W = frame.shape[:2]
        with self.lock:
            self.W, self.H, self.frame = W, H, frame
            self.people_seen = len(people)
            m = self.seatmap.update(frame, t, people)       # 훑는 동안 None → 자리 확정되면 {추적번호: D01…}
            if m is None:
                self.scanning = True
                return
            if self.scanning:
                print(f"[실시간] 책상 {len(self.seatmap.seats)}개 인식: {', '.join(sorted(self.seatmap.seats))}", flush=True)
            self.scanning = False
            rows = [(m.get(pid), pid, box, kp, cf) for pid, box, kp, cf in people]
            self.rows = rows
            for sid, pid, box, kp, cf in rows:
                if sid:                                     # 자리별 최근 사람 박스 (부드럽게)
                    b = np.asarray(box[:4], float)
                    old = self.boxes.get(sid)
                    self.boxes[sid] = b if old is None else 0.7 * np.asarray(old) + 0.3 * b
            self.i += 1
            self.cj.frames = {self.i: (t, rows)}            # 한 프레임만 들고 있음 (영상 방식처럼 전부 쌓지 않음)
            self.cj.update(self.i, frame)
            self._collect(t)

    def _collect(self, t):
        """cj 가 방금 확정한 경고 → events (영상 방식 csv 와 같은 열). 이미 알린 것은 다시 안 냄"""
        for (sid, key), lst in self.cj.pending.items():
            for p in lst:
                if p["alert"] is None or p.get("sent"):
                    continue
                p["sent"] = True
                beh = "tilt" if key == "tilt" else "ear_touch"
                o = self.off                                # 내부 시계 → 영상 시각
                self.events.append(dict(video="live", seat_id=sid, behavior=beh, module=MODULE,
                                        start_sec=f"{p['start'] - o:.1f}", end_sec=f"{t - o:.1f}", alert_sec=f"{p['alert'] - o:.1f}",
                                        detail=key if key != "tilt" else "기울기"))
        for c in self.cj.cancelled[self._n_cancelled:]:     # 경고했다가 검증에서 탈락 → 취소
            self.cancelled.append(dict(video="live", seat_id=c["seat_id"], behavior=c["behavior"], module=MODULE,
                                       start_sec=f"{c['start_sec'] - self.off:.1f}", end_sec=f"{c['end_sec'] - self.off:.1f}",
                                       alert_sec=f"{c['alert_sec'] - self.off:.1f}", detail=c["detail"]))
        self._n_cancelled = len(self.cj.cancelled)

    # ------------------------------------------------------------ 책상 → 프론트 좌석
    def points(self):
        with self.lock:
            return self._points()

    def _points(self):
        """찾은 자리마다 영상 대비 0~1 좌표 (사람 박스가 있으면 front_seats 와 같은 기준점, 없으면 자리 점)"""
        pts = {}
        for sid, (sx, sy, ss) in self.seatmap.seats.items():
            b = self.boxes.get(sid)
            if b is not None and self.W:
                pts[sid] = ((b[0] + b[2]) / 2 / self.W, (b[1] + BODY_Y * (b[3] - b[1])) / self.H)
            elif self.W:
                pts[sid] = (sx / self.W, sy / self.H)
        return pts

    def auto_map(self, seat_map):
        """프론트 좌석 배치(columns·rows)는 그대로, area 만 카메라가 찾은 책상으로 다시 계산한 seat_map.
        못 계산하면 (책상 2개 미만 등) 원래 area 를 그대로 씀"""
        with self.lock:
            pts = list(self._points().values())
        area = fit_area(pts, len(seat_map["columns"]), len(seat_map["rows"]))
        return dict(seat_map, area=area) if area else dict(seat_map)

    def snapshot(self):
        """찾은 책상 번호·사람 박스를 그린 마지막 프레임 (JPEG 바이트). 카메라 점검·눈으로 확인용"""
        with self.lock:
            if self.frame is None:
                return None
            img = self.frame.copy()
            for sid, (sx, sy, ss) in self.seatmap.seats.items():
                cv2.circle(img, (int(sx), int(sy)), int(ss / 2), (0, 255, 255), 2)
                cv2.putText(img, sid, (int(sx - ss / 2), int(sy - ss / 2) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 255), 2, cv2.LINE_AA)
            for sid, pid, box, kp, cf in self.rows:
                x1, y1, x2, y2 = map(int, box[:4])
                cv2.rectangle(img, (x1, y1), (x2, y2), (80, 200, 80) if sid else (150, 150, 150), 1)
            if self.scanning:
                cv2.putText(img, f"scanning desks... people {self.people_seen}", (16, 34), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 255), 2, cv2.LINE_AA)
            return cv2.imencode(".jpg", img)[1].tobytes()

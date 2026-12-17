"""프론트(yh-front) 연결 서버 — (가) 녹화 영상 재생 방식.

    cd main
    ..\\.venv313\\Scripts\\python server.py --replay T1_test4        → http://127.0.0.1:8780/

- 프론트 파일(yh-front/)을 그대로 내보내고, /api/* 로 감지 결과를 줌 (프론트와 같은 주소라 CORS 문제 없음)
- 감독 화면은 웹캠 대신 녹화 영상(/api/video)을 재생. 감지는 미리 계산한 통합 결과를 영상 시각에 맞춰 내보냄
  · 내보내는 시각 = alert_sec (실시간이라면 경고가 뜨는 순간 = 판정이 확정된 시각). 미래 정보는 안 씀
  · 우선 outputs/<영상>_combined_alert.csv (모든 모듈 + 알림 시각, 안경은 모든 자리를 '안경 씀'으로 계산) 를 씀
  · cj 귀·기울기, jh 손목·자리비움, sj(신호 연결 판): outputs/<영상>_combined_sjlinked.csv (없으면 _combined.csv)
  · sy 안경: outputs/<영상>_combined_glassesall.csv (모든 자리를 '안경 씀'으로 계산) 중 프론트에서 안경 착용으로 고른 좌석만
    (안경 판정은 자리마다 따로 돌아가서, 한 자리 결과는 다른 자리 설정과 무관 — test4 D05 로 확인)
  · sy 종료 후 작성: 프론트 '시험 종료' 시각을 받아 그때 계산 (종료 2초 전 ~ 5초 뒤)
- 좌석: 프론트 좌석 배치(seat-map)로 cj 자리(D01…)의 사람 박스 → 프론트 좌석(A1…) (front_seats.py = 프론트와 같은 계산)
- 판별 대상: 시험 시작 때 프론트가 보낸 '입실' 학생의 좌석만
- 기록: 시험 시작마다 main/logs/<날짜_시각>_<시험>.csv 를 만들고, 감지가 나올 때마다 바로 한 줄씩 추가
  (학생 정보 + 행동 정보, 엑셀에서 바로 열림. 실명이 들어가므로 외부에 올리지 말 것)

API
    GET  /api/status                        준비 상태, 영상 이름·길이
    GET  /api/video                         재생할 녹화 영상 (Range 지원)
    GET  /api/videos/{영상 이름}             관리자 영상 검토용 녹화 영상 (기록의 '시험 시작' 상세에 적힌 영상)
    POST /api/exam/start {t, students, seatMap, examId, room}   시험 시작 (t = 영상 시각)
    POST /api/exam/end   {t}                시험 종료 → 종료 후 작성 계산 시작
    GET  /api/exams/events                  관리자 '전체 기록' 용 시험별 기록 [{examId, startedAt, endedAt, events:[{time, behavior, seat, name, examNo, room}]}]
    GET  /api/exams/{examId}/events(.csv)   그 시험 하나 (.csv = 원본 기록 파일)   ※ main/logs → admin_log.py
    GET  /api/events?until=초&now=초        until 까지 나온 감지 [{id, seat, action, behavior, t, end, module, box}]
                                            (프론트는 몇 초 앞까지 미리 받아 영상 시각에 맞춰 표시, 기록 파일은 now 까지만)
"""
import adapters.threads  # noqa: F401  (ultralytics 가 CPU 를 코어 1개로 묶기 전에 먼저)
import argparse
import bisect
import csv
import datetime
import re
import json
import mimetypes
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

paths.add_paths()
from front_seats import SeatLayout  # noqa: E402
from admin_log import admin_events  # noqa: E402  (관리자 '전체 기록' 형식으로 바꾸기)

FRONT = paths.PROJECT / "yh-front"
LOGS = Path(__file__).resolve().parent / "logs"
LOG_COLS = ["기록시각", "구분", "시험", "좌석", "수험번호", "이름", "안경", "행동", "영상시각(초)", "행동 시작(초)", "행동 끝(초)", "모듈", "상세", "고사실", "행동코드"]
# 행동 이름은 프론트(yh-front script.js WARNING_ACTIONS) 와 같게 — 같아야 경고 카드가 뜸 (12/17)
ACTION = {"ear_touch": "귀 만지기", "tilt": "몸 기울기", "glasses_on": "안경 착용", "glasses_off": "안경 벗음",
          "absent": "자리 비움", "wrist_under_desk": "손 책상 아래", "note": "쪽지 사용 의심", "passing": "물건 건네기",
          "looking_around": "두리번거리기", "phone_use": "휴대폰 사용", "writing_after_end": "종료 후 작성",
          "posture_suspect": "손 내리고 숙임 (휴대폰 등 의심)", "passing_suspect": "물건 건네기 의심"}


def video_of(name):
    """영상 이름(T1_test3 등) → 녹화 영상 파일 (run_video 와 같은 규칙). 없으면 None"""
    import run_video as RV

    class A:
        pass
    A.name, A.video, A.stride = name, "", 3
    try:
        v = RV.find_video(A)[1]
    except SystemExit:
        return None
    return v if v and v.exists() else None


def alert_of(r):
    """경고가 뜨는 영상 시각: alert_sec (판정 확정 순간). 없으면 행동 시작 시각"""
    return float(r.get("alert_sec") or r["start_sec"])


def read_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig"))) if p.exists() else []


class Replay:
    def __init__(self, name):
        import cv2
        import run_video as RV
        from adapters.cj_adapter import CjAdapter

        class A:
            pass
        A.name, A.video, A.stride = name, "", 3
        self.name, self.video, stride, ans = RV.find_video(A)
        if not self.video.exists():                         # 다른 PC: 영상은 저장소에 없으므로 따로 받아 이 위치에 둬야 함
            sys.exit(f"[재생] 영상이 없습니다: {self.video}\n"
                     f"       이 위치에 '{self.video.name}' 을 두고 다시 실행하세요 (영상 없이 결과만 보려면 run_video.py --cache-only)")
        c = cv2.VideoCapture(str(self.video))
        self.W, self.H, self.fps = c.get(cv2.CAP_PROP_FRAME_WIDTH), c.get(cv2.CAP_PROP_FRAME_HEIGHT), c.get(cv2.CAP_PROP_FPS)
        self.duration = c.get(cv2.CAP_PROP_FRAME_COUNT) / self.fps
        c.release()
        print(f"[재생] {name}: {self.video.name} ({self.W:.0f}x{self.H:.0f}, {self.duration:.0f}초) — cj 자리 불러오는 중")
        self.cj = CjAdapter(name, self.video, stride, ans)
        self.cj_idx = sorted(self.cj.frames)
        boxes = {}
        for t, rows in self.cj.frames.values():
            for sid, pid, b, kp, cf in rows:
                if sid:
                    boxes.setdefault(sid, []).append(b[:4])
        self.boxes = {s: np.median(np.array(v), axis=0).tolist() for s, v in boxes.items()}   # cj 자리 → 대표 사람 박스

        out = paths.OUTPUTS
        alert = out / f"{name}_combined_alert.csv"
        if alert.exists():                                  # 모든 모듈 + 알림 시각 (12/16)
            rows = read_csv(alert)
            self.events = [r for r in rows if r["module"] != "sy"]
            self.glasses = [r for r in rows if r["module"] == "sy"]
            base = alert
            # 실시간 경고 중 나중에 취소된 것 (cj 귀: 검증 탈락) → 경고 시각에 보냈다가 취소 시각(end_sec)에 취소 알림
            self.cancelled = read_csv(out / f"{name}_combined_alert_cancelled.csv")
        else:
            base = out / f"{name}_combined_sjlinked.csv"
            base = base if base.exists() else out / f"{name}_combined.csv"
            self.events = [r for r in read_csv(base) if r["module"] != "sy"]
            self.glasses = [r for r in read_csv(out / f"{name}_combined_glassesall.csv") if r["module"] == "sy"]
        print(f"[재생] 감지 {len(self.events)}건 ({base.name}), 안경 후보 {len(self.glasses)}건, "
              f"{'알림 시각 기준' if 'alert_sec' in (self.events or [{}])[0] else '행동 시작 시각 기준 (알림 시각 없음)'}")
        self.cancelled = getattr(self, "cancelled", [])
        print(f"[재생] 나중에 취소되는 경고 {len(self.cancelled)}건")
        self.lock = threading.Lock()
        self.session = None
        self.writing_pred = None
        self.wlock = threading.Lock()

    def cj_rows(self, i):
        k = bisect.bisect_right(self.cj_idx, i) - 1
        return self.cj.frames[self.cj_idx[k]][1] if k >= 0 else []

    # ------------------------------------------------------------ 시험
    def _log(self, kind, seat="", action="", t="", end="", module="", detail="", start="", code=""):
        s = self.session
        st = s["students"].get(seat, {})
        row = [datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), kind, s["exam"], seat, st.get("examNo", ""),
               st.get("name", ""), ("O" if st.get("glasses") else "") if st else "", action,
               f"{t:.1f}" if t != "" else "", f"{start:.1f}" if start != "" else "",
               f"{end:.1f}" if end != "" else "", module, detail, s.get("room", ""), code]
        with open(s["log"], "a", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(row)                     # 줄마다 바로 저장 → 시험 중에도 열어볼 수 있음

    def start(self, t, students, seat_map, exam="", room=""):
        lay = SeatLayout(seat_map)
        present_seats = {s["seat"] for s in students if s.get("present")}
        to_front = lay.assign_present(self.boxes, self.W, self.H, present_seats)   # 입실 체크한 좌석에 1:1 (12/17)
        present = {s["seat"] for s in students if s.get("present")}
        glasses = {s["seat"] for s in students if s.get("present") and s.get("glasses")}
        LOGS.mkdir(exist_ok=True)
        now = datetime.datetime.now()
        exam = str(exam or "시험")
        log = LOGS / f"{now:%Y-%m-%d_%H%M%S}_{re.sub(r'[^0-9A-Za-z가-힣_-]+', '_', exam)}.csv"
        with open(log, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(LOG_COLS)
        with self.lock:
            self.session = dict(start=float(t), end=None, to_front=to_front, present=present, glasses=glasses,
                                writing=[], writing_status="대기", exam=exam, room=str(room or ""), log=log, logged=set(),
                                students={s["seat"]: s for s in students if s.get("present")})
            for seat in sorted(present):
                self._log("입실", seat, t=float(t))
            self._log("시험 시작", t=float(t), detail=f"영상 {self.name}")
        threading.Thread(target=self._writing_model, daemon=True).start()   # 종료 후 작성 모델을 미리 불러 둠
        judged = {k: v for k, v in to_front.items() if v in present}
        print(f"[시험 시작] 영상 {t:.1f}초, 자리 → 좌석 {to_front}, 판별 {sorted(judged.values())}, 안경 {sorted(glasses)}")
        return dict(ok=True, seats=to_front, judged=sorted(judged.values()), glasses=sorted(glasses))

    def end(self, t):
        with self.lock:
            if not self.session:
                raise ValueError("시험 시작 전입니다")
            self.session["end"] = float(t)
            self.session["writing_status"] = "계산 중"
            self._log("시험 종료", t=float(t))
        threading.Thread(target=self._writing, args=(float(t),), daemon=True).start()
        return dict(ok=True)

    def _writing_model(self):
        """sy 필기 모델은 한 번만 불러 씀. 시험 시작 때 미리 불러 두어 '시험 종료' 뒤 바로 판정 (12/17 요청)"""
        with self.wlock:
            if self.writing_pred is None:
                from adapters.sy_adapter import SyExamEndWriting
                self.writing_pred = SyExamEndWriting(0.0).pred
            return self.writing_pred

    def _push_writing(self, end, rows):
        """종료 후 작성 경고를 세션에 넣고 기록 파일에 바로 적음 (자리마다 1초 쌓이는 즉시 → 프론트가 다음 조회 때 경고)"""
        s = self.session
        if not s or s["end"] != end:
            return
        have = {r["seat_id"] for r in s["writing"]}
        for r in rows:
            if r["seat_id"] in have:
                continue
            r = dict(r, start_sec=f"{r['start_sec']:.1f}", end_sec=f"{r['end_sec']:.1f}", alert_sec=f"{r['alert_sec']:.1f}")
            s["writing"].append(r)
            seat = s["to_front"].get(r["seat_id"])
            if seat in s["present"]:
                e = self._event(r, seat)
                if e["id"] not in s["logged"]:
                    s["logged"].add(e["id"])
                    self._log("감지", e["seat"], e["action"], e["t"], e["end"], e["module"], e["detail"], e["start"], e["behavior"])

    def _writing(self, end):
        import cv2
        from adapters.sy_adapter import MODULE as SY, SyExamEndWriting
        t0 = time.time()
        try:
            # warmup 0: 종료 전 2초 미리 보기를 빼도 판정이 같음 (5인 영상 178.5초·74.8초 종료로 확인) → 첫 경고가 약 9초 빨라짐
            w = SyExamEndWriting(end, warmup=0.0, pred=self._writing_model())
            c = cv2.VideoCapture(str(self.video))
            i = max(0, int((end - w.warmup) * self.fps) - 1)
            c.set(cv2.CAP_PROP_POS_FRAMES, i)
            while True:
                ok, frame = c.read()
                if not ok:
                    break
                tt = i / self.fps
                if tt > end + w.window:
                    break
                if w.wants(tt):
                    w.update(tt, frame, self.cj_rows(i))
                    now = [dict(seat_id=sid, behavior="writing_after_end", start_sec=w.first[sid], end_sec=tt, alert_sec=tt,
                                module=SY, detail=f"종료 후 필기 {w.hits[sid]}/{w.seen[sid]}회 (1초 쌓여 바로 경고)")
                           for sid in w.ready()]
                    if now:
                        with self.lock:
                            self._push_writing(end, now)
                i += 1
            c.release()
            res = w.close()
            status = f"완료 ({time.time() - t0:.0f}초)"
        except Exception as e:                              # 필기 모델이 없어도 다른 감지는 계속
            res, status = [], f"실패: {e}"
        with self.lock:
            if self.session and self.session["end"] == end:
                self._push_writing(end, [dict(r, alert_sec=r["end_sec"]) for r in res])   # 끝까지 본 뒤 기준에 든 나머지 자리
                self.session["writing_status"] = status
                self._log("종료 후 판정", detail=f"{status}, 종료 후 작성 {len(self.session['writing'])}건")
        print(f"[종료 후 작성] {status}: {[(r['seat_id'], r['start_sec']) for r in res]}")

    def events_until(self, until, now=None):
        """until 까지의 감지를 돌려줌 (프론트가 몇 초 앞을 미리 받아 영상 시각에 맞춰 표시). 기록 파일에는 now(현재 영상 시각)까지만 적음"""
        now = until if now is None else now
        with self.lock:
            s = self.session
            if not s:
                return dict(events=[], writing="대기")
            out = []
            during = [(r, False) for r in self.events + self.cancelled] + [(r, True) for r in self.glasses]
            for r, is_glasses in during:
                seat = s["to_front"].get(r["seat_id"])
                t = alert_of(r)                             # 실시간이라면 경고가 뜨는 순간
                if seat not in s["present"] or t < s["start"] or t > until:
                    continue
                if s["end"] is not None and t >= s["end"]:
                    continue
                if is_glasses and seat not in s["glasses"]:
                    continue                                # 안경 안 쓴 학생은 안경 판정 안 함
                out.append(self._event(r, seat))
                if r in self.cancelled and float(r["end_sec"]) <= until:
                    ev = out[-1]
                    out.append(dict(ev, id=ev["id"] + "|취소", cancel=ev["id"], action=ev["action"] + " 취소",
                                    t=float(r["end_sec"]), detail=r.get("detail", "")))
            for r in s["writing"]:                          # 판정이 끝나면 바로 (영상이 멈춰 있어도)
                seat = s["to_front"].get(r["seat_id"])
                if seat in s["present"]:
                    out.append(self._event(r, seat))
            out.sort(key=lambda e: e["t"])
            for e in out:
                if e["t"] <= now and e["id"] not in s["logged"]:
                    s["logged"].add(e["id"])
                    self._log("감지", e["seat"], e["action"], e["t"], e["end"], e["module"], e["detail"], e["start"], e["behavior"])
            return dict(events=out, writing=s["writing_status"], log=s["log"].name)

    def _event(self, r, seat):
        b = self.boxes.get(r["seat_id"])
        return dict(id=f"{r['module']}|{r['seat_id']}|{r['behavior']}|{r['start_sec']}", seat=seat,
                    action=ACTION.get(r["behavior"], r["behavior"]), behavior=r["behavior"], module=r["module"],
                    t=alert_of(r), start=float(r["start_sec"]), end=float(r["end_sec"]), detail=r.get("detail", ""),
                    box=None if b is None else [b[0] / self.W, b[1] / self.H, b[2] / self.W, b[3] / self.H])


def make_handler(rp):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, d, code=200):
            body = json.dumps(d, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, p, ctype=None):
            size = p.stat().st_size
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                start = int(a) if a else max(0, size - int(b))
                end = int(b) if a and b else size - 1
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", ctype or mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with open(p, "rb") as f:
                f.seek(start)
                left = end - start + 1
                try:
                    while left > 0:
                        chunk = f.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                    pass                                    # 브라우저가 영상 탐색 중 연결을 끊는 것은 정상

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path == "/api/status":
                    return self._json(dict(replay=rp.name, duration=rp.duration, video="/api/video",
                                           seats=sorted(rp.boxes)))
                if u.path == "/api/video":
                    return self._file(rp.video, "video/mp4")
                m = re.fullmatch(r"/api/videos/([^/]+)", unquote(u.path))
                if m:                                       # 관리자 영상 검토: 그 기록을 만든 녹화 영상 (영상 이름 → 파일)
                    v = video_of(m.group(1))
                    if v is None:
                        return self._json(dict(error="영상이 없습니다"), 404)
                    return self._file(v, "video/mp4")
                if u.path == "/api/exams/events":           # 관리자 '전체 기록': 시험별 실제 감지 기록
                    return self._json(admin_events(LOGS))
                m = re.fullmatch(r"/api/exams/([^/]+)/events(\.csv)?", unquote(u.path))
                if m:
                    ex = next((o for o in admin_events(LOGS) if o["examId"] == m.group(1)), None)
                    if ex is None:
                        return self._json(dict(error="이 시험의 기록이 없습니다"), 404)
                    if m.group(2):                          # 원본 기록 파일 (가장 최근 것)
                        return self._file(LOGS / ex["files"][-1], "text/csv; charset=utf-8")
                    return self._json(ex)
                if u.path == "/api/events":
                    q = parse_qs(u.query)
                    until = float(q.get("until", ["1e9"])[0])
                    now = float(q["now"][0]) if "now" in q else None
                    return self._json(rp.events_until(until, now))
                p = (FRONT / unquote(u.path).lstrip("/")).resolve()
                if p.is_dir():
                    p = p / "index.html"
                if FRONT.resolve() not in p.parents and p != FRONT.resolve() or not p.is_file():
                    return self._json(dict(error="없는 파일"), 404)
                return self._file(p)
            except Exception as e:
                return self._json(dict(error=str(e)), 500)

        def do_POST(self):
            u = urlparse(self.path)
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if u.path == "/api/exam/start":
                    return self._json(rp.start(d.get("t", 0), d.get("students", []), d["seatMap"], d.get("examId", ""), d.get("room", "")))
                if u.path == "/api/exam/end":
                    return self._json(rp.end(d.get("t", 0)))
                return self._json(dict(error="없는 주소"), 404)
            except Exception as e:
                return self._json(dict(error=str(e)), 400)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", default="T1_test4", help="재생할 영상 (cj-eval/answers 이름)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    a = ap.parse_args()
    rp = Replay(a.replay)
    print(f"[서버] http://{a.host}:{a.port}/  (종료: Ctrl+C)", flush=True)
    try:
        ThreadingHTTPServer((a.host, a.port), make_handler(rp)).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

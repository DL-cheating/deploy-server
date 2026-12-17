"""
몸 기울기 변화 실시간 감지 실행 스크립트 (교실 시계 위치 카메라, 여러 학생 동시 감시)

사용 예)
  python predict.py --source tcp://10.239.48.62:8888        # 라즈베리파이 (rpicam-vid --listen)
  python predict.py --source tcp://10.239.48.62:8888 --model models/yolo11s-pose.pt  # 먼 학생까지 정확도↑
  python predict.py --source test.mp4     # 녹화 영상
  python predict.py --source 0            # USB 웹캠
  python predict.py --list-cams           # 카메라 번호 확인
  python predict.py ... --no-save         # 스냅샷·이벤트 기록 끄기 (기본은 저장)

저장: outputs/inclination_YYYYMMDD.csv (같은 날은 이어서 기록, 날짜 바뀌면 새 파일)
      + outputs/snapshots/YYYYMMDD/ (행동 시작·확정·종료 시각, 지속 시간)

키: q 종료 / c 전체 기준 자세 재보정 / s 현재 프레임 저장 / r 자리 다시 훑기(새로 온 학생 추가, 기존 번호 유지)
시작하면 --scan 초 동안 교실을 훑어 책상 번호(D01..)를 매김 → 기준 자세·횟수·기록 모두 책상 번호별
  (추적 ID가 바뀌어도 같은 책상이면 기준 자세를 다시 잡지 않고 이어감)
원인 분석·임계값 튜닝: --record (입력 영상 녹화) --diag (프레임·책상별 기울기 값 CSV)
"""
import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")           # 카메라 탐색 시 WARN 로그 숨김
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_OBSENSOR", "0")  # 깊이카메라(Orbbec) 백엔드 끄기
# 네트워크 스트림 버퍼링 최소화 (라즈베리파이 tcp 지연 감소)
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")

import argparse
import csv
import shutil
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# 자리(책상 번호) 인식은 공통 모듈 <프로젝트 폴더>/cj-seat/seats.py 를 불러 씀 (모든 기능이 같은 번호)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cj-seat"))
from seats import SeatMap  # noqa: E402
from tilt import TiltConfig, TiltDetector, HEAD_KPS, LSH, RSH

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
OUT_DIR = BASE / "outputs"

STATUS_COLOR = {"alert": (0, 0, 255), "normal": (0, 200, 0),
                "calibrating": (0, 200, 255), "no_person": (128, 128, 128)}
SHORT = {"bow": "bow", "shoulder_roll": "lean", "lateral": "shift"}


def load_pose_model(path: Path):
    """models/ 에 가중치가 없으면 공식 가중치를 받아서 models/ 로 옮김"""
    if not path.exists():
        MODEL_DIR.mkdir(exist_ok=True)
        YOLO(path.name)                       # 현재 작업 폴더로 자동 다운로드
        shutil.move(path.name, path)
    return YOLO(str(path))


def open_camera(index: int, width=1920, height=1080, wait=6.0):
    """
    윈도우 카메라 열기 (노트북 웹캠, 갤럭시탭 '연결된 카메라' = Windows Virtual Camera Device 등)
      DirectShow → Media Foundation → 기본 순서로 시도하되, '열림'만 보지 않고 실제 화면(검지 않은 프레임)이
      나오는 방식을 고름 (가상 카메라는 MSMF로 열려도 프레임이 안 오거나, DSHOW에서 검은 화면만 오는 경우가 있음)
    """
    names = {cv2.CAP_MSMF: "MSMF", cv2.CAP_DSHOW: "DSHOW", cv2.CAP_ANY: "기본"}
    fallback = None
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):   # MSMF는 C920 등에서 여는 순간 멈출 수 있어 DSHOW 먼저
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)       # 지원 안 하면 카메라 기본 해상도로 유지됨
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        end, got = time.time() + wait, None
        while time.time() < end:
            ok, f = cap.read()
            if ok and f is not None:
                got = f
                if f.mean() > 3:                          # 검은 화면이 아니면 성공
                    print(f"카메라 {index}: {names[backend]} {f.shape[1]}x{f.shape[0]}")
                    if fallback is not None:
                        fallback.release()
                    return cap
        if got is not None and fallback is None:
            fallback = cap                                # 프레임은 오지만 검은 화면 → 다른 방식 실패 시 사용
            continue
        cap.release()
    if fallback is not None:
        print(f"[경고] 카메라 {index}: 화면이 검게만 나옵니다 (갤럭시탭 카메라가 켜져 있는지, 렌즈가 가려졌는지 확인)")
        return fallback
    raise SystemExit(f"카메라 {index}에서 화면을 받지 못했습니다.\n"
                     "  - 다른 프로그램이 카메라를 쓰고 있지 않은지 확인 (이미 실행 중인 predict.py, 카메라 앱, Teams 등)\n"
                     "  - 갤럭시탭: 윈도우 설정 > 블루투스 및 장치 > 모바일 장치 > 연결된 카메라 사용 켜기\n"
                     "  - 다른 번호 확인: --source 1, --source 2 ...")


class LatestFrameReader:
    """별도 스레드에서 계속 읽고 '가장 최신 프레임'만 보관
    → 추론이 카메라보다 느려도 프레임이 밀려 쌓이지 않음 (실시간 지연 방지)"""

    def __init__(self, cap):
        self.cap = cap
        self.frame, self.ok, self.seq = None, True, 0
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.ok:
            ok, frame = self.cap.read()
            with self.lock:
                self.ok = ok
                if ok:
                    self.frame, self.seq = frame, self.seq + 1

    def read(self, last_seq=-1, timeout=5.0):
        """새 프레임이 들어올 때까지 대기 후 (ok, frame, seq) 반환"""
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if not self.ok:
                    return False, None, last_seq
                if self.frame is not None and self.seq != last_seq:
                    return True, self.frame.copy(), self.seq
            time.sleep(0.002)
        return False, None, last_seq

    def release(self):
        self.ok = False
        self.thread.join(timeout=1)
        self.cap.release()


def list_cameras(max_index: int = 6):
    """연결된 카메라를 번호별로 미리보기"""
    tiles = []
    for i in range(max_index):
        try:
            cap = open_camera(i, wait=2.0)        # 없는 번호는 open_camera가 종료시키므로 건너뜀
        except SystemExit:
            continue
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if not ok or frame is None:
            continue
        tile = cv2.resize(frame, (480, 270))
        cv2.putText(tile, f"--source {i}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        tiles.append(tile)
        print(f"camera {i}: OK ({frame.shape[1]}x{frame.shape[0]})")
    if not tiles:
        print("열 수 있는 카메라가 없습니다.")
        return
    cv2.imshow("cameras (press any key to close)", np.hstack(tiles) if len(tiles) <= 3
               else np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6] + [np.zeros_like(tiles[0])] * (6 - len(tiles)))]))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def imwrite(path: Path, img) -> bool:
    """한글 경로에서도 저장되는 imwrite (cv2.imwrite는 Windows 한글 경로에서 조용히 실패함)"""
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))
    return ok


class DailyCsv:
    """
    날짜별 CSV: outputs/<prefix>_YYYYMMDD.csv
      - 같은 날 다시 실행하면 같은 파일에 이어서 씀, 날짜가 바뀌면 새 파일 (실행 중 자정을 넘겨도 적용)
      - 쓸 때마다 열고 닫음 → 엑셀로 열어 둔 상태에서 잠겨도 프로그램이 멈추지 않고,
        못 쓴 줄은 보관했다가 다음 기록 때(또는 종료 시) 다시 시도
    """

    def __init__(self, out_dir: Path, prefix: str, header):
        self.out_dir, self.prefix, self.header = Path(out_dir), prefix, header
        self.pending = []          # 파일이 잠겨 못 쓴 (날짜, 줄)
        self.warned = False

    def path(self, date=None):
        """같은 날 파일. 이전 버전(열 구성이 다른) 파일이 이미 있으면 섞이지 않게 _2, _3 ... 사용"""
        base = f"{self.prefix}_{date or time.strftime('%Y%m%d')}"
        p, k = self.out_dir / f"{base}.csv", 1
        while p.exists() and p.stat().st_size > 0 and not self._same_header(p):
            k += 1
            p = self.out_dir / f"{base}_{k}.csv"
        return p

    def _same_header(self, p):
        try:
            with open(p, newline="", encoding="utf-8-sig") as f:
                return next(csv.reader(f), None) == list(self.header)
        except PermissionError:
            return True

    def write(self, row):
        self.pending.append((time.strftime("%Y%m%d"), row))
        self.flush()

    def flush(self):
        """보관 중인 줄을 날짜별 파일에 기록. 반환: 다 썼으면 True"""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        while self.pending:
            date, row = self.pending[0]
            p = self.path(date)
            try:
                new = not p.exists() or p.stat().st_size == 0
                with open(p, "a", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(self.header)
                    w.writerow(row)
            except PermissionError:
                if not self.warned:
                    print(f"[경고] {p.name} 에 쓸 수 없음 (엑셀로 열려 있나요?) → 보관했다가 닫으면 이어서 기록")
                    self.warned = True
                return False
            self.pending.pop(0)
            self.warned = False
        return True


class EventRecorder:
    """
    행동 확정 순간 → 스냅샷(전체 화면 + 확대), 행동 종료 순간 → 날짜별 CSV에 한 줄
    저장:
      outputs/<prefix>_YYYYMMDD.csv            (같은 날은 이어서 기록)
      outputs/snapshots/YYYYMMDD/<세션>_<번호>_ID<n>_<행동>_<시각>.jpg (+ _crop.jpg)
    seat_id = 책상 번호(D01..), 같은 책상의 기록이 쌓임. 세션 = 실행 시각(HHMMSS)
    """
    HEADER = ["date", "session", "no", "seat_id", "behavior", "start_time", "detect_time", "end_time",
              "duration_sec", "peak_x_threshold", "snapshot"]

    def __init__(self, clock, prefix):
        self.clock, self.prefix = clock, prefix
        self.session = time.strftime("%H%M%S")
        self.csv = DailyCsv(OUT_DIR, prefix, self.HEADER)
        self.open, self.n = {}, 0
        print(f"이벤트 기록: {self.csv.path()}  (세션 {self.session})")

    def on_start(self, pid, ev, frame, box):
        self.n += 1
        start_s, det_s = self.clock(ev["start_t"]), self.clock(ev["t"])
        date = time.strftime("%Y%m%d")
        snap_dir = OUT_DIR / "snapshots" / date
        snap_dir.mkdir(parents=True, exist_ok=True)
        name = f"{self.session}_{self.n:03d}_{pid}_{ev['label']}_{start_s.replace(':', '').replace('.', '')}"
        img = frame.copy()
        h, w = img.shape[:2]
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 255), 3)
        text = (f"#{self.n} {pid} {ev['label']} | start {start_s} | "
                f"detected {det_s} (+{ev['t'] - ev['start_t']:.1f}s)")
        cv2.rectangle(img, (0, h - 34), (w, h), (0, 0, 0), -1)
        cv2.putText(img, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        imwrite(snap_dir / f"{name}.jpg", img)
        # 학생 확대 (박스 + 여백 30%)
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = max(0, int(x1 - bw * 0.3)), max(0, int(y1 - bh * 0.3))
        cx2, cy2 = min(w, int(x2 + bw * 0.3)), min(h, int(y2 + bh * 0.3))
        c = frame[cy1:cy2, cx1:cx2]
        if c.size:
            scale = max(1.0, 360 / c.shape[0])
            c = cv2.resize(c, None, fx=scale, fy=scale)
            cv2.putText(c, f"{pid} {ev['label']} {start_s}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2, cv2.LINE_AA)
            imwrite(snap_dir / f"{name}_crop.jpg", c)
        self.open[(pid, ev["feature"])] = {"no": self.n, "label": ev["label"], "start": start_s, "detect": det_s,
                                           "date": date, "snapshot": f"snapshots/{date}/{name}.jpg"}

    def on_end(self, pid, e):
        rec = self.open.pop((pid, e["feature"]), None)
        if rec is None:
            return
        end_s = self.clock(e["end_t"])
        label = e.get("label", rec["label"])     # 겹친 행동이면 '기울기+숙임'처럼 묶인 이름
        self.csv.write([rec["date"], self.session, rec["no"], pid, label, rec["start"], rec["detect"],
                        end_s, f"{e['duration']:.1f}", f"{e['peak']:.2f}", rec["snapshot"]])
        print(f"  └ #{rec['no']} {pid} {label} 종료  {rec['start']} ~ {end_s}  ({e['duration']:.1f}초)")

    def on_reject(self, pid, e):
        """2단계 검증(1D CNN)에서 탈락한 행동: CSV에 안 남기고 스냅샷은 snapshots/날짜/rejected/ 로 옮김"""
        rec = self.open.pop((pid, e["feature"]), None)
        if rec is None:
            return
        src = OUT_DIR / rec["snapshot"]
        dst = src.parent / "rejected"
        dst.mkdir(exist_ok=True)
        for f in (src, src.with_name(src.stem + "_crop.jpg")):
            if f.exists():
                f.replace(dst / f.name)
        print(f"  └ #{rec['no']} {pid} {e['label']} 검증 탈락 (확률 {e.get('verify', 0):.2f}) → 기록 안 함")

    def close(self):
        if not self.csv.flush():
            print(f"[경고] 파일이 잠겨 {len(self.csv.pending)}줄을 기록하지 못했습니다. 엑셀을 닫고 다시 실행하세요.")
            for _, row in self.csv.pending:
                print("   ", ",".join(map(str, row)))
        print(f"\n이벤트 기록: {self.csv.path()}  (이번 실행 {self.n}건, 세션 {self.session})")


def get_people(result):
    """추적 결과 → [(track_id, box, kp, conf)]. 추적 ID가 아직 없는 사람은 제외"""
    if result.boxes is None or result.keypoints is None or result.boxes.id is None:
        return []
    ids = result.boxes.id.int().cpu().tolist()
    boxes = result.boxes.xyxy.cpu().numpy()
    kps = result.keypoints.xy.cpu().numpy()
    confs = result.keypoints.conf
    confs = confs.cpu().numpy() if confs is not None else np.ones(kps.shape[:2])
    return list(zip(ids, boxes, kps, confs))


# ---------------------------------------------------------------- 그리기
def draw_person(frame, pid, box, kp, conf, out, det):
    color = STATUS_COLOR[out["status"]]
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if out["status"] == "alert" else 2)

    p = lambda i: tuple(int(v) for v in kp[i])
    if conf[LSH] > 0.5 and conf[RSH] > 0.5:
        cv2.line(frame, p(LSH), p(RSH), color, 2)
    for i in HEAD_KPS:
        if conf[i] > 0.5:
            cv2.circle(frame, p(i), 3, color, -1)

    # 라벨: ID, 상태, 횟수
    c = det.counts()
    if out["status"] == "calibrating":
        label = f"{pid} calib {out.get('calib_progress', 0) * 100:.0f}%"
    else:
        label = f"{pid} " + " ".join(f"{SHORT[k]}:{v}" for k, v in c.items())
    if out["active"]:
        label += "  !" + ",".join(out["active"])
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # 특징별 현재 변화량 / 임계값 (튜닝용) + 게이지 (박스 오른쪽, 빨간 선 = 임계값)
    unit = {"shoulder_roll": "deg", "bow": "", "lateral": ""}
    gx = x2 + 4
    for j, (k, dev) in enumerate(out["deviation"].items()):
        thr = out["threshold"][k]
        st = det.states[k]
        txt = f"{SHORT[k]} {dev:+.1f}{unit[k]} / {thr:.1f}" if k == "shoulder_roll" else f"{SHORT[k]} {dev:+.2f} / {thr:.2f}"
        cv2.putText(frame, txt, (x1 + 3, y2 + 16 + 16 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        ratio = float(np.clip(st.magnitude(dev) / (2 * thr), 0, 1))   # 2×임계값 = 꽉 찬 게이지
        gh = max(40, (y2 - y1) // 2)
        cv2.rectangle(frame, (gx, y1), (gx + 8, y1 + gh), (80, 80, 80), 1)
        cv2.rectangle(frame, (gx, y1 + gh - int(gh * ratio)), (gx + 8, y1 + gh), color, -1)
        cv2.line(frame, (gx - 2, y1 + gh // 2), (gx + 10, y1 + gh // 2), (0, 0, 255), 2)
        gx += 12
    if out["face_hidden"] and "bow" in det.states:
        cv2.putText(frame, "face hidden", (x1 + 3, y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_panel(frame, fps, n_people, dets, recent, now_s):
    lines = [f"{now_s}   FPS {fps:.1f}   people {n_people}   events {sum(d.total() for d in dets.values())}"]
    lines += [f"  {s}" for s in recent]
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (520, 16 + 22 * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, s in enumerate(lines):
        cv2.putText(frame, s, (16, 28 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255) if i == 0 else (120, 180, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="웹캠 번호 / 영상 경로 / tcp·http 스트림 주소")
    ap.add_argument("--cam-res", default="1920x1080",
                    help="웹캠 해상도 (예: 1280x720). 웹캠이 켜지자마자 USB에서 끊기면 낮춰 볼 것")
    ap.add_argument("--model", default=str(MODEL_DIR / "yolo11n-pose.pt"),
                    help="멀리 있는 학생이 잘 안 잡히면 models/yolo11s-pose.pt")
    ap.add_argument("--imgsz", type=int, default=960, help="포즈 입력 크기. 640은 뒷줄 학생을 놓침 (12/11 5인 영상에서 맨 뒤 1명 누락)")
    ap.add_argument("--calib", type=float, default=3.0, help="기준 자세(문제 푸는 자세) 보정 시간(초)")
    ap.add_argument("--features", default="shoulder_roll,bow,lateral",
                    help="감지 항목 (쉼표 구분): shoulder_roll(몸 기울기), bow(고개 떨굼·아래 훑기), lateral(머리 좌우 이동)")
    ap.add_argument("--lean-dev", type=float, default=8.0, help="몸 기울기: 기준보다 몇 도 이상 기울어야 하는지 (12/14 학습 영상: 6→8도·0.7→1.5초로 재현율 85→82%%, 1인당 분당 오탐 0.69→0.19)")
    ap.add_argument("--lean-dur", type=float, default=1.5, help="몸 기울기: 몇 초 이상 유지돼야 1회로 셀지")
    ap.add_argument("--bow-dev", type=float, default=0.2, help="깊은 숙임: 기준보다 얼마나 더 숙여야 하는지 (어깨너비 대비)")
    ap.add_argument("--bow-dur", type=float, default=0.4, help="깊은 숙임: 몇 초 이상 숙여야 1회로 셀지")
    ap.add_argument("--forget", type=float, default=10.0, help="이 시간(초) 이상 안 보인 학생은 화면에서 제외")
    ap.add_argument("--no-save", action="store_true", help="스냅샷·이벤트 기록 끄기")
    ap.add_argument("--list-cams", action="store_true", help="연결된 카메라 번호 미리보기")
    ap.add_argument("--scan", type=float, default=5.0, help="시작할 때 교실을 훑어 자리를 인식하는 시간(초)")
    ap.add_argument("--seat-match", type=float, default=1.0,
                    help="자리 크기(어깨너비×1.5)의 이 배수 안에 있는 사람을 그 책상 학생으로 봄")
    ap.add_argument("--record", action="store_true", help="입력 영상을 outputs/recordings/ 에 녹화 (나중에 --source로 재생)")
    ap.add_argument("--diag", action="store_true", help="프레임·책상별 기울기 값과 임계값을 outputs/diag/ CSV로 기록 (튜닝용)")
    ap.add_argument("--no-verify", action="store_true", help="2단계 1D CNN 검증 끄기 (models/tilt_verifier.pt 가 있을 때만 켜짐)")
    ap.add_argument("--verify-th", type=float, default=None, help="1D CNN 검증 기준 (기본: 모델에 저장된 값)")
    args = ap.parse_args()

    if args.list_cams:
        list_cameras()
        return

    model = load_pose_model(Path(args.model))

    features = tuple(f.strip() for f in args.features.split(",") if f.strip())
    bad = [f for f in features if f not in ("shoulder_roll", "bow", "lateral")]
    if bad:
        raise SystemExit(f"알 수 없는 --features 항목: {bad}")
    print("감지 항목:", ", ".join(features))

    verifier = None
    if not args.no_verify:
        from tilt_verifier import TiltVerifier
        verifier = TiltVerifier(threshold=args.verify_th)
        verifier = verifier if verifier.available else None

    def new_detector():
        cfg = TiltConfig(calib_sec=args.calib, enabled=features)
        cfg.min_dev["shoulder_roll"] = args.lean_dev
        cfg.min_dur["shoulder_roll"] = args.lean_dur
        cfg.min_dev["bow"] = args.bow_dev
        cfg.min_dur["bow"] = args.bow_dur
        return TiltDetector(cfg, verifier=verifier)

    is_cam = args.source.isdigit()
    is_live = is_cam or args.source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://", "tcp://", "udp://"))
    cam_w, cam_h = (int(v) for v in args.cam_res.lower().split("x"))
    cap = open_camera(int(args.source), cam_w, cam_h) if is_cam else cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"소스를 열 수 없습니다: {args.source}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    reader = LatestFrameReader(cap) if is_live else None   # 실시간 소스는 최신 프레임만 처리
    seq = -1

    OUT_DIR.mkdir(exist_ok=True)
    t0_wall = time.time()

    def clock(t):
        """실시간: 실제 시각(시:분:초.1), 영상 파일: 영상 내 시간(분:초.1)"""
        if is_live:
            return time.strftime("%H:%M:%S", time.localtime(t0_wall + t)) + f".{int((t0_wall + t) % 1 * 10)}"
        return f"{int(t // 60):02d}:{t % 60:04.1f}"

    rec = None if args.no_save else EventRecorder(clock, "inclination")

    def finish(pid, ended):
        for e in ended:
            if rec:
                rec.on_end(pid, e)
            else:
                print(f"  └ {pid} {e['label']} 종료 ({e['duration']:.1f}초)")

    dets, last_seen = {}, {}          # 책상 번호 → TiltDetector / 마지막으로 보인 시각
    seats = SeatMap(scan_sec=args.scan, match=args.seat_match, out_dir=OUT_DIR, prefix="inclination")
    print(f"[자리] 처음 {args.scan:.0f}초 동안 교실을 훑어 책상 번호를 매깁니다. 학생들은 자리에 앉아 있어 주세요")
    tracker_cfg = str(BASE / "tracker.yaml")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rec_tmp, rec_writer, rec_buf, rec_t0 = None, None, [], time.time()
    if args.record:   # 한글 경로에서 VideoWriter가 실패할 수 있어 임시 폴더에 쓰고 종료 시 이동
        rec_tmp = Path(tempfile.gettempdir()) / f"inclination_{stamp}.mp4"
    diag_f = diag_w = None
    if args.diag:
        (OUT_DIR / "diag").mkdir(parents=True, exist_ok=True)
        diag_f = open(OUT_DIR / "diag" / f"inclination_{stamp}.csv", "w", newline="", encoding="utf-8-sig")
        diag_w = csv.writer(diag_f)
        diag_w.writerow(["frame", "time", "seat_id", "track_id", "status", "active"]
                        + [f"{k}_{x}" for k in features for x in ("dev", "thr")]
                        + ["c_nose", "c_lsh", "c_rsh", "x1", "y1", "x2", "y2"])
    recent = deque(maxlen=6)          # 화면 표시용 최근 이벤트
    win = "tilt  (q: quit, c: recalibrate, s: save, r: rescan seats)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    frame_idx, prev, t0 = 0, time.time(), time.time()
    try:
        while True:
            if reader:
                ok, frame, seq = reader.read(seq)
            else:
                ok, frame = cap.read()
            if not ok:
                if is_live:
                    print("[카메라] 화면이 끊겼습니다 → 웹캠 USB 연결을 확인하세요 (장치 관리자에서 사라졌다면 다시 꽂기, 다른 포트·허브 없이 직접 연결)")
                break
            t = (time.time() - t0) if is_live else frame_idx / video_fps
            if args.record:   # 처음 15프레임으로 실제 처리 속도를 재서 그 FPS로 저장
                if rec_writer is None:
                    rec_buf.append(frame.copy())
                    if len(rec_buf) == 2:      # 첫 프레임은 모델 준비 시간이 섞여 있어 2번째부터 잼
                        rec_t0 = time.time()
                    if len(rec_buf) >= 15:
                        rec_fps = max(1.0, min(30.0, (len(rec_buf) - 2) / max(time.time() - rec_t0, 1e-3)))
                        rec_writer = cv2.VideoWriter(str(rec_tmp), cv2.VideoWriter_fourcc(*"mp4v"), rec_fps,
                                                     (frame.shape[1], frame.shape[0]))
                        for f in rec_buf:
                            rec_writer.write(f)
                        rec_buf = []
                        print(f"녹화 중 ({rec_fps:.1f} FPS)")
                else:
                    rec_writer.write(frame)

            result = model.track(frame, imgsz=args.imgsz, persist=True, verbose=False, tracker=tracker_cfg)[0]
            people = get_people(result)

            # 자리(책상 번호): 처음 --scan 초는 교실을 훑기만 하고 판정하지 않음 (cj-seat/seats.py)
            sids = seats.update(frame, t, people)
            if sids is None:
                show = frame.copy()
                seats.draw_scanning(show, t, people)
                cv2.imshow(win, show)
                frame_idx += 1
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                continue

            show = frame.copy()
            seen, started = set(), []
            seats.draw(show, occupied=set(v for v in sids.values() if v))
            for tid, box, kp, conf in people:
                pid = sids[tid]
                if pid is None:     # 어느 책상에도 안 맞는 사람(감독관 등) → 판정·기록 안 함
                    seats.draw_unseated(show, box)
                    continue
                seen.add(pid)
                last_seen[pid] = t
                det = dets.setdefault(pid, new_detector())
                out = det.update(kp, conf, t)
                if "calib_retry" in out:
                    n, bad = out["calib_retry"]
                    print(f"[보정] {pid} 움직임이 커서 기준 자세 다시 잡는 중 ({n}/{det.cfg.calib_retries}, {', '.join(bad)})")
                elif "calib_done" in out:
                    print(f"[보정] {pid} 기준 자세 완료" + (f" (흔들림 큼: {', '.join(out['calib_done'])})" if out["calib_done"] else ""))
                if diag_w:
                    diag_w.writerow([frame_idx, f"{t:.2f}", pid, tid, out["status"], "|".join(out["active"])]
                                    + sum(([f"{out['deviation'][k]:.3f}", f"{out['threshold'][k]:.3f}"]
                                           if k in out["deviation"] else ["", ""] for k in features), [])
                                    + [f"{conf[0]:.2f}", f"{conf[LSH]:.2f}", f"{conf[RSH]:.2f}"] + list(map(int, box)))
                for ev in out["events"]:
                    msg = f"{clock(ev['start_t'])} {pid} {ev['label']}"
                    print(f"[EVENT] {msg} 시작 (확정 {clock(ev['t'])}, {pid} 누적 {det.total()}회)")
                    recent.appendleft(msg)
                    started.append((pid, ev, box))
                finish(pid, out["ended"])
                for e in out.get("rejected", []):
                    if rec:
                        rec.on_reject(pid, e)
                    else:
                        print(f"  └ {pid} {e['label']} 검증 탈락 (확률 {e.get('verify', 0):.2f})")
                draw_person(show, pid, box, kp, conf, out, det)

            # 이번 프레임에 안 보인 학생: 진행 중 판정 초기화용으로 None 전달
            for pid, det in dets.items():
                if pid not in seen and pid in last_seen:
                    det.update(None, None, t)
            # 오래 안 보인 학생: 진행 중이던 행동은 마지막으로 보인 시각에 종료 처리
            for pid in [p for p, ts in last_seen.items() if t - ts > args.forget]:
                last_seen.pop(pid)
                finish(pid, dets[pid].close_open())

            now = time.time()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now
            draw_panel(show, fps, len(people), dets, recent, clock(t))
            if rec:   # 모든 학생을 그린 뒤 스냅샷 저장
                for pid, ev, box in started:
                    rec.on_start(pid, ev, show, box)
            cv2.imshow(win, show)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                for pid, d in dets.items():
                    finish(pid, d.close_open(t))   # 진행 중이던 행동은 지금 시각으로 종료 기록
                    d.reset()
                print("recalibrating all...")
            if key == ord("r"):
                seats.rescan()
            if key == ord("s"):
                name = OUT_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_frame.jpg"
                imwrite(name, show)
                print("saved", name)
            frame_idx += 1

    except KeyboardInterrupt:
        print("\n중단됨 (Ctrl+C)")
    finally:
        if reader:
            reader.release()
        else:
            cap.release()
        cv2.destroyAllWindows()
        if diag_f:
            diag_f.close()
            print(f"진단 기록: {OUT_DIR / 'diag' / f'inclination_{stamp}.csv'}")
        if args.record:
            if rec_writer is None and rec_buf:
                rec_writer = cv2.VideoWriter(str(rec_tmp), cv2.VideoWriter_fourcc(*"mp4v"), 8.0,
                                             (rec_buf[0].shape[1], rec_buf[0].shape[0]))
                for f in rec_buf:
                    rec_writer.write(f)
            if rec_writer is not None:
                rec_writer.release()
                dst = OUT_DIR / "recordings" / rec_tmp.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(rec_tmp), str(dst))
                print(f"녹화 파일: {dst}")

        # 종료 시점에 진행 중이던 행동도 기록
        for pid, d in dets.items():
            finish(pid, d.close_open())
        if rec:
            rec.close()

        print("\n=== 책상별 횟수 ===")
        for pid, d in sorted(dets.items()):
            if d.total() > 0:
                print(f"{pid}: {d.total()}회  (항목별: {d.counts()}, 겹친 것은 1회로 묶음)")


if __name__ == "__main__":
    main()

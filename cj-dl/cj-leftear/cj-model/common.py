"""
왼쪽 귀(안경) 만지기 감지 - 공통 모듈 (collect.py / predict.py 가 함께 사용)

★ 학습 데이터(collect.py)와 예측(predict.py)에서 머리 영역을 '똑같이' 잘라야 정확도가 나오므로
  자르는 규칙(head_crop_box)은 반드시 이 파일 하나만 사용할 것.

좌/우 기준: 학생 본인 기준. COCO 키포인트의 left = 사람의 왼쪽
           (카메라를 마주 보면 학생의 왼쪽 귀는 화면 오른쪽에 보임)
"""
import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_OBSENSOR", "0")
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")

import csv
import json
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
DATA_DIR = BASE / "cj-data"
IMG_DIR = DATA_DIR / "images"      # 클래스별 하위 폴더 (normal/, left_ear/)
YOLO_DIR = DATA_DIR / "yolo"       # train.py가 만드는 YOLO 분류용 train/val 분할
OUT_DIR = BASE / "outputs"

# COCO 17 keypoints
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH, LELB, RELB, LWR, RWR = range(11)
HEAD_KPS = (NOSE, LEYE, REYE, LEAR, REAR)

# 감지 대상 (오른쪽 귀 폴더에서는 이 5줄만 rightear / right_ear / REAR, LEAR / REYE, LEYE 로 바꾸면 됨)
LOG_PREFIX = "leftear"            # 날짜별 기록 파일 이름: outputs/leftear_YYYYMMDD.csv
TARGET_CLASS = "left_ear"
TARGET_EAR, OTHER_EAR = LEAR, REAR
TARGET_EYE, OTHER_EYE = LEYE, REYE


# ------------------------------------------------------------------ 모델·영상
def load_yolo(path: Path):
    """models/ 에 가중치가 없으면 공식 가중치를 받아 models/ 로 옮김"""
    from ultralytics import YOLO
    path = Path(path)
    if not path.exists():
        MODEL_DIR.mkdir(exist_ok=True)
        YOLO(path.name)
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


def open_source(source: str):
    """웹캠 번호 / 영상 경로 / tcp·http 스트림 → (cap, is_live)"""
    is_cam = source.isdigit()
    is_live = is_cam or source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://", "tcp://", "udp://"))
    if is_cam:
        cap = open_camera(int(source))
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"소스를 열 수 없습니다: {source}")
    return cap, is_live


class LatestFrameReader:
    """별도 스레드에서 계속 읽고 '가장 최신 프레임'만 보관 (실시간 지연 방지)"""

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


class FrameSource:
    """실시간이면 최신 프레임만, 영상 파일이면 순서대로 읽음. read() → (ok, frame, t초)"""

    def __init__(self, source: str):
        self.cap, self.is_live = open_source(source)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.reader = LatestFrameReader(self.cap) if self.is_live else None
        self.seq, self.idx, self.t0 = -1, 0, time.time()
        self.t0_wall = time.time()

    def read(self):
        if self.reader:
            ok, frame, self.seq = self.reader.read(self.seq)
            t = time.time() - self.t0
        else:
            ok, frame = self.cap.read()
            t = self.idx / self.fps
        self.idx += 1
        return ok, frame, t

    def clock(self, t):
        """실시간: 실제 시각(시:분:초.1) / 영상 파일: 영상 내 시간(분:초.1)"""
        if self.is_live:
            w = self.t0_wall + t
            return time.strftime("%H:%M:%S", time.localtime(w)) + f".{int(w % 1 * 10)}"
        return f"{int(t // 60):02d}:{t % 60:04.1f}"

    def release(self):
        if self.reader:
            self.reader.release()
        else:
            self.cap.release()


def imwrite(path: Path, img) -> bool:
    """한글 경로에서도 저장되는 imwrite (cv2.imwrite는 Windows 한글 경로에서 조용히 실패)"""
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        buf.tofile(str(path))
    return ok


def get_people(result):
    """YOLO-pose 추적 결과 → [(track_id, box, kp(17,2), conf(17,))]"""
    if result.boxes is None or result.keypoints is None or result.boxes.id is None:
        return []
    ids = result.boxes.id.int().cpu().tolist()
    boxes = result.boxes.xyxy.cpu().numpy()
    kps = result.keypoints.xy.cpu().numpy()
    confs = result.keypoints.conf
    confs = confs.cpu().numpy() if confs is not None else np.ones(kps.shape[:2])
    return list(zip(ids, boxes, kps, confs))


# ------------------------------------------------------------------ 머리 영역 자르기
def _scale_ref(kp, conf, th):
    """크기 기준(어깨 너비에 해당하는 길이). 어깨 → 두 귀 → 두 눈 순서로 대체"""
    if conf[LSH] >= th and conf[RSH] >= th:
        return float(np.linalg.norm(kp[LSH] - kp[RSH]))
    if conf[LEAR] >= th and conf[REAR] >= th:
        return 2.2 * float(np.linalg.norm(kp[LEAR] - kp[REAR]))
    if conf[LEYE] >= th and conf[REYE] >= th:
        return 4.5 * float(np.linalg.norm(kp[LEYE] - kp[REYE]))
    return None


def head_crop_box(kp, conf, img_w, img_h, th=0.4, scale=1.5):
    """
    머리 + 귀 옆으로 올라온 손까지 들어오는 정사각형 영역 (x1, y1, x2, y2) / 실패 시 None
      한 변 = 어깨 너비 × scale, 중심 = 보이는 머리 키포인트 평균에서 약간 아래(턱·손 포함)
    """
    head = [i for i in HEAD_KPS if conf[i] >= th]
    ref = _scale_ref(kp, conf, th)
    if not head or ref is None or ref < 8:
        return None
    cx, cy = np.mean([kp[i] for i in head], axis=0)
    side = ref * scale
    cy += side * 0.12
    x1, y1 = int(cx - side / 2), int(cy - side / 2)
    x2, y2 = int(cx + side / 2), int(cy + side / 2)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return x1, y1, x2, y2


def crop(frame, box, size=224):
    """잘라서 정사각형으로 패딩 후 size×size 로 맞춤 (가장자리에서 잘려도 비율 유지)"""
    x1, y1, x2, y2 = box
    c = frame[y1:y2, x1:x2]
    h, w = c.shape[:2]
    s = max(h, w)
    pad = cv2.copyMakeBorder(c, (s - h) // 2, s - h - (s - h) // 2, (s - w) // 2, s - w - (s - w) // 2,
                             cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(pad, (size, size))


# ------------------------------------------------------------------ 규칙 기반 점수
def ear_point(kp, conf, ear, eye, th=0.4):
    """
    귀 위치. 손에 가려 귀가 안 보이면 같은 쪽 눈에서 추정:
      얼굴 옆 방향(아래 방향에 수직, 코→눈 쪽)으로 얼굴 폭의 30% + 아래로 10% (귀는 눈보다 살짝 아래)
    """
    if conf[ear] >= th:
        return kp[ear]
    if conf[eye] < th or conf[NOSE] < th:
        return None
    face_w, down = face_frame(kp, conf, th)
    if face_w is None:
        return None
    side = np.array([-down[1], down[0]])
    if float((kp[eye] - kp[NOSE]) @ side) < 0:
        side = -side
    return kp[eye] + side * face_w * 0.3 + down * face_w * 0.1


def target_ear_point(kp, conf, th=0.4):
    return ear_point(kp, conf, TARGET_EAR, TARGET_EYE, th)


def other_ear_point(kp, conf, th=0.4):
    return ear_point(kp, conf, OTHER_EAR, OTHER_EYE, th)


HAND_EXT = 0.7    # 손목→손끝: 팔꿈치→손목 방향으로 전완 길이의 70%까지 (손가락 끝이 귀에 닿는 자세)


def hand_points(kp, conf, wrist_th=0.25):
    """
    손 위치 후보: [(손목, 손끝 추정)] (손별)
      귀에 손가락만 살짝 대면(초소형 이어폰 넣기·빼기) 손목은 귀보다 한 뼘 아래 → 팔꿈치→손목 방향으로 연장해 손끝 추정
      팔꿈치가 안 보이면 손끝은 None (손목만으로 판단)
    """
    pts = []
    for wr, el in ((LWR, LELB), (RWR, RELB)):
        if conf[wr] < wrist_th:
            continue
        tip = kp[wr] + (kp[wr] - kp[el]) * HAND_EXT if conf[el] >= wrist_th else None
        pts.append((kp[wr], tip))
    return pts


def face_frame(kp, conf, th=0.4):
    """얼굴 폭(px)과 얼굴 아래 방향 단위벡터(눈 중심→코). 판단 불가 시 (None, None)"""
    if conf[LEAR] >= th and conf[REAR] >= th:
        face_w = float(np.linalg.norm(kp[LEAR] - kp[REAR]))
    elif conf[LEYE] >= th and conf[REYE] >= th:
        face_w = 2.5 * float(np.linalg.norm(kp[LEYE] - kp[REYE]))   # 얼굴 폭 ≈ 눈 간격 × 2.5
    else:
        return None, None
    down = np.array([0.0, 1.0])
    if conf[LEYE] >= th and conf[REYE] >= th and conf[NOSE] >= th:
        v = kp[NOSE] - (kp[LEYE] + kp[REYE]) / 2
        n = float(np.linalg.norm(v))
        if n > 1e-3:
            down = v / n
    return face_w, down


def mouth_point(kp, conf, th=0.4):
    """입 위치 추정: 코에서 얼굴 아래 방향으로 얼굴 폭의 40%만큼"""
    face_w, down = face_frame(kp, conf, th)
    if conf[NOSE] < th or face_w is None:
        return None
    return kp[NOSE] + down * face_w * 0.4


def _closest_on_segment(a, b, q):
    v = b - a
    k = float(np.clip((q - a) @ v / (float(v @ v) + 1e-9), 0.0, 1.0))
    return a + k * v


# 규칙 기준값 (모두 '얼굴 폭' 단위 — 멀리 앉은 학생도 같은 기준)
NEAR_SEG, FAR_SEG = 0.45, 0.9     # 손목~손끝 선이 귀에서 이 거리 이하 → 1점, 이상 → 0점
NEAR_WR, FAR_WR = 1.0, 1.4        # 팔꿈치가 안 보여 손목만 있을 때: 손목이 귀 옆 이 거리 안
WRIST_MAX_DOWN = 1.3              # 손목이 귀보다 얼굴 폭 1.3배 넘게 아래면 (가슴·책상) 제외
MIN_SIDE = 0.6                    # 얼굴 가운데(코=0)→귀(=1) 축에서 이보다 안쪽이면 턱·입·코 → 제외
TIP_MOUTH = 0.5                   # 손끝이 입에서 이 거리 안 + 귀보다 입에 가까움 + 귀보다 TIP_LOW 넘게 아래 → 턱·입 만지기로 제외
TIP_LOW = 0.25                    #   (실측: 턱 잡기 손끝은 귀보다 0.34~0.44 아래, 귀 만지기는 0.07~0.18)


# ------------------------------------------------------------------ 손가락 위치 (MediaPipe Hands, 선택)
# 포즈 모델(17점)에는 손가락이 없어 '팔 방향 연장'으로만 손끝을 추정 → 귓볼·귓구멍·머리카락 밑 터치를 놓침
# MediaPipe 손 모델(21점: 손끝 5개 포함)로 귀 주변을 다시 보면 실제 손끝 위치를 알 수 있음
#   설치 안 돼 있으면 자동으로 기존 방식만 사용 (pip install mediapipe)
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
FINGER_PTS = (4, 8, 12, 16, 20, 6, 10)   # 손끝 5개 + 검지·중지 가운데 마디
NEAR_F, FAR_F = 0.25, 0.45               # 손가락이 귀에서 얼굴 폭 0.25 이내 → 1점, 0.45 이상 → 0점
                                         # (실측: 귀 만지기 0.05~0.12, 귓볼 0.09~0.25, 턱 잡기 0.48~0.82)
F_SIDE, F_SIDE_UNSURE = 0.7, 0.95        # 손가락이 얼굴 가운데(코=0)→귀(=1) 축에서 이 값 이상(귀 쪽·바깥)이어야 인정
EAR_UNSURE = 0.4                         # 코~귀 거리가 얼굴 폭의 0.4 미만 = 귀가 가려져 추정이 볼 쪽으로 당겨짐 → 더 엄격히
                                         # (실측: 귓볼 터치 1.03~1.46 / 턱 0.51, 볼 0.83)


class FingerFinder:
    """귀 주변(얼굴 폭 2.4배)을 잘라 MediaPipe로 손 21점을 찾아 프레임 좌표로 돌려줌"""

    def __init__(self):
        self.available = False
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError:
            print("[손가락] mediapipe가 없어 팔 방향 추정만 사용합니다 (설치: pip install mediapipe)")
            return
        if not HAND_MODEL.exists():
            import urllib.request
            print(f"[손가락] 손 모델 다운로드 → {HAND_MODEL}")
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL)
        self.mp = mp
        # 한글 경로에서 모델 파일을 못 여는 경우가 있어 바이트로 읽어서 전달
        self.det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=HAND_MODEL.read_bytes()), num_hands=2,
            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
        self.available = True
        print("[손가락] MediaPipe 손 모델 사용")

    def find(self, frame, ear, face_w):
        """반환: [손별 (21, 2) 좌표 배열] (못 찾으면 빈 리스트)"""
        H, W = frame.shape[:2]
        s = 2.4 * face_w
        x1, y1 = int(max(0, ear[0] - s)), int(max(0, ear[1] - s))
        x2, y2 = int(min(W, ear[0] + s)), int(min(H, ear[1] + s))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return []
        c = frame[y1:y2, x1:x2]
        sc = max(1.0, 384 / max(c.shape[:2]))           # 멀리 있는 학생은 키워서 찾기
        big = cv2.resize(c, None, fx=sc, fy=sc) if sc > 1 else c
        res = self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                            data=cv2.cvtColor(big, cv2.COLOR_BGR2RGB)))
        bh, bw = big.shape[:2]
        return [np.array([[x1 + p.x * bw / sc, y1 + p.y * bh / sc] for p in hl], np.float32)
                for hl in res.hand_landmarks]


def finger_search_area(kp, conf, th=0.4):
    """
    손가락 모델을 돌릴 학생 고르기 → (귀 위치, 얼굴 폭, 우선) 또는 None
      우선=True: 손목이 머리 근처로 확인됨 (매 프레임 검색) / False: 손목이 불확실 (여유 있을 때 돌아가며 검색)
      두 손이 모두 '확실히' 머리에서 멀 때(책상 위 필기 등)만 건너뜀. 그 외엔 모두 검색
      (멀리 앉은 학생은 손이 귀에 가면 얼굴과 겹쳐 포즈 모델이 손목을 놓침 → '손목이 머리 근처일 때만'
       검색하면 교실 크기(얼굴 폭 25~40px)에서 터치의 절반 가까이를 놓쳤음)
    """
    ear = target_ear_point(kp, conf, th)
    face_w, down = face_frame(kp, conf, th)
    if ear is None or face_w is None:
        return None
    for wr in (LWR, RWR):
        if conf[wr] >= 0.2:
            v = kp[wr] - ear
            if float(np.linalg.norm(v)) / face_w <= 2.2 and float(v @ down) / face_w <= 1.8:
                return ear, face_w, True             # 손목이 머리 높이 근처
    if any(conf[wr] < 0.5 for wr in (LWR, RWR)):
        return ear, face_w, False                    # 손목이 불확실 → 귀 근처일 수 있으니 검색
    return None                                      # 두 손 모두 확실히 아래(책상·무릎)


def finger_score(fingers, ear, other, mouth, face_w, down, center=None):
    """
    손가락 21점으로 대상 귀 만지기 점수. 반환 (score, 거리, 가장 가까운 점, 이유)
      손별로 손끝·마디 중 귀에 가장 가까운 점 → 얼굴 폭 단위 거리로 점수
      제외: 반대쪽 귀에 더 가까움 / 얼굴 안쪽(볼·코) / 턱·입 (얼굴 안쪽 + 입에 더 가깝고 귀보다 TIP_LOW 넘게 아래)
    """
    axis = (ear - center) if center is not None else None
    axis_len2 = float(axis @ axis) if axis is not None else 0.0
    side_min = F_SIDE_UNSURE if axis_len2 > 0 and axis_len2 ** 0.5 / face_w < EAR_UNSURE else F_SIDE
    best, reason = None, "fingers not near ear"
    for hl in fingers:
        pts = hl[list(FINGER_PTS)]
        ds = np.linalg.norm(pts - ear, axis=1) / face_w
        i = int(np.argmin(ds))
        p, d = pts[i], float(ds[i])
        if other is not None and float(np.linalg.norm(p - other)) < d * face_w:
            reason = "fingers at other ear"
            continue
        side = float((p - center) @ axis) / axis_len2 if axis_len2 > 1.0 else 1.0
        if (side < 0.9 and mouth is not None and float(np.linalg.norm(p - mouth)) < d * face_w
                and float((p - ear) @ down) / face_w > TIP_LOW):
            reason = "fingers at chin/mouth"
            continue
        if side < side_min:
            reason = "fingers on face (cheek/nose)"
            continue
        sc = float(np.clip((FAR_F - d) / (FAR_F - NEAR_F), 0.0, 1.0))
        if best is None or sc > best[0] or (sc == best[0] and d < best[1]):
            best = (sc, d, p)
    if best is None:
        return 0.0, None, None, reason
    return best[0], best[1], best[2], ""


def rule_score(kp, conf, th=0.4, fingers=None):
    """
    손가락이 대상 귀에 닿는지 점수 (0~1). 귀 전체를 감싸지 않고 손끝만 대는 동작(초소형 이어폰)까지 잡는 기준
      - 손목→추정 손끝 선분에서 귀와 가장 가까운 점까지 거리(얼굴 폭 단위)로 점수
      - 팔꿈치가 안 보이면 손목이 귀 옆(바깥쪽) 가까이 올라왔는지로 점수
      - 제외: 반대쪽 귀에 더 가까움 / 얼굴 가운데(턱 괴기·입·코) / 손목이 가슴·책상 높이
              / 손끝이 입·턱에서 끝남 (멀리 있는 학생은 귀 추정이 볼 쪽으로 내려와 턱 잡기가 귀로 잡히던 문제)
    fingers: FingerFinder.find() 결과(손가락 21점). 있으면 실제 손끝으로 판단, 없거나 빈 리스트면 팔 방향 추정
    반환: (score, 거리, 디버그 dict) / 판단 불가 시 score=None
    """
    ear = target_ear_point(kp, conf, th)
    other = other_ear_point(kp, conf, th)
    face_w, down = face_frame(kp, conf, th)
    hands = hand_points(kp, conf)
    dbg = {"ear": ear, "hands": hands, "best": None, "reason": "", "mouth": mouth_point(kp, conf, th)}
    if ear is None or face_w is None:
        dbg["reason"] = "no ear" if ear is None else "no face"
        return None, None, dbg
    if fingers:   # 손가락 모델이 손을 찾았으면 실제 손끝 위치로 판단 (팔 방향 추정보다 정확)
        center = kp[NOSE] if conf[NOSE] >= th else ((ear + other) / 2 if other is not None else None)
        sc, d, p, why = finger_score(fingers, ear, other, dbg["mouth"], face_w, down, center)
        dbg["fingers"], dbg["best"], dbg["reason"] = fingers, p, why
        return sc, d, dbg
    if not hands:
        dbg["reason"] = "no wrist"
        return 0.0, None, dbg
    center = kp[NOSE] if conf[NOSE] >= th else ((ear + other) / 2 if other is not None else None)
    axis = (ear - center) if center is not None else None
    axis_len2 = float(axis @ axis) if axis is not None else 0.0

    def side(q):   # 0 = 얼굴 가운데, 1 = 대상 귀, 1보다 크면 귀 바깥쪽
        return float((q - center) @ axis) / axis_len2 if axis_len2 > 1.0 else 1.0

    best, reason = None, "hand low"
    for wrist, tip in hands:
        if float((wrist - ear) @ down) / face_w > WRIST_MAX_DOWN:
            continue                                              # 이 손은 책상·가슴 높이
        up = tip is not None and float((tip - wrist) @ down) < 0     # 손끝이 위(귀 쪽)를 향함
        mouth = dbg["mouth"]
        if up and mouth is not None:
            dm, de = float(np.linalg.norm(tip - mouth)), float(np.linalg.norm(tip - ear))
            if dm < de and dm / face_w < TIP_MOUTH and float((tip - ear) @ down) / face_w > TIP_LOW:
                reason = "hand at chin/mouth"
                continue
        # 손목→손끝 선 위의 점들 중 '귀 쪽'에 있는 점만 후보 (팔이 옆에서 비스듬히 올라와 끝이 볼까지 넘어가도 귀 옆 구간은 인정)
        cands = [wrist + (tip - wrist) * k for k in np.linspace(0, 1, 11)] if up else [wrist]
        ok = []
        for q in cands:
            if other is not None and float(np.linalg.norm(q - other)) < float(np.linalg.norm(q - ear)):
                continue
            if side(q) < MIN_SIDE:
                continue
            ok.append(q)
        if not ok:
            reason = "face center / other ear"                     # 손은 올라왔지만 귀 쪽이 아님
            continue
        p = min(ok, key=lambda q: float(np.linalg.norm(q - ear)))
        d = float(np.linalg.norm(p - ear)) / face_w
        if up:
            sc = (FAR_SEG - d) / (FAR_SEG - NEAR_SEG)
        else:   # 손목만: 귀와 같은 쪽 바깥(볼 옆)으로 올라온 경우만
            sc = (FAR_WR - d) / (FAR_WR - NEAR_WR) if side(wrist) >= 0.8 else 0.0
        sc = float(np.clip(sc, 0.0, 1.0))
        if best is None or sc > best[0] or (sc == best[0] and d < best[1]):
            best = (sc, d, p)
    if best is None:
        dbg["reason"] = reason
        return 0.0, None, dbg
    dbg["best"] = best[2]
    return best[0], best[1], dbg


# ------------------------------------------------------------------ 횟수 집계 상태머신
class TouchCounter:
    """
    학생 1명의 '만지는 중' 점수(0~1)를 받아 횟수를 셈
      EMA 스무딩 → on_th 이상이 min_dur 초 지속되면 1회 → off_th 아래가 release 초 이어져야 종료
      (빨리 잡되, 점수가 잠깐 흔들려 한 번 만진 걸 여러 번으로 세지 않도록 종료는 천천히)
    이벤트 형식은 cj-inclination(tilt.py)과 동일 → 병합 시 EventRecorder 그대로 공용
    """

    def __init__(self, label=TARGET_CLASS, on_th=0.6, off_th=0.4, min_dur=0.2, alpha=0.8, lost_sec=1.0, release=0.8):
        self.label, self.on_th, self.off_th = label, on_th, off_th
        self.min_dur, self.alpha, self.lost_sec, self.release = min_dur, alpha, lost_sec, release
        self.p, self.state, self.over_since, self.under_since = None, "NORMAL", None, None
        self.count, self.alert_start, self.peak, self.last_seen = 0, None, 0.0, None

    def update(self, score, t):
        """score None = 이번 프레임 판단 불가(사람 안 보임 등). 반환 dict: p, events, ended"""
        out = {"p": self.p, "events": [], "ended": []}
        if score is None:
            if self.last_seen is not None and t - self.last_seen > self.lost_sec:
                self.over_since = None
            return out
        self.last_seen = t
        self.p = score if self.p is None else self.alpha * score + (1 - self.alpha) * self.p
        out["p"] = self.p
        if self.state == "NORMAL":
            if self.p >= self.on_th:
                self.over_since = self.over_since if self.over_since is not None else t
                if t - self.over_since >= self.min_dur:
                    self.state, self.count = "ALERT", self.count + 1
                    self.alert_start, self.peak = self.over_since, self.p
                    out["events"].append({"feature": self.label, "label": self.label,
                                          "start_t": self.alert_start, "t": t})
            else:
                self.over_since = None
        else:
            self.peak = max(self.peak, self.p)
            if self.p < self.off_th:
                self.under_since = self.under_since if self.under_since is not None else t
                if t - self.under_since >= self.release:      # 손을 뗀 상태가 release 초 이어짐 → 종료 (뗀 시각 기준)
                    self.state, self.over_since = "NORMAL", None
                    out["ended"].append(self._ended(self.under_since))
                    self.under_since = None
            else:
                self.under_since = None                        # 다시 만짐 → 같은 1회로 이어감
        return out

    def _ended(self, end_t):
        return {"feature": self.label, "label": self.label, "start_t": self.alert_start,
                "end_t": end_t, "duration": end_t - self.alert_start, "peak": self.peak}

    def close_open(self, end_t=None):
        end_t = end_t if end_t is not None else self.last_seen
        if self.state == "ALERT" and end_t is not None:
            if self.under_since is not None:                   # 이미 손을 뗀 상태였으면 뗀 시각으로 마감
                end_t = min(end_t, self.under_since)
            self.state, self.over_since, self.under_since = "NORMAL", None, None
            return [self._ended(end_t)]
        return []


# ------------------------------------------------------------------ 책상(자리) 번호
class SeatMap:
    """
    책상 번호 D01, D02 ... — 시작할 때 scan_sec 초 동안 교실을 훑어 앉은 자리를 자동 인식하고 이후 고정
      - 훑는 동안 보인 머리 위치를 모아, 같은 곳에 반복해서 보인 위치(전체 프레임의 min_ratio 이상)를 자리로 확정
        (지나가는 사람은 잠깐만 보이므로 자리가 되지 않음)
      - 번호 순서: 화면 아래(카메라에 가까운 앞줄)부터 한 줄씩, 줄 안에서는 화면 왼쪽부터
        → 카메라 위치와 좌석 배치가 같으면 실행할 때마다 같은 책상에 같은 번호
      - 실행 중: 사람마다 가장 가까운 자리(자리 머리 크기의 match 배 이내, 한 자리에 한 명)에 배정.
        어느 자리에도 안 맞는 사람(감독관 등)은 None → 기록하지 않음
      - rescan(): 기존 자리 번호는 그대로 두고 새로 생긴 자리만 다음 번호로 추가 (늦게 온 학생)
    """

    def __init__(self, scan_sec=5.0, match=1.0, min_ratio=0.4):
        self.scan_sec, self.match, self.min_ratio = scan_sec, match, min_ratio
        self.seats = {}                 # 번호 → (cx, cy, size)
        self._start_scan()

    def _start_scan(self):
        self.scanning, self.t0, self.samples = True, None, []

    def rescan(self):
        self._start_scan()

    def remaining(self, t):
        return self.scan_sec if self.t0 is None else max(0.0, self.scan_sec - (t - self.t0))

    def add_scan(self, pts, t):
        """훑는 중 한 프레임의 머리 위치들 [(cx, cy, size)]. 확정되면 True"""
        if self.t0 is None:
            self.t0 = t
        self.samples.append(pts)
        if t - self.t0 < self.scan_sec:
            return False
        added = self._finalize()
        if not self.seats:
            print("[자리] 사람이 안 보여 다시 훑습니다")
            self._start_scan()
            return False
        self.scanning = False
        print(f"[자리] {len(self.seats)}개 인식" + (f" (새로 추가: {', '.join(added)})" if added else ""))
        return True

    def _finalize(self):
        clusters = []                   # [합x, 합y, 합size, 개수, 보인 프레임 집합]
        for fi, pts in enumerate(self.samples):
            for cx, cy, sz in pts:
                best = None
                for c in clusters:
                    mx, my, ms = c[0] / c[3], c[1] / c[3], c[2] / c[3]
                    dd = float(np.hypot(cx - mx, cy - my))
                    if dd <= 0.6 * max(sz, ms) and (best is None or dd < best[0]):
                        best = (dd, c)
                if best is None:
                    clusters.append([cx, cy, sz, 1, {fi}])
                else:
                    c = best[1]
                    c[0] += cx; c[1] += cy; c[2] += sz; c[3] += 1; c[4].add(fi)
        n_frames = max(1, len(self.samples))
        found = [(c[0] / c[3], c[1] / c[3], c[2] / c[3]) for c in clusters if len(c[4]) >= self.min_ratio * n_frames]
        # 이미 있는 자리와 겹치는 것은 버림 (rescan 시 기존 번호 유지)
        new = [f for f in found
               if all(np.hypot(f[0] - s[0], f[1] - s[1]) > 0.6 * max(f[2], s[2]) for s in self.seats.values())]
        # 앞줄(화면 아래)부터 줄 나누기 → 줄 안에서 왼쪽부터
        new.sort(key=lambda f: -f[1])
        rows = []
        for f in new:
            if rows and abs(f[1] - np.mean([r[1] for r in rows[-1]])) <= 0.5 * f[2]:
                rows[-1].append(f)
            else:
                rows.append([f])
        added = []
        for row in rows:
            for f in sorted(row, key=lambda f: f[0]):
                sid = f"D{len(self.seats) + 1:02d}"
                self.seats[sid] = f
                added.append(sid)
        return added

    def assign(self, tracks):
        """tracks: [(추적ID, (cx, cy, size))] → {추적ID: 책상번호 또는 None}. 가까운 쌍부터 한 자리에 한 명"""
        pairs = []
        for tid, (cx, cy, sz) in tracks:
            for sid, (sx, sy, ss) in self.seats.items():
                dd = float(np.hypot(cx - sx, cy - sy))
                if dd <= self.match * max(sz, ss):
                    pairs.append((dd / ss, tid, sid))
        out, used = {tid: None for tid, _ in tracks}, set()
        for _, tid, sid in sorted(pairs, key=lambda x: x[0]):
            if out[tid] is None and sid not in used:
                out[tid] = sid
                used.add(sid)
        return out

    def draw(self, show, occupied=()):
        """자리 표시: 점 + 번호 (사람이 배정된 자리는 흰색, 빈 자리는 회색)"""
        for sid, (sx, sy, ss) in self.seats.items():
            col = (255, 255, 255) if sid in occupied else (150, 150, 150)
            cv2.circle(show, (int(sx), int(sy)), 4, col, -1)
            cv2.putText(show, sid, (int(sx) + 6, int(sy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

    def save(self, frame, prefix):
        """자리 배치 기록: outputs/seats/<prefix>_<시각>.json + .jpg (번호가 어느 책상인지 확인용)"""
        d = OUT_DIR / "seats"
        d.mkdir(parents=True, exist_ok=True)
        name = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
        with open(d / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump({k: [round(float(x), 1) for x in v] for k, v in self.seats.items()}, f, ensure_ascii=False, indent=1)
        img = frame.copy()
        for sid, (sx, sy, ss) in self.seats.items():
            cv2.circle(img, (int(sx), int(sy)), int(ss / 2), (0, 255, 255), 2)
            cv2.putText(img, sid, (int(sx - ss / 2), int(sy - ss / 2) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)
        imwrite(d / f"{name}.jpg", img)
        return d / f"{name}.jpg"


# ------------------------------------------------------------------ 증거 기록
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
            return True     # 엑셀로 잠긴 파일 → 쓰기 단계에서 처리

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
    seat_id = SeatMap 책상 번호(D01..), 같은 책상의 기록이 쌓임. 세션 = 실행 시각(HHMMSS)
    """
    HEADER = ["date", "session", "no", "seat_id", "behavior", "start_time", "detect_time", "end_time",
              "duration_sec", "peak", "snapshot"]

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
        c = crop(frame, (x1, y1, x2, y2), size=320)
        cv2.putText(c, f"{pid} {ev['label']} {start_s}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 2, cv2.LINE_AA)
        imwrite(snap_dir / f"{name}_crop.jpg", c)
        self.open[(pid, ev["feature"])] = {"no": self.n, "label": ev["label"], "start": start_s, "detect": det_s,
                                           "date": date, "snapshot": f"snapshots/{date}/{name}.jpg"}

    def on_end(self, pid, e):
        rec = self.open.pop((pid, e["feature"]), None)
        if rec is None:
            return
        end_s = self.clock(e["end_t"])
        self.csv.write([rec["date"], self.session, rec["no"], pid, rec["label"], rec["start"], rec["detect"],
                        end_s, f"{e['duration']:.1f}", f"{e['peak']:.2f}", rec["snapshot"]])
        print(f"  └ #{rec['no']} {pid} {rec['label']} 종료  {rec['start']} ~ {end_s}  ({e['duration']:.1f}초)")

    def close(self):
        if not self.csv.flush():
            print(f"[경고] 파일이 잠겨 {len(self.csv.pending)}줄을 기록하지 못했습니다. 엑셀을 닫고 다시 실행하세요.")
            for _, row in self.csv.pending:
                print("   ", ",".join(map(str, row)))
        print(f"\n이벤트 기록: {self.csv.path()}  (이번 실행 {self.n}건, 세션 {self.session})")

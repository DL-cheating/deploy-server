"""손가락까지 찾는 손 인식 (MediaPipe Hand Landmarker) — 옷 만지기 오탐 줄이기용 (12/13)

손목 점 하나로는 '턱 괴기·귀 만지기·안경·머리 넘기기'와 '옷 만지기'를 구분 못 함
(위에서 내려다보는 카메라에선 가슴과 턱이 가깝게 보임) → 손 전체 모양을 봄.
손목이 가슴 영역에 들어온 순간에만 돌려서 느려지지 않게 함.

준비: pip install mediapipe
      손 모델 파일 → jh-model/models/hand_landmarker.task
      https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
없으면 경고만 하고 예전처럼(손목 점만) 판정
"""

import os

import cv2
import numpy as np

from .jh_common import L_SH, R_SH

MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hand_landmarker.task")
UPSCALE = 3      # 사람 상반신을 이만큼 키워서 찾음 (멀리 있으면 손이 작아서)
HAND_CONF = 0.3
MATCH = 0.6      # 손 인식 결과의 손목이 YOLO 손목에서 어깨 너비의 이 비율 안이어야 같은 손

_lm = None
_ready = None  # None: 아직 안 봄, True/False


def ready():
    global _lm, _ready
    if _ready is None:
        try:
            import mediapipe as mp  # noqa: F401
            from mediapipe.tasks.python import BaseOptions, vision
            if not os.path.exists(MODEL):
                raise FileNotFoundError(MODEL)
            _lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL), num_hands=2,
                min_hand_detection_confidence=HAND_CONF, min_hand_presence_confidence=HAND_CONF))
            _ready = True
        except Exception as e:  # 설치 안 됨 / 모델 없음
            print(f"[손 인식] 사용 안 함 ({type(e).__name__}: {e}) → 옷 만지기는 손목 점만으로 판정")
            _ready = False
    return _ready


def find(frame, person):
    """person 상반신 주변에서 손들을 찾아 [21x2 화면 좌표 배열] 목록으로. 못 하면 None"""
    if frame is None or not ready():
        return None
    import mediapipe as mp
    k = person["kxy"]
    sx1, sx2 = sorted([k[L_SH][0], k[R_SH][0]])
    sw = sx2 - sx1
    sy = (k[L_SH][1] + k[R_SH][1]) / 2
    x1, y1 = max(0, int(sx1 - 0.9 * sw)), max(0, int(sy - 1.1 * sw))
    x2, y2 = min(frame.shape[1], int(sx2 + 0.9 * sw)), min(frame.shape[0], int(sy + 1.2 * sw))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return []
    c = cv2.resize(frame[y1:y2, x1:x2], None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    r = _lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))))
    return [np.array([[x1 + q.x * c.shape[1] / UPSCALE, y1 + q.y * c.shape[0] / UPSCALE] for q in h])
            for h in r.hand_landmarks]


def match(hands, wrist, sw):
    """YOLO 손목에 가장 가까운 손 (MATCH 안). 없으면 None"""
    best = None
    for h in hands:
        d = float(np.hypot(*(h[0] - wrist))) / sw
        if d <= MATCH and (best is None or d < best[0]):
            best = (d, h)
    return None if best is None else best[1]

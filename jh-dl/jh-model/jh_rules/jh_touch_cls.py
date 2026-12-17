"""옷 만지기 손 사진 판정 모델 (12/13) — 우리 데이터로 직접 학습한 부분

손목이 가슴 영역에 있고 손 모양 규칙(jh_hands)도 통과한 장면만, 손 주변 사진을 잘라
'옷을 만지는 손인지' 확률을 냄. 확률이 CLS_THR 보다 낮으면 세지 않음.

모델 구조 (전이 학습)
  사진 특징: YOLO11s-pose 의 몸통(backbone)이 뽑는 512개 숫자 (이미 학습된 신경망, 고정)
  판정 부분: 그 512개로 '만짐 / 아님'을 맞히는 로지스틱 회귀 → 우리 데이터로 학습 (jh_train_touch.py)
학습 데이터: 학습용 녹화(jh_collect.py --set touch / desk, 본인)
  만짐 = 어깨 주변·팔·가슴·배 만지기 / 아님 = 목 만지기·턱 괴기·머리·귀 만지기·책상 위 손·쉬는 중
모델 파일: models/jh_touch_cls.joblib (GitHub 에 안 올라감). 없으면 이 단계는 건너뜀
"""

import os

import cv2
import numpy as np

from .jh_common import L_SH, R_SH

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(HERE, "models", "jh_touch_cls.joblib")
YOLO_W = os.path.join(HERE, "yolo11s-pose.pt")
SZ = 96          # 자른 사진 크기
CLS_THR = 0.7    # 이 확률 이상이어야 셈 (임의값. 조원 영상: 0.6→F1 0.70, 0.7→0.74, 0.8→0.62. 시험 영상으로 고른 값이라 부풀었을 수 있음, 12/13)

_clf = _yolo = None
_ready = None


def ready():
    global _clf, _yolo, _ready
    if _ready is None:
        try:
            import joblib
            from ultralytics import YOLO
            if not os.path.exists(MODEL):
                raise FileNotFoundError(MODEL)
            _clf = joblib.load(MODEL)
            _yolo = YOLO(YOLO_W)  # 판정용 YOLO 와 따로 (사진 크기 설정이 섞이지 않게)
            _ready = True
        except Exception as e:
            print(f"[옷 만지기 모델] 사용 안 함 ({type(e).__name__}: {e}) → 손 모양 규칙까지만 판정")
            _ready = False
    return _ready


def crop(frame, person, j):
    """손목 j 주변 손 사진 (팔꿈치→손목 방향으로 조금 나간 곳이 가운데, 한 변 = 어깨 너비 1.2배)"""
    k = person["kxy"]
    sw = abs(k[L_SH][0] - k[R_SH][0])
    e = 7 if j == 9 else 8
    d = k[j] - k[e]
    n = float(np.hypot(*d))
    c = k[j] + (d / n * 0.25 * sw if n > 1 else 0)
    h = 0.6 * sw
    x1, y1, x2, y2 = int(c[0] - h), int(c[1] - h), int(c[0] + h), int(c[1] + h)
    if x2 - x1 < 6:
        return None
    P = 200
    pad = cv2.copyMakeBorder(frame, P, P, P, P, cv2.BORDER_CONSTANT)
    return cv2.resize(pad[y1 + P:y2 + P, x1 + P:x2 + P], (SZ, SZ), interpolation=cv2.INTER_AREA)


def features(model, imgs):
    """YOLO 몸통 특징 (사진마다 512개)"""
    out = []
    for i in range(0, len(imgs), 32):
        out += [e.cpu().numpy() for e in model.embed(list(imgs[i:i + 32]), imgsz=SZ, verbose=False)]
    return np.array(out)


def prob(frame, person, j):
    """옷을 만지는 손일 확률 (좌우 뒤집은 사진과 평균). 모델이 없으면 None"""
    if frame is None or not ready():
        return None
    c = crop(frame, person, j)
    if c is None:
        return None
    f = features(_yolo, [c, c[:, ::-1].copy()])
    return float(_clf.predict_proba(f)[:, 1].mean())

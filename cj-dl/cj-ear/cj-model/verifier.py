"""
귀 만지기 2단계 검증 — 규칙(1단계)이 잡은 후보를 학습 모델로 한 번 더 확인

1단계 규칙은 '손가락이 귀 근처인가'(위치)만 봄 → 안경 벗기·머리 넘기기·턱 괴기처럼
손이 귀 옆을 지나가는 동작도 잡힘. 2단계는 손 모양·방향·자세까지 숫자로 바꿔 학습 모델이 판정.

  특징 1) 좌표: 얼굴 기준 (귀=원점, x=귀 바깥쪽, y=아래, 단위=얼굴 폭) — 왼쪽·오른쪽 귀를 같은 모델로
    - 귀에 가장 가까운 손의 21점 중 12점 위치 (손목·손끝 5·손가락 뿌리 4·검지/중지 가운데 마디)
    - 손 크기, 손가락 펴짐 정도, 손 방향 (손목→중지 뿌리)
    - 규칙 점수, 귀까지 거리, 손 개수, 고개 돌림 정도, 포즈 손목 위치
  특징 2) 이미지: 귀 주변(얼굴 폭 2.6배 정사각형)을 잘라 YOLO11s-pose 백본으로 512차원 벡터 → PCA 16차원
    (안경테를 쥔 손, 머리카락을 쓸어넘기는 손처럼 좌표로는 비슷한 동작을 모양으로 구분)
  모델: LightGBM 이 프레임마다 확률 → 한 번의 행동(이벤트) 동안 평균 → 기준 미만이면 버림
  학습: cj-eval/train_ear_verifier.py (답지가 있는 영상으로, 학생 하나씩 빼고 검증한 점수도 출력)
"""
from pathlib import Path

import numpy as np

import cv2

from common import LWR, MODEL_DIR, NOSE, RWR, SIDES, face_frame, target_ear_point

VERIFIER_PATH = MODEL_DIR / "ear_verifier.pkl"
EMBED_MODEL = MODEL_DIR / "yolo11s-pose.pt"
CROP_HALF, CROP_SIZE = 1.3, 160          # 귀 중심 ± 얼굴 폭 1.3배, 160×160 으로 맞춤
HAND_IDX = (0, 4, 8, 12, 16, 20, 5, 9, 13, 17, 6, 10)   # 손목, 손끝 5, 손가락 뿌리 4, 검지·중지 가운데 마디
TIPS, MCPS = (4, 8, 12, 16, 20), (2, 5, 9, 13, 17)


def _names():
    n = [f"h{i}_{a}" for i in HAND_IDX for a in "xy"]
    n += ["hand_size", "fold_0", "fold_1", "fold_2", "fold_3", "fold_4", "dir_x", "dir_y",
          "cent_x", "cent_y", "best_x", "best_y", "best_d", "n_hands", "other_hand_d",
          "score", "yaw", "ear_conf", "other_ear_conf", "wr_x", "wr_y", "has_fingers"]
    return n


FEATURES = _names()


def frame_features(kp, conf, side, score, dbg, th=0.4):
    """한 프레임·한쪽 귀의 특징 벡터 (len(FEATURES),). 계산 불가 값은 NaN. 얼굴 기준을 못 잡으면 None"""
    ear = dbg.get("ear")
    face_w, down = face_frame(kp, conf, th)
    if ear is None or face_w is None:
        return None
    e_ear, _, o_ear, _ = SIDES[side]
    out = np.array([down[1], -down[0]])                   # 아래 방향에 수직
    ref = kp[NOSE] if conf[NOSE] >= th else (kp[o_ear] if conf[o_ear] >= th else None)
    if ref is not None and float((ear - ref) @ out) < 0:  # 코(또는 반대 귀) → 귀 방향이 +x
        out = -out

    def loc(p):
        v = (np.asarray(p, np.float64) - ear) / face_w
        return float(v @ out), float(v @ down)

    f = dict.fromkeys(FEATURES, np.nan)
    f["score"] = score
    f["ear_conf"], f["other_ear_conf"] = float(conf[e_ear]), float(conf[o_ear])
    if conf[NOSE] >= th:
        f["yaw"] = abs(loc(kp[NOSE])[0])                  # 코가 귀에서 옆으로 얼마나 떨어져 보이나 (정면 ≈ 0.5)
    wrs = [kp[w] for w in (LWR, RWR) if conf[w] >= 0.25]
    if wrs:
        f["wr_x"], f["wr_y"] = loc(min(wrs, key=lambda w: float(np.linalg.norm(w - ear))))
    fingers = dbg.get("fingers") or []
    f["has_fingers"] = float(bool(fingers))
    f["n_hands"] = float(len(fingers))
    if fingers:
        ds = [float(np.min(np.linalg.norm(h - ear, axis=1))) for h in fingers]
        k = int(np.argmin(ds))
        h = fingers[k]
        if len(fingers) > 1:
            f["other_hand_d"] = sorted(ds)[1] / face_w
        for i in HAND_IDX:
            f[f"h{i}_x"], f[f"h{i}_y"] = loc(h[i])
        palm = float(np.linalg.norm(h[9] - h[0])) + 1e-6
        f["hand_size"] = palm / face_w
        for j, (t, m) in enumerate(zip(TIPS, MCPS)):          # 손끝이 손목에서 먼가(펴짐) / 가까운가(쥠)
            f[f"fold_{j}"] = float(np.linalg.norm(h[t] - h[0])) / (float(np.linalg.norm(h[m] - h[0])) + 1e-6)
        dx, dy = loc(h[9])
        wx, wy = loc(h[0])
        n = float(np.hypot(dx - wx, dy - wy)) + 1e-6
        f["dir_x"], f["dir_y"] = (dx - wx) / n, (dy - wy) / n
        f["cent_x"], f["cent_y"] = loc(h.mean(axis=0))
    if dbg.get("best") is not None:
        f["best_x"], f["best_y"] = loc(dbg["best"])
        f["best_d"] = float(np.linalg.norm(np.asarray(dbg["best"]) - ear)) / face_w
    return np.array([f[n] for n in FEATURES], np.float32)


def ear_crop(frame, kp, conf, side, th=0.4):
    """귀 주변 정사각형 crop (CROP_SIZE). 학생 왼쪽 귀는 좌우를 뒤집어 오른쪽 귀와 같은 방향으로. 못 자르면 None"""
    ear = target_ear_point(kp, conf, side, th)
    fw, _ = face_frame(kp, conf, th)
    if ear is None or fw is None:
        return None
    s = CROP_HALF * fw
    x1, y1 = int(max(0, ear[0] - s)), int(max(0, ear[1] - s))
    x2, y2 = int(ear[0] + s), int(ear[1] + s)
    c = frame[y1:y2, x1:x2]
    if c.size == 0:
        return None
    c = cv2.resize(c, (CROP_SIZE, CROP_SIZE))
    return cv2.flip(c, 1) if side == "left_ear" else c


class Embedder:
    """crop 목록 → 512차원 이미지 벡터 (YOLO11s-pose 백본, 추가 학습 없음)"""

    def __init__(self, path=EMBED_MODEL):
        from ultralytics import YOLO
        self.model = YOLO(str(path))          # 없으면 ultralytics 가 자동 다운로드

    def __call__(self, crops):
        if not crops:
            return []
        return [e.cpu().numpy().ravel() for e in self.model.embed(crops, imgsz=CROP_SIZE, verbose=False)]


def combine(geo, emb, pca):
    """좌표 특징 + 이미지 PCA 특징 → 모델 입력 (n, len(FEATURES)+npc)"""
    return np.hstack([np.vstack(geo), pca.transform(np.vstack(emb))]).astype(np.float32)


class EarVerifier:
    """학습된 검증 모델. 파일이 없으면 available=False (1단계 규칙만 사용)"""

    def __init__(self, path=VERIFIER_PATH, threshold=None):
        self.available = False
        path = Path(path)
        if not path.exists():
            print(f"[검증] 모델 없음 ({path.name}) → 규칙만 사용 (학습: python train_verifier.py)")
            return
        import joblib
        d = joblib.load(path)
        if d.get("features") != FEATURES:
            print("[검증] 모델의 특징 목록이 코드와 다름 → 다시 학습 필요. 규칙만 사용")
            return
        self.model, self.pca = d["model"], d["pca"]
        self.threshold = threshold if threshold is not None else d["threshold"]
        self.embed = Embedder()
        self.available = True
        print(f"[검증] 2단계 검증 모델 사용 (기준 {self.threshold:.2f}, 학습 이벤트 {d.get('n_events', '?')}개)")

    def probs(self, frame, items):
        """items: [(kp, conf, side, geo특징)] → 프레임별 '귀 만지기' 확률 목록 (crop 실패는 None)"""
        crops, keep = [], []
        for k, (kp, conf, side, _) in enumerate(items):
            c = ear_crop(frame, kp, conf, side)
            if c is not None:
                crops.append(c)
                keep.append(k)
        out = [None] * len(items)
        if crops:
            p = self.model.predict_proba(combine([items[k][3] for k in keep], self.embed(crops), self.pca))[:, 1]
            for k, v in zip(keep, p):
                out[k] = float(v)
        return out

"""옷 만지기 모델 2개 학습 (12/13)
  1) 손 사진 판정 모델 → models/jh_touch_cls.joblib
  2) 시간 흐름 모델 (1D-CNN) → models/jh_touch_seq.pt

    python jh_train_touch.py                 # results/collect/collect_*.npz + 같은 이름 .mp4 전부
    python jh_train_touch.py --check         # 회차 하나씩 빼고 학습 → 뺀 회차로 시험한 점수도 출력
    python jh_train_touch.py --normal        # 정상 시험 영상 예시(results/collect/normal_*.npz)도 '아님'으로 같이 학습

12/14: 정상 시험 영상(jh_extract_normal.py)의 '아님' 예시는 기본으로는 안 씀.
  시험해 보니(0라운드 2개, 1832개) 조원 영상 F1 0.78 → 0.33. '만짐' 예시는 전부 정면 녹화, 높은 각도 장면은 전부 '아님'이라
  모델이 '높은 각도 = 아님'으로 배워 버림. 같은 시험장 영상의 '만짐' 예시(1라운드~)가 생긴 뒤에 같이 써야 함.

학습용 녹화(jh_collect.py)에서 손목이 가슴 영역에 들어온 장면의 손 사진을 잘라
  만짐(1) = 어깨 주변 / 팔 / 가슴·배(배꼽 위) 만지기
  아님(0) = 목 만지기 / 턱 괴기 / 머리·귀 만지기 / 책상 위 손 / 쉬는 중
YOLO11s-pose 몸통 특징(고정) 512개 → 로지스틱 회귀 학습 (jh_rules/jh_touch_cls.py 설명 참고)
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jh_rules import jh_touch_clothes as tc  # noqa: E402
from jh_rules import jh_touch_cls as cls  # noqa: E402
from jh_rules import jh_touch_seq as seq  # noqa: E402

POS = {2, 3, 4}       # jh_collect.py 정답 번호: 어깨, 팔, 상반신
NEG = {0, 1, 7, 8}    # 쉬는 중·책상 위 손, 목, 턱 괴기, 머리·귀
C = 0.001             # 규제 세기 (작을수록 단순한 모델, 12/13 조원 영상에서 0.001 > 0.01 > 0.1)


def load(files):
    X, y, grp = [], [], []
    for npz in files:
        mp4 = npz[:-4] + ".mp4"
        if not os.path.exists(mp4):
            print("영상 없음, 건너뜀:", mp4)
            continue
        d = np.load(npz)
        cap = cv2.VideoCapture(mp4)
        fps = cap.get(cv2.CAP_PROP_FPS)
        want = {int(round(t * fps)): i for i, t in enumerate(d["t"])}
        fi = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            i = want.get(fi)
            fi += 1
            if i is None:
                continue
            lab = int(d["label"][i])
            if lab not in POS and lab not in NEG:
                continue
            p = {"kxy": d["kxy"][i], "kc": d["kc"][i], "box": d["box"][i]}
            if min(p["kc"][5], p["kc"][6]) < 0.5:
                continue
            for j in (9, 10):
                if tc.wrist_in(p, None, j):
                    c = cls.crop(f, p, j)
                    if c is not None:
                        X.append(c)
                        y.append(int(lab in POS))
                        grp.append(f"{os.path.basename(npz)}#{int(d['round'][i])}")
    return np.array(X), np.array(y), np.array(grp)


def load_normal(files):
    """정상 시험 영상 예시 → 손 사진, 시간 흐름 창, 묶음 이름 (모두 '아님')"""
    C_, W_, G_ = [], [], []
    for f in files:
        d = np.load(f)
        C_ += list(d["crops"])
        W_ += list(d["wins"])
        G_ += [os.path.basename(f)] * len(d["crops"])
    return np.array(C_, np.uint8).reshape(-1, cls.SZ, cls.SZ, 3), np.array(W_, np.float32).reshape(-1, seq.STEPS, 21), np.array(G_)


def load_seq(files):
    """학습용 녹화 관절 → 시간 흐름 창 (STEPS, 21) 들"""
    X, y = [], []
    for npz in files:
        d = np.load(npz)
        series = [(float(d["t"][i]), {"kxy": d["kxy"][i], "kc": d["kc"][i], "box": d["box"][i]}) for i in range(len(d["t"]))]
        for i, (t, p) in enumerate(series):
            lab = int(d["label"][i])
            if (lab not in POS and lab not in NEG) or min(p["kc"][5], p["kc"][6]) < 0.5:
                continue
            for j in (9, 10):
                if tc.wrist_in(p, None, j):
                    X.append(seq.window(series, t, j))
                    y.append(int(lab in POS))
    return np.array(X, np.float32), np.array(y)


def train_seq(X, y, seeds=3, epochs=80):
    """1D-CNN 학습. 녹화(정면 가까운 각도)를 시험장(높은 각도)처럼 보이게 세로 누르기·기울이기 변형을 섞음"""
    import torch
    import torch.nn as nn
    torch.set_num_threads(8)

    def aug(xb):
        xb = xb.clone()
        B = xb.shape[0]
        m = xb[:, :, 2::3] > 0
        x, yy = xb[:, :, 0::3], xb[:, :, 1::3]
        sy = torch.empty(B, 1, 1).uniform_(0.45, 1.0)   # 위에서 내려다보면 세로가 눌려 보임
        sx = torch.empty(B, 1, 1).uniform_(0.85, 1.15)
        th = torch.empty(B, 1, 1).uniform_(-0.2, 0.2)   # 기울이기
        x2, y2 = x * sx, yy * sy
        x, yy = x2 * torch.cos(th) - y2 * torch.sin(th), x2 * torch.sin(th) + y2 * torch.cos(th)
        sc = 1 + 0.1 * torch.randn(B, 1, 1)
        x = x * sc + 0.04 * torch.randn_like(x)
        yy = yy * sc + 0.04 * torch.randn_like(yy)
        xb[:, :, 0::3] = torch.where(m, x, xb[:, :, 0::3])
        xb[:, :, 1::3] = torch.where(m, yy, xb[:, :, 1::3])
        return torch.roll(xb, int(np.random.randint(-2, 3)), 1)

    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - y.sum()) / max(1, y.sum()), dtype=torch.float32))
    sds = []
    for sd in range(seeds):
        torch.manual_seed(sd)
        np.random.seed(sd)
        net = seq.build()
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-3)
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(len(yt))
            for i in range(0, len(yt), 32):
                b = perm[i:i + 32]
                opt.zero_grad()
                lf(net(aug(Xt[b])), yt[b]).backward()
                opt.step()
        sds.append(net.state_dict())
    return sds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--normal", action="store_true")
    ap.add_argument("--save-dir", default=None, help="모델 저장 폴더 (기본: models/)")
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib
    from ultralytics import YOLO

    files = a.files or sorted(glob.glob("results/collect/collect_*.npz"))
    X, y, grp = load(files)
    nfiles = [] if not a.normal else sorted(glob.glob("results/collect/normal_*.npz"))
    NC, NW, NG = load_normal(nfiles)
    if len(NC):
        print(f"정상 시험 영상 '아님' 예시 {len(NC)}개 ({', '.join(os.path.basename(f) for f in nfiles)})")
        X = np.concatenate([X, NC])
        y = np.concatenate([y, np.zeros(len(NC), int)])
        grp = np.concatenate([grp, NG])
    if a.save_dir:
        os.makedirs(a.save_dir, exist_ok=True)
        cls.MODEL = os.path.join(a.save_dir, os.path.basename(cls.MODEL))
        seq.MODEL = os.path.join(a.save_dir, os.path.basename(seq.MODEL))
    print(f"손 사진 {len(X)}장 (만짐 {y.sum()} / 아님 {len(y) - y.sum()})")
    yolo = YOLO(cls.YOLO_W)
    F = cls.features(yolo, X)
    Ff = cls.features(yolo, X[:, :, ::-1].copy())

    def make():
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))

    if a.check:  # 회차 하나씩 빼고 시험 (같은 회차 장면끼리 섞이면 점수가 부풀어서)
        from sklearn.metrics import roc_auc_score
        p = np.zeros(len(y))
        for g in np.unique(grp):
            te = grp == g
            m = make().fit(np.vstack([F[~te], Ff[~te]]), np.concatenate([y[~te], y[~te]]))
            p[te] = (m.predict_proba(F[te])[:, 1] + m.predict_proba(Ff[te])[:, 1]) / 2
        print(f"회차 빼고 시험: AUC {roc_auc_score(y, p):.2f}, 정확도 {((p >= cls.CLS_THR) == y).mean():.2f} (기준 {cls.CLS_THR})")
    m = make().fit(np.vstack([F, Ff]), np.concatenate([y, y]))
    os.makedirs(os.path.dirname(cls.MODEL), exist_ok=True)
    joblib.dump(m, cls.MODEL)
    print("저장:", cls.MODEL)

    import torch
    Xs, ys = load_seq(files)
    if len(NW):
        Xs = np.concatenate([Xs, NW])
        ys = np.concatenate([ys, np.zeros(len(NW), int)])
    print(f"시간 흐름 창 {len(Xs)}개 (만짐 {ys.sum()} / 아님 {len(ys) - ys.sum()})")
    torch.save(train_seq(Xs, ys), seq.MODEL)
    print("저장:", seq.MODEL)


if __name__ == "__main__":
    main()

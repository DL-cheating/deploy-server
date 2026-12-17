"""옷 만지기 — 평가 영상(정답표 있음)으로 두 모델 학습 (12/15, jh_rules/jh_touch_ens.py 설명 참고)
  1) 관절 위치 모델 (GradientBoosting, 손목마다 19개 숫자 = jh_touch_ens.win_feat) → models/jh_touch_gbm.joblib
  2) 관절 흐름 모델 (1D-CNN, 3개) → models/jh_touch_seq9.pt
  12/15: 0라운드 정상 영상 예시(results/collect/normal_*.npz, jh_extract_normal.py 로 만듦)도 '아님'으로 같이 학습

    python jh_train_touch_video.py

필요한 것: results/eval/runs.json 에 연결된 영상의 dump (results/dump_<시각>.pkl, --dump 로 돌린 결과) + 정답표
정답 구간 안 = 만짐(1), 정답·애매 구간 앞뒤 2초 = 학습에서 뺌, 나머지 = 아님(0)
"""
import contextlib
import io
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jh_eval as E  # noqa: E402
from jh_rules import jh_touch_ens as T  # noqa: E402

KEY = "옷 만지기"
MARGIN = 2.0


def label(t, sid, tt, am):
    if any(a <= t <= b for a, b, _ in tt.get(sid, [])):
        return 1
    if any(a - MARGIN <= t <= b + MARGIN for a, b, _ in tt.get(sid, []) + am.get(sid, [])):
        return -1
    return 0


def load():
    sw_, sy = [], []
    runs = E.load_runs()
    for v, st in runs.items():
        tp, dp = E.truth_path(v), os.path.join(HERE, "results", f"dump_{st}.pkl")
        if not (os.path.exists(tp) and os.path.exists(dp)):
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            tr, am, _, _ = E.load_truth(tp)
        tt, aa = tr.get(KEY, {}), am.get(KEY, {})
        seats = {}
        for t, per, _ in pickle.load(open(dp, "rb"))["frames"]:
            for sid, p in per.items():
                seats.setdefault(sid, []).append((t, p))
        for sid, L in seats.items():
            ts = np.array([t for t, _ in L])
            for j in (9, 10):
                feats = [T.seq_feat(p, j) for _, p in L]
                last = -9
                for i, t in enumerate(ts):
                    if t - last < 0.1 - 1e-6:
                        continue
                    last = t
                    if feats[i] is None:
                        continue
                    y = label(t, sid, tt, aa)
                    if y >= 0:
                        sw_.append(T.window(ts, feats, t))
                        sy.append(y)
        print(os.path.basename(v), "읽음", flush=True)
    return np.array(sw_, np.float32), np.array(sy)


def load_normal():
    """0라운드 정상 영상에서 뽑은 '아님' 흐름 창"""
    import glob
    fs = sorted(glob.glob(os.path.join(HERE, "results", "collect", "normal_*.npz")))
    if not fs:
        print("정상 영상 예시 없음 (results/collect/normal_*.npz) — 빼고 학습")
        return np.zeros((0, len(np.arange(-T.PAST, T.FUT + 1e-6, 1 / T.HZ)), 21), np.float32)
    return np.concatenate([np.load(f)["wins"] for f in fs]).astype(np.float32)


def aug(xb):
    import torch
    xb = xb.clone()
    m = xb[:, :, 2::3] > 0
    sc = 1 + 0.08 * torch.randn(len(xb), 1, 1)
    for c in (0, 1):
        v = xb[:, :, c::3]
        xb[:, :, c::3] = torch.where(m, v * sc + 0.03 * torch.randn_like(v), v)
    return torch.roll(xb, int(np.random.randint(-1, 2)), 1)


def train_seq(X, y, nrm):
    import torch
    import torch.nn as nn
    torch.set_num_threads(6)
    X = torch.tensor(np.concatenate([X, nrm]))
    y = np.concatenate([y, np.zeros(len(nrm), int)])
    pos, neg = np.where(y == 1)[0], np.where(y[:len(y) - len(nrm)] == 0)[0]
    nid = np.arange(len(y) - len(nrm), len(y))  # 정상 영상 예시는 매번 전부 넣음
    out = []
    for sd in range(3):
        torch.manual_seed(sd)
        rng = np.random.default_rng(sd)
        net = T.build()
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-3)
        lf = nn.BCEWithLogitsLoss()
        for _ in range(25):
            idx = np.concatenate([pos, rng.choice(neg, min(len(neg), 4 * len(pos)), replace=False), nid])
            rng.shuffle(idx)
            net.train()
            for i in range(0, len(idx), 256):
                b = idx[i:i + 256]
                opt.zero_grad()
                lf(net(aug(X[b])), torch.tensor((y[b] == 1).astype(np.float32))).backward()
                opt.step()
        net.eval()
        out.append(net.state_dict())
        print(f"흐름 모델 {sd + 1}/3 끝", flush=True)
    return out


def main():
    import joblib
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    sx, sy = load()
    nrm = load_normal()
    print(f"장면 {len(sy)} (만짐 {int(sy.sum())}) + 정상 영상 예시 {len(nrm)}")
    os.makedirs(os.path.dirname(T.GBM_PATH), exist_ok=True)
    gx = T.win_feat(np.concatenate([sx, nrm]))
    gy = np.concatenate([sy, np.zeros(len(nrm), int)])
    gbm = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.1, random_state=0)
    joblib.dump(gbm.fit(gx, gy), T.GBM_PATH)
    print("저장:", T.GBM_PATH)
    torch.save(train_seq(sx, sy, nrm), T.SEQ_PATH)
    print("저장:", T.SEQ_PATH)


if __name__ == "__main__":
    main()

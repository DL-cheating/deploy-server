"""학습용 녹화(jh_collect.py)로 모은 관절 데이터로 '지금 어떤 행동인지' 맞히는 모델 학습.

    python jh_train_pose.py                       # results/collect/*.npz 전부
    python jh_train_pose.py --files a.npz b.npz

정확도: 회차 하나씩 빼고 학습 → 뺀 회차로 시험 (같은 회차 장면끼리 섞이면 점수가 부풀어서)
저장: models/jh_pose_clf.joblib  (GitHub 에 안 올라감: models/ 안은 .gitkeep 만)
"""
import argparse
import glob
import os

import os as _os
import sys

import numpy as np

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

NOSE, L_EAR, R_EAR = 0, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
CONF = 0.3
WIN = 5  # 앞뒤 장면을 같이 봄 (약 0.5~1초)
TRANS = 1.0  # 안내가 바뀐 뒤 이 시간은 손이 옮겨 가는 중이라 학습·시험에서 뺌 (초)

NAMES = {0: "평소", 1: "목", 2: "어깨", 3: "팔", 4: "상반신", 5: "배꼽 아래", 6: "책상 밑 손",
         7: "턱 괴기(아님)", 8: "머리·귀(아님)"}
# 결과에 쓰는 묶음: 옷 만지기(1~5) / 손목 책상 밑(6) / 아님(0, 7, 8)
GROUP = {0: 0, 7: 0, 8: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 2}
GROUP_NAMES = {0: "아님", 1: "옷 만지기", 2: "책상 밑 손"}


def frame_feats(k, c):
    """관절 1장면 → 몸 크기·위치와 상관없는 특징 (어깨 중심, 어깨 너비 = 1)"""
    k = k.copy()
    vis = c >= CONF
    if not (vis[L_SH] and vis[R_SH]):
        return None
    mid = (k[L_SH] + k[R_SH]) / 2
    sw = np.linalg.norm(k[L_SH] - k[R_SH]) + 1e-6
    n = (k - mid) / sw
    n[~vis] = 0.0
    f = [n.reshape(-1), vis.astype(np.float32)]
    # 손목에서 주요 부위까지 거리 (안 보이면 큰 값)
    for w in (L_WR, R_WR):
        for j in (NOSE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_HIP, R_HIP):
            d = np.linalg.norm(n[w] - n[j]) if vis[w] and vis[j] else 9.0
            f.append(np.array([d], np.float32))
        f.append(np.array([n[w][1] if vis[w] else 9.0], np.float32))  # 손목 높이 (어깨 기준)
    f.append(np.array([np.linalg.norm(n[L_WR] - n[R_WR]) if vis[L_WR] and vis[R_WR] else 9.0], np.float32))
    # 지금 규칙 방식의 판정도 특징으로 넣음 (규칙 + 학습 같이 쓰기)
    from jh_rules import jh_touch_clothes as tc
    f.append(np.array([1.0 if tc.judge({"kxy": k, "kc": c}, None) else 0.0], np.float32))
    return np.concatenate(f).astype(np.float32)


def build(d):
    kxy, kc = d["kxy"], d["kc"]
    per = [frame_feats(kxy[i], kc[i]) if not np.isnan(kxy[i, 0, 0]) else None for i in range(len(kxy))]
    dim = next((len(p) for p in per if p is not None), 0)
    X, keep = [], []
    for i in range(len(per)):
        if per[i] is None:
            continue
        lo = max(0, i - WIN)
        win = [p for p in per[lo:i + 1] if p is not None]
        mean = np.mean(win, axis=0)
        prev = per[lo] if per[lo] is not None else per[i]
        X.append(np.concatenate([per[i], mean, per[i] - prev]))
        keep.append(i)
    keep = np.array(keep, int)
    return (np.array(X, np.float32) if X else np.zeros((0, dim * 3), np.float32)), keep


def load(files):
    Xs, ys, gs = [], [], []
    for fi, f in enumerate(files):
        d = np.load(f)
        X, keep = build(d)
        lab = d["label"].astype(int).copy()
        t = d["t"]
        start = 0
        for i in range(1, len(lab) + 1):  # 같은 정답이 이어지는 구간마다 앞부분을 뺌
            if i == len(lab) or lab[i] != lab[start]:
                lab[start:i][t[start:i] - t[start] < TRANS] = -1
                start = i
        y = lab[keep]
        g = d["round"][keep] + 100 * fi  # 회차 (파일마다 다르게)
        m = y >= 0
        Xs.append(X[m]); ys.append(y[m]); gs.append(g[m])
    return np.concatenate(Xs), np.concatenate(ys).astype(int), np.concatenate(gs)


def report(y, p, names):
    labs = sorted(set(y) | set(p))
    print(f"    {'정답':<12}" + "".join(f"{names[l][:5]:>7}" for l in labs) + "   맞힌 비율")
    for a in labs:
        row = [int(((y == a) & (p == b)).sum()) for b in labs]
        tot = max(1, int((y == a).sum()))
        print(f"    {names[a]:<12}" + "".join(f"{v:>7}" for v in row) + f"   {row[labs.index(a)] / tot:>6.0%}")
    print(f"    전체 정확도 {np.mean(y == p):.0%}  ({len(y)}장면)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*")
    args = ap.parse_args()
    files = args.files or sorted(glob.glob("results/collect/collect_*.npz"))
    if not files:
        print("학습할 녹화가 없어요. 먼저 python jh_collect.py 로 녹화하세요.")
        return
    from sklearn.ensemble import HistGradientBoostingClassifier

    X, y, g = load(files)
    yg = np.vectorize(GROUP.get)(y)
    print(f"파일 {len(files)}개, 장면 {len(y)}개, 회차 {len(set(g))}개")
    for l in sorted(set(y)):
        print(f"  {NAMES[l]:<12} {int((y == l).sum())}장면")

    rounds = sorted(set(g))
    if len(rounds) >= 2:
        pf, pg = np.zeros_like(y), np.zeros_like(y)
        for r in rounds:
            tr, te = g != r, g == r
            pf[te] = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X[tr], y[tr]).predict(X[te])
            pg[te] = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X[tr], yg[tr]).predict(X[te])
        print("\n[회차 하나씩 빼고 시험] 세부 행동")
        report(y, pf, NAMES)
        print("\n[회차 하나씩 빼고 시험] 결과용 묶음 (아님 / 옷 만지기 / 책상 밑 손)")
        report(yg, pg, GROUP_NAMES)
    else:
        print("회차가 1개라 정확도는 못 재요 (2회차 이상 필요)")

    import joblib
    os.makedirs("models", exist_ok=True)
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X, yg)
    joblib.dump({"clf": clf, "group_names": GROUP_NAMES, "win": WIN}, "models/jh_pose_clf.joblib")
    print("\n저장: models/jh_pose_clf.joblib")


if __name__ == "__main__":
    main()

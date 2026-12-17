"""
몸 기울기 2단계 검증 1D CNN 학습·비교 → cj-inclination/cj-model/models/tilt_verifier.pt (--save 일 때만)

  1) 답지가 있는 영상(run_eval.VIDEOS 중 tilt 채점 영상)에서 규칙(TiltDetector)을 돌려 행동 후보 수집
     후보마다 앞뒤 1초 포함 시계열 창 (T=32칸 × 특징 9개, tilt_verifier.py 참고)
  2) 라벨 = 답지의 tilt 또는 cheat(다른 팀원 부정행위, 기울기로 잡혀도 정답 인정)와 겹치면 1
  3) 사람 하나씩 빼고 학습 → 빠진 사람으로 채점: 규칙만 / LightGBM(구간 통계) / 1D CNN 비교
     사람 구분: 답지 파일에 '# 사람: D01=가, D02=나' 줄이 있으면 사람 이름, 없으면 영상|자리
       (같은 사람이 여러 영상에 나오면 이름을 같게 써야 학습·채점에 섞이지 않음)
  4) --save: 전체로 최종 학습해 저장 (저장하면 predict.py 가 자동으로 사용)

    python cj-eval/train_tilt_cnn.py                 # 비교만 (저장 안 함)
    python cj-eval/train_tilt_cnn.py --save --th 0.5 # 비교 후 저장

※ 데이터가 적으면(행동 수십 개) 1D CNN 은 과적합 → 비교표에서 규칙만보다 나을 때만 --save
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import run_eval as R

sys.path.insert(0, str(R.ROOT / "cj-inclination" / "cj-model"))
import tilt_verifier as V   # noqa: E402

OK_KINDS = ("tilt", "cheat")


def collect():
    """[(영상, 자리, start, end, label, 창(T,F), 지속시간, 라벨, 그룹)] + 영상별 전체 이벤트"""
    rows, events = [], {}
    for name, video, ans, feats, stride in R.VIDEOS:
        if "tilt" not in feats or not Path(video).exists():
            continue
        answers = R.load_answers(R.EVAL / "answers" / ans)
        data = R.load_data(name, video, stride, ans)
        dets, evs = {}, []

        def take(sid, d, ended):
            for e in ended:
                ev = (sid, e["start_t"], e["end_t"], e["label"])
                evs.append(ev)
                w = V.make_window(d.hist, e["start_t"], e["end_t"])
                m = [g for g in answers.get(sid, []) if R.overlap(e["start_t"], e["end_t"], g[0], g[1])]
                y = int(any(g[2] in OK_KINDS for g in m))
                rows.append((name, ev, w, y, R.group_of(name, ans, sid)))

        for i, t, frame_rows in data["frames"]:
            for sid, pid, box, kp, cf in frame_rows:
                if sid is None:
                    continue
                if sid not in dets:
                    dets[sid] = R.tilt_detector()
                    dets[sid].keep_hist = True
                take(sid, dets[sid], dets[sid].update(kp, cf, t)["ended"])
        for sid, d in dets.items():
            take(sid, d, d.close_open())
        events[name] = evs
        print(f"[수집] {name}: 후보 {len(evs)}개", flush=True)
    return rows, events


def stats(w, dur):
    """LightGBM 용 구간 요약: 특징별 평균·최소·최대·(끝-처음) + 지속시간"""
    return np.concatenate([w.mean(0), w.min(0), w.max(0), w[-1] - w[0], [np.log1p(dur)]])


def train_cnn(X, D, y, seeds=5, epochs=60, ch=16, mu=None, sd=None):
    import torch
    import torch.nn as nn
    torch.set_num_threads(4)
    Xn = (X - mu) / sd
    # 좌우 반전 증강: 왼쪽 기울기 ↔ 오른쪽 기울기 (방향 특징 부호 반전)
    Xa = np.concatenate([Xn, Xn * V.MIRROR_SIGN]); Da = np.concatenate([D, D]); ya = np.concatenate([y, y])
    Xt = torch.tensor(Xa.transpose(0, 2, 1), dtype=torch.float32)
    Dt, yt = torch.tensor(Da, dtype=torch.float32), torch.tensor(ya, dtype=torch.float32)
    pos = max(1.0, float(ya.sum()))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(ya) - pos) / pos))
    nets = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        net = V.build_net(ch=ch)
        opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
        for _ in range(epochs):
            net.train()
            for b in torch.randperm(len(yt)).split(32):
                xb = Xt[b] + 0.05 * torch.randn_like(Xt[b])                       # 작은 잡음
                xb = torch.roll(xb, int(torch.randint(-2, 3, (1,))), dims=2)       # 시간 위치 흔들기
                loss = lossf(net(xb, Dt[b] * float(torch.empty(1).uniform_(0.8, 1.25))), yt[b])
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        nets.append(net)
    return nets


def predict_cnn(nets, X, D, mu, sd):
    import torch
    x = torch.tensor(((X - mu) / sd).transpose(0, 2, 1), dtype=torch.float32)
    d = torch.tensor(D, dtype=torch.float32)
    with torch.no_grad():
        return np.mean([torch.sigmoid(n(x, d)).numpy() for n in nets], 0)


def norm_stats(X):
    return X.reshape(-1, X.shape[2]).mean(0), X.reshape(-1, X.shape[2]).std(0) + 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true", help="비교 후 전체 데이터로 학습해 모델 저장 (predict.py 가 사용)")
    ap.add_argument("--th", type=float, default=0.5, help="저장할 검증 기준")
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    rows, events = collect()
    answers = {n: R.load_answers(R.EVAL / "answers" / a) for n, _, a, _, _ in R.VIDEOS}
    has = [k for k, r in enumerate(rows) if r[2] is not None]
    X = np.stack([rows[k][2][0] for k in has]); D = np.array([rows[k][2][1] for k in has], np.float32)
    y = np.array([rows[k][3] for k in has]); grp = np.array([rows[k][4] for k in has])
    print(f"후보 {len(rows)}개 (정답 {sum(r[3] for r in rows)}), 창 만든 후보 {len(has)}개, 사람(그룹) {len(set(grp))}명")

    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    S = np.stack([stats(X[i], D[i]) for i in range(len(X))])
    p_lgb, p_cnn = np.full(len(rows), 1.0), np.full(len(rows), 1.0)   # 창을 못 만든 후보는 통과(1.0)
    for g in sorted(set(grp)):
        te, tr = grp == g, grp != g
        if len(set(y[tr])) < 2:
            continue
        lgb = LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=4, min_child_samples=5,
                             colsample_bytree=0.6, verbose=-1, random_state=0).fit(S[tr], y[tr])
        mu, sd = norm_stats(X[tr])
        nets = train_cnn(X[tr], D[tr], y[tr], epochs=args.epochs, mu=mu, sd=sd)
        idx = np.array(has)[te]
        p_lgb[idx] = lgb.predict_proba(S[te])[:, 1]
        p_cnn[idx] = predict_cnn(nets, X[te], D[te], mu, sd)
        print(f"  [{g}] 완료", flush=True)

    yy = [r[3] for r in rows]
    print("\n[사람 하나씩 빼고 채점]  기울기 = 답지 tilt + cheat")
    print(f"  {'방식':18s} {'AUC':>5s}  {'기준':>4s}  재현율        정밀도")
    for tag, p in (("규칙만", None), ("LightGBM(통계)", p_lgb), ("1D CNN", p_cnn)):
        auc = f"{roc_auc_score(yy, p):.3f}" if p is not None else "  -  "
        for th in ((0.0,) if p is None else (0.4, 0.5, 0.6)):
            tot = dict(gt=0, hit=0, ev=0, tp=0)
            for name in events:
                kept = [r[1] for k, r in enumerate(rows) if r[0] == name and (p is None or p[k] >= th)]
                r, _ = R.score(kept, answers[name], "tilt")
                for kk in tot:
                    tot[kk] += r[kk]
            print(f"  {tag:18s} {auc:>5s}  {th:4.1f}  {tot['hit']:3d}/{tot['gt']:<3d} {R.pct(tot['hit'], tot['gt'])}  "
                  f"{tot['tp']:3d}/{tot['ev']:<3d} {R.pct(tot['tp'], tot['ev'])}")

    if args.save:
        mu, sd = norm_stats(X)
        nets = train_cnn(X, D, y, epochs=args.epochs, mu=mu, sd=sd)
        import torch
        V.MODEL_DIR.mkdir(exist_ok=True)
        torch.save({"states": [n.state_dict() for n in nets], "mu": mu, "sd": sd, "threshold": args.th,
                    "features": V.SEQ_FEATURES, "T": V.T_LEN, "ch": 16, "n_events": len(has),
                    "videos": list(events)}, V.VERIFIER_PATH)
        print(f"\n저장: {V.VERIFIER_PATH} (기준 {args.th})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

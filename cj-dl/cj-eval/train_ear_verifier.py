"""
귀 만지기 2단계 검증 모델 학습 → cj-ear/cj-model/models/ear_verifier.pkl

  1) 답지가 있는 영상(run_eval.VIDEOS)에서 1단계 규칙을 돌려 후보 프레임마다 특징 수집
     (좌표 특징 + 귀 주변 이미지 벡터) → cache/verifier_frames.pkl
  2) 라벨 = 그 프레임이 속한 행동(이벤트)이 답지의 귀 만지기와 겹치면 1, 아니면 0
  3) 정직한 점수: 학생 한 명씩 빼고 학습 → 빠진 학생으로 채점 (학습에 쓴 영상으로 채점하면 점수가 부풀려짐)
  4) 전체로 최종 학습 후 저장

    python cj-eval/train_ear_verifier.py              # 캐시 있으면 재사용
    python cj-eval/train_ear_verifier.py --recollect  # 영상·규칙이 바뀌었을 때
    python cj-eval/train_ear_verifier.py --th 0.4     # 저장할 검증 기준

새 영상에 답지를 달아 run_eval.VIDEOS 에 넣고 --recollect 로 다시 학습하면 모델이 좋아짐 (지금은 이벤트 76개뿐)
"""
import argparse
import pickle
import sys

import cv2
import numpy as np

import run_eval as R
import ear_detector as ED
import verifier as V

CACHE = R.EVAL / "cache" / ("verifier_frames.pkl" if R.FINGER_CONF == 0.3 else f"verifier_frames_c{str(R.FINGER_CONF).replace('.', '')}.pkl")
NPC = 16


def collect():
    """영상별로 1단계(규칙)만 돌리며 후보 프레임 특징·이벤트 수집"""
    recs, events, cur = [], {}, {}
    emb = V.Embedder()
    orig_rule = ED.rule_score

    def rule(kp, conf, side, th=0.4, fingers=None):
        sc, d, dbg = orig_rule(kp, conf, side, th, fingers)
        if sc is not None and sc >= ED.EarDetector.VERIFY_MIN:
            f = V.frame_features(kp, conf, side, sc, dbg, th)
            c = V.ear_crop(cur["frame"], kp, conf, side, th) if f is not None else None
            if c is not None:
                cur["batch"].append((cur["name"], cur["map"].get(id(kp)), side, cur["t"], f, c))
        return sc, d, dbg

    orig_update = ED.EarDetector.update

    def update(self, frame, t, people):
        cur.update(frame=frame, t=t, map={id(kp): pid for pid, kp, conf in people}, batch=[])
        out = orig_update(self, frame, t, people)
        if cur["batch"]:
            for r, e in zip(cur["batch"], emb([b[5] for b in cur["batch"]])):
                recs.append(r[:5] + (e,))
        return out

    ED.rule_score, ED.EarDetector.update = rule, update
    try:
        for name, video, ans, feats, stride in R.VIDEOS:
            if "ear" not in feats:
                continue
            cur["name"] = name
            print(f"[수집] {name}", flush=True)
            events[name] = R.run_ear(name, video, R.load_data(name, video, stride, ans))
    finally:
        ED.rule_score, ED.EarDetector.update = orig_rule, orig_update
    return recs, events


def event_table(recs, events, answers):
    """[(영상, 이벤트, 라벨, 프레임 번호들, 그룹=사람 이름 또는 영상|자리)]"""
    ans_of = {n: a for n, _, a, _, _ in R.VIDEOS}
    E = []
    for name, evs in events.items():
        for ev in evs:
            sid, s, e, lab = ev
            m = [g for g in answers[name].get(sid, []) if R.overlap(s, e, g[0], g[1])]
            k = [i for i, r in enumerate(recs)
                 if r[0] == name and r[1] == sid and r[2] == lab and s - 0.05 <= r[3] <= e + 0.05]
            E.append((name, ev, int(any(g[2] == "ear" for g in m)), k, R.group_of(name, ans_of[name], sid)))
    return E


def make_model():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=6, min_child_samples=20,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=0)


def fit(G, EMB, y, w):
    from sklearn.decomposition import PCA
    pca = PCA(NPC, random_state=0).fit(EMB)
    m = make_model().fit(np.hstack([G, pca.transform(EMB)]), y, sample_weight=w)
    return pca, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recollect", action="store_true", help="특징을 다시 수집 (영상·규칙이 바뀌었을 때)")
    ap.add_argument("--th", type=float, default=0.15, help="저장할 검증 기준 (12/15 손가락 확신도 0.2 기준: 0.15 = 재현율 86% 유지, 0.25부터 급락)")
    args = ap.parse_args()
    want = sorted(n for n, _, _, f, _ in R.VIDEOS if "ear" in f)
    recs = events = None
    if CACHE.exists() and not args.recollect:
        recs, events = pickle.load(open(CACHE, "rb"))
        if sorted(events) != want:                     # 영상 목록이 바뀜 → 다시 수집
            print(f"[수집] 영상 목록이 바뀌어 다시 수집합니다: {want}")
            recs = events = None
    if recs is None:
        recs, events = collect()
        CACHE.parent.mkdir(exist_ok=True)
        pickle.dump((recs, events), open(CACHE, "wb"))
    answers = {name: R.load_answers(R.EVAL / "answers" / ans) for name, _, ans, _, _ in R.VIDEOS}
    stride = {name: s for name, _, _, _, s in R.VIDEOS}
    E = event_table(recs, events, answers)
    G = np.vstack([r[4] for r in recs]).astype(np.float32)
    EMB = np.vstack([r[5] for r in recs]).astype(np.float32)
    fi = {i: j for j, x in enumerate(E) for i in x[3]}
    idx = np.array(sorted(fi))
    y = np.array([E[fi[i]][2] for i in idx])
    grp = np.array([E[fi[i]][4] for i in idx])
    # 영상마다 프레임 간격이 달라(5인 영상은 3프레임마다) 가중치로 맞추고, 긴 행동 하나가 학습을 독점하지 않게
    w = np.array([stride[recs[i][0]] / 3 / max(1, len(E[fi[i]][3])) ** 0.5 for i in idx])
    print(f"후보 이벤트 {len(E)}개 (진짜 귀 만지기 {sum(x[2] for x in E)}), 프레임 {len(idx)}개, 사람(그룹) {len(set(grp))}명")

    # 정직한 점수: 학생 한 명씩 빼고 학습
    oof = np.full(len(recs), np.nan)
    for g in sorted(set(grp)):
        te, tr = grp == g, grp != g
        pca, m = fit(G[idx[tr]], EMB[idx[tr]], y[tr], w[tr])
        oof[idx[te]] = m.predict_proba(np.hstack([G[idx[te]], pca.transform(EMB[idx[te]])]))[:, 1]
    probs = [float(np.mean(oof[x[3]])) if x[3] else 1.0 for x in E]
    print("\n[학생 하나씩 빼고 검증한 점수]  (기준 0 = 검증 없음)")
    for th in (0.0, 0.1, 0.15, 0.2, 0.25, 0.3):
        tot = dict(gt=0, hit=0, ev=0, tp=0)
        row = []
        for name in events:
            evs = [x[1] for j, x in enumerate(E) if x[0] == name and probs[j] >= th]
            r, _ = R.score(evs, answers[name], "ear")
            for k in tot:
                tot[k] += r[k]
            row.append(f"{name} {R.pct(r['hit'], r['gt'])}/{R.pct(r['tp'], r['ev'])}")
        print(f"  기준 {th:.2f}: 재현율 {tot['hit']}/{tot['gt']} {R.pct(tot['hit'], tot['gt'])}  "
              f"정밀도 {tot['tp']}/{tot['ev']} {R.pct(tot['tp'], tot['ev'])}   ({' · '.join(row)})")

    pca, m = fit(G[idx], EMB[idx], y, w)
    out = V.VERIFIER_PATH
    import joblib
    joblib.dump({"model": m, "pca": pca, "features": V.FEATURES, "threshold": args.th,
                 "n_events": len(E), "videos": list(events)}, out)
    print(f"\n저장: {out}  (기준 {args.th})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

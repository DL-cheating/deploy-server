"""
귀 만지기 2단계 검증: 딥러닝(MLP, 좌표 갈래 + 이미지 갈래 결합) vs LightGBM 비교
  - 입력은 같음: 손 좌표 특징(verifier.FEATURES) + 귀 주변 이미지 512차원(YOLO11s-pose 백본) → PCA
  - 학생 하나씩 빼고 학습 → 빠진 학생으로 이벤트 단위 채점 (train_ear_verifier.py 와 같은 방식)
  - 먼저 train_ear_verifier.py 를 한 번 돌려 cache/verifier_frames.pkl 이 있어야 함

    python cj-eval/compare_ear_mlp.py

12/14 결과 (이벤트 76개): LightGBM AUC 0.78 > 작은 MLP 0.62~0.66 > 큰 MLP 0.48~0.57 → 데이터가 적어 LightGBM 유지
새 영상 답지가 쌓이면 다시 돌려 비교
"""
import sys, pickle, numpy as np, torch, torch.nn as nn
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import run_eval as R, train_ear_verifier as T
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
torch.set_num_threads(4)
recs, events = pickle.load(open(T.CACHE, "rb"))
answers = {n: R.load_answers(R.EVAL / "answers" / a) for n, _, a, _, _ in R.VIDEOS}
stride = {n: s for n, _, _, _, s in R.VIDEOS}
E = T.event_table(recs, events, answers)
G = np.vstack([r[4] for r in recs]).astype(np.float32); EMB = np.vstack([r[5] for r in recs]).astype(np.float32)
fi = {i: j for j, x in enumerate(E) for i in x[3]}
idx = np.array(sorted(fi)); y = np.array([E[fi[i]][2] for i in idx]); grp = np.array([E[fi[i]][4] for i in idx])
w = np.array([stride[recs[i][0]] / 3 / max(1, len(E[fi[i]][3])) ** 0.5 for i in idx])

class Net(nn.Module):
    """두 갈래: 좌표 MLP + 이미지 MLP → 결합 → 귀 만지기 확률"""
    def __init__(self, dg, de, h=16, p=0.5):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(dg, h), nn.ReLU(), nn.Dropout(p))
        self.e = nn.Sequential(nn.Dropout(0.2), nn.Linear(de, h), nn.ReLU(), nn.Dropout(p))
        self.head = nn.Sequential(nn.Linear(2 * h, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, g, e):
        return self.head(torch.cat([self.g(g), self.e(e)], 1)).squeeze(1)

def prep_fit(Gtr, Etr, npc):
    med = np.nanmedian(Gtr, 0); med = np.where(np.isnan(med), 0, med)
    def g(X):
        miss = np.isnan(X).astype(np.float32)
        X = np.where(np.isnan(X), med, X)
        return np.hstack([X, miss[:, mcols]])
    mcols = np.where(np.isnan(Gtr).any(0))[0]
    gm = g(Gtr); mu, sd = gm.mean(0), gm.std(0) + 1e-6
    pca = PCA(npc, random_state=0).fit(Etr) if npc else None
    em = pca.transform(Etr) if pca else Etr
    emu, esd = em.mean(0), em.std(0) + 1e-6
    def tf(Gx, Ex):
        e = pca.transform(Ex) if pca else Ex
        return (g(Gx) - mu) / sd, (e - emu) / esd
    return tf

def train_mlp(gtr, etr, ytr, wtr, seed, epochs=150, wd=1e-3):
    torch.manual_seed(seed)
    net = Net(gtr.shape[1], etr.shape[1]); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=wd)
    G_, E_, Y_, W_ = map(lambda a: torch.tensor(a, dtype=torch.float32), (gtr, etr, ytr, wtr / wtr.mean()))
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Y_))
        for b in perm.split(128):
            gb = G_[b] + 0.05 * torch.randn_like(G_[b])          # 좌표에 작은 잡음 (증강)
            loss = (lossf(net(gb, E_[b]), Y_[b]) * W_[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net

def evaluate(tag, probs):
    print(f"[{tag}] 이벤트 AUC {roc_auc_score([x[2] for x in E], probs):.3f}")
    for th in (0.4, 0.5, 0.6):
        tot = dict(gt=0, hit=0, ev=0, tp=0)
        for name in events:
            r, _ = R.score([x[1] for j, x in enumerate(E) if x[0] == name and probs[j] >= th], answers[name], "ear")
            for k in tot: tot[k] += r[k]
        print(f"   기준 {th}: 재현 {tot['hit']}/{tot['gt']} ({tot['hit']/tot['gt']:.0%}) 정밀 {tot['tp']}/{tot['ev']} ({tot['tp']/tot['ev']:.0%})", flush=True)

groups = sorted(set(grp))
# LightGBM 기준선
oof = np.full(len(recs), np.nan)
for g in groups:
    tr, te = grp != g, grp == g
    pca, m = T.fit(G[idx[tr]], EMB[idx[tr]], y[tr], w[tr])
    oof[idx[te]] = m.predict_proba(np.hstack([G[idx[te]], pca.transform(EMB[idx[te]])]))[:, 1]
evaluate("LightGBM (현재)", [float(np.mean(oof[x[3]])) for x in E])
for tag, npc, ep, wd in (("작은MLP PCA8 20ep", 8, 20, 5e-2), ("작은MLP PCA16 40ep", 16, 40, 5e-2), ("작은MLP PCA16 10ep", 16, 10, 1e-1)):
    oof = np.full(len(recs), np.nan)
    for g in groups:
        tr, te = grp != g, grp == g
        tf = prep_fit(G[idx[tr]], EMB[idx[tr]], npc)
        gtr, etr = tf(G[idx[tr]], EMB[idx[tr]]); gte, ete = tf(G[idx[te]], EMB[idx[te]])
        ps = []
        for seed in range(5):                                          # 5개 앙상블 (데이터가 적어 결과가 흔들리지 않게)
            net = train_mlp(gtr, etr, y[tr].astype(np.float32), w[tr], seed, ep, wd)
            with torch.no_grad():
                ps.append(torch.sigmoid(net(torch.tensor(gte, dtype=torch.float32), torch.tensor(ete, dtype=torch.float32))).numpy())
        oof[idx[te]] = np.mean(ps, 0)
    evaluate(tag, [float(np.mean(oof[x[3]])) for x in E])

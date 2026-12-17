"""v3 사후 분석 (추가 학습 없음): 판정 기준(EXP 03) · 앙상블(EXP 05) · 연속 프레임(EXP 06) · 독립 평가셋 최종 평가.

    ../.venv/bin/python src/evaluation/eval_v3.py ref R_N16 models/v2/N16_convnext_ft_s5_crop224_r4   # 기존(v2) 모델을 v3 비교 틀에 올림
    ../.venv/bin/python src/evaluation/eval_v3.py infer models/v3/E00_c_base_s42 seq                  # 캐시 세트(seq/ext/indep) logits 저장
    ../.venv/bin/python src/evaluation/eval_v3.py indep <dir> ...                                     # 선정 고정(SELECTION.json) 이후에만 실행됨

각 모델 폴더(models/v3/<name>/)에 <set>_logits.npy / <set>_labels.npy 를 둔다. 분석 함수는 analyze_v3.py 에서 사용.
"""
import csv
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
os.chdir(ROOT)
from common_v3 import ALL_CLASSES, WARN, Member, apply_bias, decide, softmax_np  # noqa: E402

V3 = "models/v3"
CACHE = "sj-data/v3_cache"


def read_index(name):
    with open(R(f"{CACHE}/{name}_index.csv"), encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def infer(d, name, ckpt=None):
    out = f"{d}/{name}_logits.npy"
    if os.path.exists(R(out)):
        return np.load(R(out))
    if name == "indep":
        assert os.path.exists(R(f"{V3}/SELECTION.json")), "독립 평가셋은 선정을 고정(SELECTION.json)한 뒤에만 평가한다"
    m = Member(ckpt or f"{d}/best.pt")
    rows = read_index(name)
    lg = []
    for i in range(0, len(rows), 32):
        pairs = []
        for r in rows[i:i + 32]:
            box = (int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"]), 1) if r.get("x0") not in ("", None) else None
            pairs.append((Image.open(R(r["path"])).convert("RGB"), box))
        lg.append(m.logits(pairs))
    lg = np.concatenate(lg)
    np.save(R(out), lg)
    return lg


def ref(name, v2dir):
    d = f"{V3}/{name}"
    os.makedirs(R(d), exist_ok=True)
    for t in ("val_new", "test_new", "val_old", "test_old"):
        for s in ("logits", "labels"):
            shutil.copy(R(f"{v2dir}/{t}_{s}.npy"), R(f"{d}/{t}_{s}.npy"))
    ck = f"{v2dir}/best.pt"
    with open(R(f"{d}/ref.json"), "w") as fp:
        json.dump(dict(checkpoint=ck, note="기존 v2 모델. val/test logits 는 v2 폴더에서 복사, ext/seq 는 같은 가중치로 새로 계산."), fp, ensure_ascii=False)
    for s in ("ext", "seq"):
        infer(d, s, ck)
    print("ref", name, "ok")


# ----------------------------------------------------------------------------- 공통 로더 / 지표
def load_set(d, name):
    """→ (logits, y). dev_new = val_new + test_new."""
    if name == "dev_new":
        a, b = load_set(d, "val_new"), load_set(d, "test_new")
        return np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])
    lg = np.load(R(f"{d}/{name}_logits.npy"))
    if name in ("seq", "indep"):
        y = np.array([ALL_CLASSES.index(r["label"]) for r in read_index(name)])
    elif name == "ext":
        y = np.array([int(r["y"]) for r in read_index(name)])
    else:
        y = np.load(R(f"{d}/{name}_labels.npy"))
    return lg, y


def metrics(y, pred):
    """5개 클래스 지표 (pred = 클래스 인덱스)."""
    K = len(ALL_CLASSES)
    cm = np.zeros((K, K), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    per, f1s, recs = {}, [], []
    for k, c in enumerate(ALL_CLASSES):
        tp, fp, fn = cm[k, k], cm[:, k].sum() - cm[k, k], cm[k].sum() - cm[k, k]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        per[c] = dict(precision=float(p), recall=float(r), f1=float(f), support=int(cm[k].sum()))
        if cm[k].sum():
            f1s.append(f)
            recs.append(r)
    nm = y == 0
    return dict(n=int(len(y)), accuracy=float((pred == y).mean()), macro_f1=float(np.mean(f1s)), macro_recall=float(np.mean(recs)),
                fpr=float((pred[nm] != 0).mean()) if nm.any() else None, fnr=float((pred[~nm] == 0).mean()) if (~nm).any() else None,
                per_class=per, confusion_matrix=cm.tolist())


def tune_thresholds(p, y, max_fpr=0.15, bias=0.0, rounds=3):
    """사전 규칙 4: 클래스별 임계값 좌표 탐색 (0.05 간격). 정상 오탐률 ≤ max_fpr 인 점 중 macro-F1 최대, 없으면 오탐률 최소."""
    grid = [round(0.05 * i, 2) for i in range(1, 20)]
    thr = {c: 0.5 for c in WARN}

    def score(t):
        m = metrics(y, decide(p, "threshold", bias, t))
        return (m["fpr"] <= max_fpr + 1e-9, m["macro_f1"] if m["fpr"] <= max_fpr + 1e-9 else -m["fpr"]), m
    best = score(thr)[0]
    for _ in range(rounds):
        for c in WARN:
            for g in grid:
                t = dict(thr, **{c: g})
                s = score(t)[0]
                if s > best:
                    best, thr = s, t
    return thr, score(thr)[1]


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ref":
        ref(sys.argv[2], sys.argv[3])
    elif cmd == "infer":
        print(sys.argv[2], sys.argv[3], infer(sys.argv[2], sys.argv[3]).shape)
    elif cmd == "indep":
        for d in sys.argv[2:]:
            ck = json.load(open(R(f"{d}/ref.json")))["checkpoint"] if os.path.exists(R(f"{d}/ref.json")) else None
            print(d, infer(d, "indep", ck).shape)

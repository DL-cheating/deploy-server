"""저장된 결과 파일만 읽어 experiments/experiments.csv (전체 실험 통합표) 와 reports/figures/*.svg 를 만든다. 추가 학습 · 추론 없음.

    ../.venv/bin/python src/evaluation/build_summary.py
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402

KO = dict(normal="정상", note="쪽지", passing="건네기", looking_around="두리번", phone_use="휴대폰")
NEW = json.load(open(R("models/v3/evr34v7_eval/results.json"), encoding="utf-8"))   # 3 · 4라운드 (새 인물 5명)
EXP = dict(N16="final_v2")
for tag, c, v in (("E02b", "E02b_c_384", "E02b_v_384"), ("E08", "E08_c_384_all", "E08_v_384_all"), ("E10", "E10_c_384_ext2", "E10_v_384_ext2"),
                  ("E11", "E11_c_384_t1note", "E11_v_384_t1note"), ("E12", "E12_c_384_t1v5", "E12_v_384_t1v5")):
    EXP.update({c: f"{tag} c.", v: f"{tag} v."})
STATUS = {"s5_convnext_t": "final 계보 (초기 가중치)", "s5_vit_s": "final 계보 (초기 가중치)", "E08_c_384_all": "최종 모델 final_v4 구성", "E08_v_384_all": "최종 모델 final_v4 구성",
          "E02b_c_384": "이전 선정 final_v3 구성", "E02b_v_384": "이전 선정 final_v3 구성", "N16_convnext_ft_s5_crop224_r4": "이전 선정 final_v2"}
STATUS.update({f"s{k}_{t}": "final 계보 (초기 가중치)" for k, t in [(1, "A6_convnext_t"), (1, "A7_vit_s")] + [(k, t) for k in (2, 3, 4) for t in ("convnext_t", "vit_s")]})


def rd(p):
    with open(R(p), encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def new(key):
    a = NEW.get(key, {}).get("all")
    return dict(new_person_detect=round(1 - a["fnr"], 4), new_person_fpr=round(a["fpr"], 4)) if a else {}


rows = []
for r in rd("models/experiments.csv"):
    rows.append(dict(phase="stages", exp=r["exp"], model=r["model"], img=r["img"], init_from=r["init_from"], train_data=f"기본 이미지 ({r['classes']})", epochs=r["epochs"],
                     seed=r["seed"], val_set="val_old", val_macro_f1=r["val_macro_f1"], val_fpr=r["val_fpr"], val_fnr=r["val_fnr"]))
for r in rd("models/v2/experiments_v2.csv"):
    rows.append(dict(phase="v2", exp=r["exp"], model=r["model"], img=r["img"], init_from=r["init_from"], train_data=f"{r['data']} (신규 x{r['new_repeat']}, crop={r['crop']})",
                     epochs=r["epochs"], seed=r["seed"], val_set="val_new", val_macro_f1=r["vn_macro_f1"], val_fpr=r["vn_fpr"], val_fnr=r["vn_fnr"]))
for r in rd("models/v3/experiments_v3.csv"):
    if r["exp"].startswith("REPRO"):
        continue
    a = json.load(open(R(f"models/v3/{r['exp']}/metrics.json"), encoding="utf-8"))["args"]
    d = "old+new x4" + (f" + 5인 교실 {a['indep_train']}" if a.get("indep_train") else "") + (f" + {a.get('t1_index') or 't1'}[{a['t1_train']}]" if a.get("t1_train") else "") \
        + (f" + {a['more_index']}" if a.get("more_index") else "") + (f" - {a['drop_train_labels']}" if a.get("drop_train_labels") else "")
    rows.append(dict(phase="v4" if r["exp"] >= "E08" else "v3", exp=r["exp"], model=r["model"], img=r["img"], init_from=a["init_from"], train_data=d, epochs=r["epochs"],
                     seed=r["seed"], val_set="dev_new", val_macro_f1=r["dev_f1"], val_fpr=r["dev_fpr"], val_fnr=r["dev_fnr"]))
for r in rows:
    r.update(new(EXP.get(r["exp"]) or ("final_v2" if r["exp"].startswith("N16") else "")), status=STATUS.get(r["exp"], "비교 실험"))
for k, c, v in (("final_v3", "E02b_c_384", "E02b_v_384"), ("final_v4", "E08_c_384_all", "E08_v_384_all")):
    rows.append(dict(phase="ensemble", exp=k, model="convnext_tiny + vit_small", img=384, init_from=f"{c} + {v}", train_data="구성 모델과 같음", val_set="-",
                     status="최종 모델 (목표 미달)" if k == "final_v4" else "이전 선정", **new(k)))
F = ["phase", "exp", "status", "model", "img", "init_from", "train_data", "epochs", "seed", "val_set", "val_macro_f1", "val_fpr", "val_fnr", "new_person_detect", "new_person_fpr"]
with open(os.path.join(ROOT, "experiments", "experiments.csv"), "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, F)
    w.writeheader()
    w.writerows(rows)
print("experiments.csv", len(rows))

# ---------------------------------------------------------------- 그래프
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": ["AppleGothic", "Malgun Gothic", "NanumGothic", "sans-serif"], "axes.unicode_minus": False, "font.size": 11, "text.color": "#191919",
                     "axes.labelcolor": "#666666", "xtick.color": "#191919", "ytick.color": "#666666", "svg.hashsalt": "sj", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#cccccc"})
out = os.path.join(ROOT, "reports", "figures")
os.makedirs(out, exist_ok=True)


def bars(ax, x, v, w, color, label=None):
    b = ax.bar(x, v, w, color=color, label=label, zorder=2)
    for q, t in zip(b, v):
        ax.text(q.get_x() + q.get_width() / 2, t + 1.2, f"{t:.0f}%", ha="center", fontsize=10)


def finish(ax, title, name):
    ax.set_title(title, loc="left", fontsize=13, pad=26)
    ax.set_ylim(0, 100)
    ax.set_ylabel("크롭 이미지 비율 (%)")
    ax.grid(axis="y", color="#ececec", zorder=0)
    ax.tick_params(length=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out, name), metadata={"Date": None})
    plt.close()


K = ["final_v2", "final_v3", "final_v4", "E10", "E11", "E12"]
fig, ax = plt.subplots(figsize=(9, 4.6))
bars(ax, [i - 0.2 for i in range(len(K))], [100 * (1 - NEW[k]["all"]["fnr"]) for k in K], 0.37, "#257de0", "부정행동에 경고 (높을수록 좋음)")
bars(ax, [i + 0.2 for i in range(len(K))], [100 * NEW[k]["all"]["fpr"] for k in K], 0.37, "#f47230", "정상에 경고 = 오탐 (낮을수록 좋음)")
ax.set_xticks(range(len(K)), K)
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.98), ncol=2, fontsize=10)
finish(ax, "새 인물 5명 (3 · 4라운드, 1,353장)", "new_person_detect_vs_false_alarm.svg")

a = NEW["final_v4"]["all"]
n = [sum(r) for r in a["confusion"]]
fig, ax = plt.subplots(figsize=(8, 4.4))
bars(ax, range(5), [100 * x for x in a["recall"][:5]], 0.55, "#257de0")
ax.axhline(85, color="#666666", lw=1, ls="--", zorder=1)
ax.text(4.45, 86.5, "목표 최소 85% (5종 평균)", ha="right", fontsize=10, color="#666666")
ax.set_xticks(range(5), [f"{KO[c]}\n(n={n[i]})" for i, c in enumerate(KO)])
finish(ax, "final_v4 행동별 재현율, 새 인물 5명 (3 · 4라운드)", "final_v4_recall_by_class.svg")
print("figures", os.listdir(out))

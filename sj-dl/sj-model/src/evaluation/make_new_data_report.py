"""신규 이미지 데이터셋 실험(v2) HTML 보고서 생성.

모든 수치는 models/v2/ 아래 저장된 결과 파일(metrics.json, eval.json, *_logits.npy, ensemble.json,
operating_point.json, final_eval/*)에서 읽는다. 손으로 옮겨 적는 수치 없음.

    python src/evaluation/make_new_data_report.py      # -> reports/new_data_experiment_report.html
"""
import base64
import csv
import io
import json
import os
import re
import sys
from collections import Counter

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
os.chdir(ROOT)
from operating_point_v2 import B_GRID, apply_bias  # noqa: E402
from train_v2 import ALL_CLASSES, load_rows, metrics_v2, softmax  # noqa: E402

V2 = "models/v2/"
OUT = "reports/new_data_experiment_report.html"
FINAL_B = 1.3


def jl(p):
    return json.load(open(R(p)))


def short(m):
    return dict(acc=m["accuracy"], f1=m["macro_f1"], wf1=m.get("weighted_f1"), fpr=m["fpr_normal_as_warning"],
                fnr=m["fnr_warning_as_normal"], auroc=m.get("auroc_normal_vs_warning"),
                pc=[m["per_class"][c]["f1"] for c in ALL_CLASSES], cm=m.get("confusion_matrix"))


def probs_of(d, tag):
    f = os.path.join(V2, d, f"{tag}_logits.npy")
    if os.path.exists(R(f)):
        return softmax(np.load(R(f))), np.load(R(os.path.join(V2, d, f"{tag}_labels.npy")))
    f = os.path.join(V2, d, f"{tag}_probs.npy")
    if os.path.exists(R(f)):
        return np.load(R(f)), np.load(R(os.path.join(V2, d, f"{tag}_labels.npy")))
    return None, None


def metr(d, tag, b=0.0):
    p, y = probs_of(d, tag)
    if p is None:
        return None
    return short(metrics_v2(y, apply_bias(p, b) if b else p))


# ----------------------------------------------------------------------------- data / split
def split_info():
    rows = list(csv.DictReader(open(R("sj-data/new_splits.csv"))))
    out = {}
    for sp in ("train", "val", "test"):
        r = [x for x in rows if x["split"] == sp]
        c = Counter(x["label"] for x in r)
        out[sp] = dict(n=len(r), subjects=sorted({x["subject"] for x in r}), pairs=sorted({x["pair"] for x in r}),
                       videos=len({x["video"] for x in r}), per_class=[c.get(k, 0) for k in ALL_CLASSES])
    old = {}
    for sp in ("train", "val", "test"):
        it = load_rows("old", sp)
        c = Counter(ALL_CLASSES[y] for _, y, _ in it)
        old[sp] = dict(n=len(it), per_class=[c.get(k, 0) for k in ALL_CLASSES])
    return dict(new=out, old=old)


# ----------------------------------------------------------------------------- experiments (val)
DESC = {
    "N01_convnext_new": ("c.", "EXP_01 신규만"), "N02_vit_new": ("v.", "EXP_02 신규만"),
    "N03_ens_new": ("ens", "EXP_03 c.+v. 신규만"),
    "N04_convnext_oldnew": ("c.", "EXP_04 기존+신규"), "N05_vit_oldnew": ("v.", "EXP_05 기존+신규"),
    "N06_ens_oldnew": ("ens", "EXP_06 c.+v. 기존+신규"),
    "N07_convnext_new_crop224": ("c.", "신규만 · 사람 크롭"), "N08_convnext_new_384": ("c.", "신규만 · 384px"),
    "N09_convnext_new_crop384": ("c.", "신규만 · 크롭 384px"), "N10_vit_new_crop224": ("v.", "신규만 · 사람 크롭"),
    "N12_convnext_oldnew_crop224": ("c.", "기존+신규 · 크롭"),
    "N13_convnext_oldnew_crop224_r4": ("c.", "기존+신규 · 크롭 · 신규x4"),
    "N14_vit_oldnew_crop224_r4": ("v.", "기존+신규 · 크롭 · 신규x4"),
    "N15_convnext_oldnew_crop224_r4_reg": ("c.", "N13 + 정규화 묶음"),
    "N16_convnext_ft_s5_crop224_r4": ("c.", "N13 설정 · 기존 가중치 Fine-tuning"),
    "N17_vit_oldnew_crop224_r4_reg": ("v.", "N14 + 정규화 묶음"),
    "N18_vit_ft_s5_crop224_r4": ("v.", "N14 설정 · 기존 가중치 Fine-tuning"),
    "N19_ens_ft_N16_N18": ("ens", "c.+v. N16+N18"),
    "N20_convnext_ft_s5_crop224_r4_seed7": ("c.", "N16 과 seed 만 다름 (seed 7)"),
    "N21_vit_ft_s5_crop224_r4_seed7": ("v.", "N18 과 seed 만 다름 (seed 7)"),
}


def val_rows():
    out = []
    n00 = {}
    for k, nm in (("N00_old_s5_convnext_t", "c."), ("N00_old_s5_vit_s", "v.")):
        ev = jl(V2 + k + "/eval.json")
        if "val_new" in ev:
            n00[k] = dict(key=k, fam=nm, desc="기존 Stage 5 모델 그대로", val_new=short(ev["val_new"]),
                          val_old=short(ev["val_old"]) if "val_old" in ev else None)
    out += list(n00.values())
    for k, (fam, desc) in DESC.items():
        d = V2 + k
        if not os.path.isdir(R(d)):
            continue
        if fam == "ens":
            e = jl(d + "/ensemble.json")
            sv = e["selected_val"]
            conv = lambda s: dict(acc=s["accuracy"], f1=s["macro_f1"], wf1=s["weighted_f1"], fpr=s["fpr"], fnr=s["fnr"],
                                  auroc=None, pc=[s["per_class_f1"][c] for c in ALL_CLASSES], cm=None)
            out.append(dict(key=k, fam=fam, desc=desc + f" ({e['selected']['method']} {e['selected']['w_c']}:{e['selected']['w_v']})",
                            val_new=conv(sv["val_new"]), val_old=conv(sv["val_old"])))
        else:
            if not os.path.exists(R(d + "/metrics.json")):
                continue
            m = jl(d + "/metrics.json")
            out.append(dict(key=k, fam=fam, desc=desc, val_new=short(m["val_new"]), val_old=short(m["val_old"]),
                            best_epoch=m.get("best_epoch"), train_s=m.get("train_time_s")))
    return out


# ----------------------------------------------------------------------------- test
TEST = [
    ("N00_old_s5_convnext_t", "N00 기존 c. (s5)", "c.", 0), ("N00_old_s5_vit_s", "N00 기존 v. (s5)", "v.", 0),
    ("N01_convnext_new", "N01 c. 신규만", "c.", 0), ("N02_vit_new", "N02 v. 신규만", "v.", 0), ("N03_ens_new", "N03 앙상블 신규만", "ens", 0),
    ("N04_convnext_oldnew", "N04 c. 기존+신규", "c.", 0), ("N05_vit_oldnew", "N05 v. 기존+신규", "v.", 0),
    ("N06_ens_oldnew", "N06 앙상블 기존+신규", "ens", 0),
    ("N13_convnext_oldnew_crop224_r4", "N13 c. 크롭·신규x4", "c.", 0),
    ("N16_convnext_ft_s5_crop224_r4", "N16 c. FT (b=0)", "c.", 0),
    ("N16_convnext_ft_s5_crop224_r4", "최종: N16 + b=1.3", "c.", FINAL_B),
    ("N18_vit_ft_s5_crop224_r4", "N18 v. FT", "v.", 0), ("N19_ens_ft_N16_N18", "N19 앙상블 N16+N18", "ens", 0),
    ("N20_convnext_ft_s5_crop224_r4_seed7", "N20 c. FT seed 7 (참고)", "c.", 0),
    ("N21_vit_ft_s5_crop224_r4_seed7", "N21 v. FT seed 7 (참고)", "v.", 0),
]


def test_rows():
    out = []
    for d, lab, fam, b in TEST:
        tn, to = metr(d, "test_new", b), metr(d, "test_old", b)
        if tn is None:
            continue
        out.append(dict(key=d, label=lab, fam=fam, b=b, final=b == FINAL_B, test_new=tn, test_old=to))
    return out


def op_curves():
    d = "N16_convnext_ft_s5_crop224_r4"
    op = jl(V2 + d + "/op/operating_point.json")
    val = [dict(b=r["b"], fpr=r["val_new"]["fpr"], fnr=r["val_new"]["fnr"], f1=r["val_new"]["macro_f1"]) for r in op["curve"]]
    p, y = probs_of(d, "test_new")
    test = []
    for b in B_GRID:
        m = metrics_v2(y, apply_bias(p, b))
        test.append(dict(b=b, fpr=m["fpr_normal_as_warning"], fnr=m["fnr_warning_as_normal"], f1=m["macro_f1"]))
    return dict(val=val, test=test, selected=op["selected_b"], rule=op["rule"])


PERT = [("", "원본"), ("lowres0.5", "해상도 1/2"), ("lowres0.25", "해상도 1/4"), ("bright0.6", "어둡게 0.6"),
        ("bright1.4", "밝게 1.4"), ("contrast0.6", "대비 0.6"), ("far0.6", "사람 작게 0.6"), ("occl0.2", "가림 20%"),
        ("blur", "흐림"), ("jpeg30", "JPEG 30")]


def robustness():
    out = []
    for key, rdir, base, b in (("final", "final_eval/robustness_final", "N16_convnext_ft_s5_crop224_r4", FINAL_B),
                               ("N13", "final_eval/robustness_N13", "N13_convnext_oldnew_crop224_r4", 0.0)):
        for p, lab in PERT:
            for t in ("test_new", "test_old"):
                m = metr(base, t, b) if not p else metr(rdir, f"{t}__{p}", b)
                if m:
                    out.append(dict(model=key, pert=p, label=lab, split=t, f1=m["f1"], fpr=m["fpr"], fnr=m["fnr"]))
    return out


def gradcam():
    out = []
    for sp in ("test_new", "test_old"):
        for tag, lab in (("final_N16", "최종 N16"), ("N13", "N13"), ("N18_vit", "N18 v.")):
            f = f"{V2}final_eval/gradcam/{sp}/gradcam_{tag}.json"
            if os.path.exists(R(f)):
                s = jl(f)["summary"]
                out.append(dict(split=sp, model=lab, inside=s["cam_in_person_mean"], area=s["person_area_mean"],
                                ratio=s["concentration_ratio"]))
    return out


def img64(path, width=1000, q=72):
    if not os.path.exists(R(path)):
        return None
    im = Image.open(R(path)).convert("RGB")
    if im.size[0] > width:
        im = im.resize((width, round(im.size[1] * width / im.size[0])), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def errors_summary():
    s = jl(V2 + "final_eval/errors_N19_cv_test_new/summary.json")
    rows = list(csv.DictReader(open(R(V2 + "final_eval/errors_N19_cv_test_new/predictions.csv"))))
    ok = lambda r, k: r[k] == r["label"]
    return dict(counts=s["counts"], acc=[round(sum(ok(r, k) for r in rows) / len(rows), 3) for k in ("pred_c", "pred_v", "pred_e")],
                fixed_c=sum(ok(r, "pred_e") and not ok(r, "pred_c") for r in rows),
                broke_c=sum((not ok(r, "pred_e")) and ok(r, "pred_c") for r in rows),
                per_subject=s["per_subject"])


def main():
    D = dict(classes=ALL_CLASSES, split=split_info(), val=val_rows(), test=test_rows(), op=op_curves(), rob=robustness(),
             gradcam=gradcam(), err=errors_summary())
    e2e = V2 + "final_eval/e2e/e2e_metrics.json"
    D["e2e"] = short(jl(e2e)) | dict(not_detected=jl(e2e)["not_detected"], n=jl(e2e)["n_labeled"]) if os.path.exists(R(e2e)) else None
    lat = V2 + "final_eval/latency.json"
    D["latency"] = jl(lat) if os.path.exists(R(lat)) else None
    imgs = dict(cam_final=img64(V2 + "final_eval/gradcam/test_new/gradcam_final_N16.jpg"),
                cam_n13=img64(V2 + "final_eval/gradcam/test_new/gradcam_N13.jpg"),
                fn_final=img64(V2 + "final_eval/errors_final_vs_N13_test_new/ens_false_negative_warning_as_normal.jpg"),
                fp_ens=img64(V2 + "final_eval/errors_N19_cv_test_new/ens_false_positive_normal_as_warning.jpg"))
    style = re.search(r"<style>.*?</style>", open(R("reports/stage_model_comparison.html"), encoding="utf-8").read(), re.S).group(0)
    tpl = open(R("reports/new_data_report_template.html"), encoding="utf-8").read()
    html = (tpl.replace("/*STYLE*/", style).replace("/*DATA*/", json.dumps(D, ensure_ascii=False))
            .replace("/*IMGS*/", json.dumps(imgs)))
    open(R(OUT), "w", encoding="utf-8").write(html)
    print("wrote", OUT, f"{os.path.getsize(R(OUT)) / 1024:.0f} KB")


if __name__ == "__main__":
    main()

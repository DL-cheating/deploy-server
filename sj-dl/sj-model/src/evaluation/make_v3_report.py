"""v3 성능 개선 실험 HTML 보고서 생성. 모든 수치는 models/v3/ 아래 저장된 결과 파일에서 읽는다 (손으로 옮긴 수치 없음).

    ../.venv/bin/python src/evaluation/make_v3_report.py      # -> reports/v3_improvement_report.html
"""
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R, rlistdir  # noqa: E402
os.chdir(ROOT)
V3 = "models/v3"
OUT = "reports/v3_improvement_report.html"
WARN = ["note", "passing", "looking_around", "phone_use"]
ALL = ["normal"] + WARN
KO = dict(normal="정상", note="쪽지", passing="건네기", looking_around="두리번", phone_use="휴대폰")


def jl(p):
    return json.load(open(R(p), encoding="utf-8"))


T = jl(f"{V3}/analysis/table.json")
SEL = jl(f"{V3}/SELECTION.json")
IND = jl(f"{V3}/indep/results.json")
V4 = jl(f"{V3}/SELECTION_v4.json")
ENS = jl(f"{V3}/analysis/ensemble_{SEL['c_final']}__{SEL['v_final']}.json")
ENS_OLD = jl(f"{V3}/analysis/ensemble_R_N16__R_N18.json")
DEC = {}
for f in rlistdir(f"{V3}/analysis"):
    if f.startswith("decision_"):
        DEC.update(jl(f"{V3}/analysis/{f}"))
STYLE = re.search(r"<style>.*?</style>", open(R("reports/stage_model_comparison.html"), encoding="utf-8").read(), re.S).group(0)


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr" + (f' class="{r[0]}"' if isinstance(r[0], str) and r[0] in ("final", "base") else "") + ">" +
                "".join(f"<td>{c}</td>" for c in (r[1:] if isinstance(r[0], str) and r[0] in ("final", "base", "") else r)) + "</tr>" for r in rows)
    return f'<div class="tablewrap"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def dev_row(name, label, tag=""):
    r = T[name]
    d = r["dev_new"]
    return [tag, label, f3(d["macro_f1"]), f3(d["fpr"]), f3(d["fnr"])] + [f"{d['recall'][c]:.2f}" for c in WARN] + \
        [f3(r.get("ext", {}).get("auroc")), f3(r["val_old"]["macro_f1"])]


DEV_HEAD = ["실험", "Macro-F1", "정상 오탐률", "미탐률", "쪽지", "건네기", "두리번", "휴대폰", "다른 교실 AUROC", "기존 데이터 F1"]


def bar_chart(items, lo, hi, title, xmax=0.8):
    """가로 막대 (한 계열). items: [(label, value, highlight)]. lo~hi = 기준선 두 seed 범위(음영)."""
    W, LH, L, R = 720, 26, 190, 60
    H = LH * len(items) + 34
    pw = W - L - R
    x = lambda v: L + pw * v / xmax
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}" style="width:100%;height:auto;display:block">']
    for g in (0, 0.2, 0.4, 0.6, 0.8):
        if g <= xmax + 1e-9:
            s.append(f'<line x1="{x(g):.1f}" y1="6" x2="{x(g):.1f}" y2="{H - 26}" stroke="var(--grid)" stroke-width="1"/>'
                     f'<text x="{x(g):.1f}" y="{H - 10}" text-anchor="middle" font-size="11.5" fill="var(--text-secondary)">{g:.1f}</text>')
    s.append(f'<rect x="{x(lo):.1f}" y="6" width="{x(hi) - x(lo):.1f}" height="{H - 32}" fill="var(--muted)" opacity="0.45"/>')
    for i, (lab, v, hl) in enumerate(items):
        y = 8 + i * LH
        col = "var(--series-1)" if hl else "var(--muted-hover)"
        s.append(f'<g class="hov" data-tip="{html.escape(lab)}: Macro-F1 {v:.3f}"><rect x="0" y="{y}" width="{W}" height="{LH - 2}" fill="transparent"/>'
                 f'<text x="{L - 8}" y="{y + 15}" text-anchor="end" font-size="12.5" fill="var(--text-primary)">{html.escape(lab)}</text>'
                 f'<path d="M{x(0):.1f},{y + 3} h{max(x(v) - x(0) - 4, 0):.1f} a4,4 0 0 1 4,4 v8 a4,4 0 0 1 -4,4 h-{max(x(v) - x(0) - 4, 0):.1f} z" fill="{col}"/>'
                 f'<text x="{x(v) + 6:.1f}" y="{y + 15}" font-size="12" fill="var(--text-primary)">{v:.3f}</text></g>')
    s.append("</svg>")
    return "".join(s)


def group_chart(cats, a, b, la, lb, title, ymax=1.0):
    """묶음 막대 2계열 (기존 vs 새 최종)."""
    W, H, L, B, Tp = 720, 250, 44, 34, 14
    pw, ph = W - L - 10, H - B - Tp
    gw = pw / len(cats)
    bw = min(46, gw * 0.3)
    y = lambda v: Tp + ph * (1 - v / ymax)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}" style="width:100%;height:auto;display:block">']
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        s.append(f'<line x1="{L}" y1="{y(g):.1f}" x2="{W - 10}" y2="{y(g):.1f}" stroke="var(--grid)" stroke-width="1"/>'
                 f'<text x="{L - 6}" y="{y(g) + 4:.1f}" text-anchor="end" font-size="11.5" fill="var(--text-secondary)">{g:.2f}</text>')
    for i, c in enumerate(cats):
        cx = L + gw * (i + 0.5)
        for k, (v, col, lab) in enumerate(((a[i], "var(--series-1)", la), (b[i], "var(--series-2)", lb))):
            x0 = cx - bw - 1 + k * (bw + 2)
            hgt = max(y(0) - y(v), 0)
            r = min(4, hgt)
            s.append(f'<g class="hov" data-tip="{html.escape(c)} · {html.escape(lab)}: {v:.3f}">'
                     f'<rect x="{x0 - 2:.1f}" y="{Tp}" width="{bw + 4:.1f}" height="{ph}" fill="transparent"/>'
                     f'<path d="M{x0:.1f},{y(0):.1f} v-{hgt - r:.1f} a{r},{r} 0 0 1 {r},-{r} h{bw - 2 * r:.1f} a{r},{r} 0 0 1 {r},{r} v{hgt - r:.1f} z" fill="{col}"/>'
                     f'<text x="{x0 + bw / 2:.1f}" y="{y(v) - 5:.1f}" text-anchor="middle" font-size="11.5" fill="var(--text-primary)">{v:.2f}</text></g>')
        s.append(f'<text x="{cx:.1f}" y="{H - 12}" text-anchor="middle" font-size="12.5" fill="var(--text-primary)">{html.escape(c)}</text>')
    s.append("</svg>")
    leg = (f'<div class="legend"><span class="key"><span class="box" style="background:var(--series-1)"></span>{la}</span>'
           f'<span class="key"><span class="box" style="background:var(--series-2)"></span>{lb}</span></div>')
    return leg + "".join(s)


def cm_table(cm):
    head = ["실제 \\ 예측"] + [KO[c] for c in ALL] + ["재현율"]
    rows = []
    for i, c in enumerate(ALL):
        n = sum(cm[i])
        rows.append([KO[c]] + [f"<b>{v}</b>" if i == j else str(v) for j, v in enumerate(cm[i])] + [f"{cm[i][i] / n:.2f}" if n else "–"])
    return table(head, rows)


def exp(title, purpose, change, result, effect, limit, body=""):
    return (f'<div class="card"><h3>{title}</h3><div class="tablewrap"><table class="kv"><tbody>'
            f'<tr><td>목적</td><td class="txt">{purpose}</td></tr><tr><td>변경 사항</td><td class="txt">{change}</td></tr>'
            f'<tr><td>결과</td><td class="txt">{result}</td></tr><tr><td>개선 효과</td><td class="txt">{effect}</td></tr>'
            f'<tr><td>한계</td><td class="txt">{limit}</td></tr></tbody></table></div>{body}</div>')


# ----------------------------------------------------------------------------- 수치 준비
M = IND["models"]
new, old = M["final_v3"], M["final_v2"]
nh, oh = new["high"], old["high"]
cb = [T["E00_c_base_s42"]["dev_new"]["macro_f1"], T["E00_c_base_s7"]["dev_new"]["macro_f1"]]
vb = [T["E00_v_base_s42"]["dev_new"]["macro_f1"], T["E00_v_base_s7"]["dev_new"]["macro_f1"]]
fd = SEL["final_dev_new"]
tn, ts = SEL["temporal"]["no_stabilization"], SEL["temporal"]["selected_result"]
tp = SEL["temporal"]["selected"]
wc = SEL["ensemble"]["w_c"]


def d(name, k="macro_f1"):
    return T[name]["dev_new"][k]


C_ITEMS = [("기존 최종 (N16)", d("R_N16"), False), ("기준선 seed 42", cb[0], False), ("기준선 seed 7", cb[1], False),
           ("상체 크롭", d("E01b_c_upper"), False), ("손·책상 크롭", d("E01c_c_hands"), False), ("전체+손 2-스트림", d("E01d_c_dual"), False),
           ("클래스 가중치", d("E03b_c_cw"), False), ("Weighted Sampling", d("E03c_c_sampler"), False), ("Focal Loss", d("E03d_c_focal"), False),
           ("384 단순 확대", d("E02x_c_384up"), False), ("384 원본 해상도", d("E02b_c_384"), True), ("448", d("E02c_c_448"), False),
           ("384 · 12 epoch", d("E04_c_384_e12"), False)]
V_ITEMS = [("기존 v. (N18)", d("R_N18"), False), ("기준선 seed 42", vb[0], False), ("기준선 seed 7", vb[1], False),
           ("상체 크롭", d("E01b_v_upper"), False), ("손·책상 크롭", d("E01c_v_hands"), False), ("전체+손 2-스트림", d("E01d_v_dual"), False),
           ("클래스 가중치", d("E03b_v_cw"), False), ("Weighted Sampling", d("E03c_v_sampler"), False), ("Focal Loss", d("E03d_v_focal"), False),
           ("384 단순 확대", d("E02x_v_384up"), False), ("384 원본 해상도", d("E02b_v_384"), True), ("448", d("E02c_v_448"), False),
           ("2-스트림+384 · 12 epoch", d("E04_v_dual384_e12"), False)]

dc = DEC[SEL["c_final"]]
bias_rows = [[f"{x['b']:+.1f}", f3(x["macro_f1"]), f3(x["fpr"]), f3(x["fnr"])] for x in dc["bias_curve"]]


def ind_row(key, tag=""):
    r = M[key]
    a, h, sg = r["all"], r["high"], r["segments_frame_rule"]
    return [tag, r["label"], f3(h["accuracy"]), f3(h["macro_f1"]), f3(h["fpr"]), f3(h["fnr"]), f3(a["fnr"])] + \
        [f"{h['recall'][c]:.2f}" for c in WARN] + [f"{sg['detected_any']} / {sg['n']}", f"{sg['detected_majority']} / {sg['n']}"]


def seg_row(key, tag=""):
    r = M[key]
    a, b = r["temporal_none"], r["temporal_selected"]
    out = [tag, r["label"]]
    for x in (a, b):
        s = x["segments"]
        out += [f"{s['detected']} / {s['n_actual']}", str(s["false_events"])]
    out += [f3(b["frame"]["fpr"]), f3(b["frame"]["fnr"])]
    return out


def cnt_rows(r):
    rows = []
    for c in WARN:
        a, b = r["temporal_none"]["counts"][c], r["temporal_selected"]["counts"][c]
        fl = r["temporal_selected"]["flags"][c]
        rows.append([KO[c], a["actual"], a["predicted"], b["predicted"], f"{b['predicted'] - b['actual']:+d}", b["abs_error_sum"],
                     f"{fl['tp']} / {fl['tp'] + fl['fn']}", f"{fl['fp']} / {fl['fp'] + fl['tn']}"])
    return rows


stud = [[s, v["n"], f3(old["per_student"][s]["fpr"]), f3(v["fpr"]), f3(old["per_student"][s]["fnr"]), f3(v["fnr"])]
        for s, v in new["per_student"].items()]
lat = {k: T[k]["train"]["ms_mps"] for k in (SEL["c_final"], SEL["v_final"], "E00_c_base_s42", "E00_v_base_s42")}

tiles = [
    ("미탐률 (독립 평가셋, 확실 라벨)", f"{oh['fnr']:.3f} → {nh['fnr']:.3f}", "기존 최종 → 새 최종 · 낮을수록 좋음"),
    ("정상 오탐률 (독립 평가셋)", f"{oh['fpr']:.3f} → {nh['fpr']:.3f}", "미탐이 줄어든 대신 소폭 상승"),
    ("Macro-F1 (독립 평가셋, 5개 행동)", f"{oh['macro_f1']:.3f} → {nh['macro_f1']:.3f}", "여전히 낮은 수준"),
    ("Macro-F1 (선정용 검증셋)", f"{d('R_N16'):.3f} → {fd['macro_f1']:.3f}", "학습과 같은 교실 · 4명 271장"),
]

page = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>시험 응시자 행동 분류 — 성능 개선 실험(v3) 및 웹캠 검증 환경 보고서</title>
<meta name="claude:search" content="시험 응시자 행동 이미지 분류 모델의 성능 개선 실험 보고서. 크롭 방식, 입력 해상도, 클래스 불균형, 앙상블, 연속 프레임 안정화 실험 결과와 독립 평가셋 평가, 최종 모델 선정 근거를 표와 막대 그래프로 정리한 한국어 문서.">
{STYLE}
<style>
.kv td {{ white-space: normal; text-align: left; vertical-align: top; }}
.kv td:first-child {{ width: 92px; color: var(--text-secondary); font-weight: 600; white-space: nowrap; }}
.kv2 td, .kv2 th {{ white-space: normal; text-align: left; }}
tr.final td {{ font-weight: 650; }}
tr.base td {{ color: var(--text-secondary); }}
.legend .box {{ width: 12px; height: 10px; border-radius: 2px; display: inline-block; }}
.hov {{ cursor: default; }}
pre {{ background: var(--chip); padding: 10px 12px; border-radius: 8px; overflow-x: auto; font-size: 12.5px; }}
</style>
</head>
<body class="viz-root">
<main>
<h1>이미지 분류 모델 성능 개선 실험(v3) 및 실시간 웹캠 검증 환경</h1>
<p class="sub">이미지 기반 시험 응시자 행동 분류 · ConvNeXt-T(c.) · ViT-S(v.) · 5개 행동(정상·쪽지·건네기·두리번·휴대폰) · 작성일 2026-12-14</p>

<div class="tiles">{"".join(f'<div class="tile"><div class="label">{a}</div><div class="value">{b}</div><div class="note">{c}</div></div>' for a, b, c in tiles)}</div>

<div class="banner" role="note">
<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 2 1 21h22L12 2zm0 6 1 0 .4 7h-2.8L11 8h1zm0 9.2a1.4 1.4 0 1 1 0 2.8 1.4 1.4 0 0 1 0-2.8z"/></svg>
<div><strong>결론 — 검증셋에서는 뚜렷이 좋아졌지만, 독립 평가셋의 높은 미탐률은 해결되지 않았습니다.</strong>
새 최종 모델(c. 384 + v. 384 클래스별 가중 앙상블)은 독립 평가셋에서 미탐률을 {oh['fnr']:.3f} → {nh['fnr']:.3f}, 두리번 재현율을 {oh['recall']['looking_around']:.2f} → {nh['recall']['looking_around']:.2f} 로 개선했습니다.
그러나 쪽지 재현율은 {nh['recall']['note']:.2f}, 휴대폰은 {nh['recall']['phone_use']:.2f} 로 여전히 대부분 놓치며, 건네기는 {oh['recall']['passing']:.2f} → {nh['recall']['passing']:.2f} 로 내려갔습니다(확실 라벨이 2장뿐이라 의미를 두기 어렵습니다).
학습 방식(크롭·해상도·손실·앙상블)을 바꾸는 것으로는 새 인물·새 카메라 각도에 대한 일반화 문제를 풀지 못했습니다. 모델 출력은 부정행위 판정이 아니라 '관찰된 의심 행동'입니다.</div>
</div>

<h2>1. 최종 모델과 선정 근거</h2>
<div class="card">
<h3>새 최종 모델 <span class="kbd">final_v3</span></h3>
<ul>
<li><b>구성</b>: ConvNeXt-T 384 (<span class="kbd">{SEL['c_final']}</span>) + ViT-S 384 (<span class="kbd">{SEL['v_final']}</span>), 클래스별 가중 Soft Voting.
c. 가중치 = 정상 {wc[0]:.2f} · 쪽지 {wc[1]:.2f} · 건네기 {wc[2]:.2f} · 두리번 {wc[3]:.2f} · 휴대폰 {wc[4]:.2f} (나머지는 v.).</li>
<li><b>판정</b>: argmax (normal bias 0, 클래스별 임계값 미사용). <b>연속 프레임</b>: 이동평균 {tp['smooth_s']}초 · 시작 확정 {tp['min_on_s']}초 · 종료 확정 {tp['min_off_s']}초.</li>
<li><b>선정 시점</b>: {SEL['written_at']} 에 <span class="kbd">models/v3/SELECTION.json</span> 으로 고정. 독립 평가셋은 그 뒤에 한 번 평가했고 결과를 보고 바꾸지 않았습니다.</li>
</ul>
<h3 style="margin-top:14px">선정 근거 (모두 선정용 검증셋 기준)</h3>
<ul>
<li>c.·v. 각각에서 기준선 두 seed의 최댓값을 넘은 변형은 <b>384 입력</b>뿐이었습니다 (c. {max(cb):.3f} → {d(SEL['c_final']):.3f}, v. {max(vb):.3f} → {d(SEL['v_final']):.3f}).</li>
<li>조합·12 epoch 모델은 6 epoch 단일 변형보다 낮아(c. {d('E04_c_384_e12'):.3f}, v. {d('E04_v_dual384_e12'):.3f}), 사전 규칙대로 6 epoch 384 모델을 각 계열의 최종으로 정했습니다.</li>
<li>클래스별 가중 앙상블의 교차 적합 Macro-F1은 {SEL['ensemble']['crossfit_dev']['macro_f1']:.3f} 로 단독 최고({SEL['ensemble']['best_single_dev_f1']:.3f})보다 0.02 이상 높아 채택했습니다. 정상 오탐률 {fd['fpr']:.3f}, 미탐률 {fd['fnr']:.3f}.</li>
<li>클래스별 임계값은 교차 적합에서 argmax보다 낮아({SEL['decision']['threshold_crossfit']['macro_f1']:.3f} 대 {SEL['decision']['argmax_crossfit']['macro_f1']:.3f}) 쓰지 않았습니다.</li>
</ul>
<p class="small sub">비용: 앙상블은 384 입력 두 모델을 모두 돌리므로 이미지당 분류 시간이 c. 224 단독({lat['E00_c_base_s42']:.0f} ms)의 약 {(lat[SEL['c_final']] + lat[SEL['v_final']]) / lat['E00_c_base_s42']:.1f}배({lat[SEL['c_final']] + lat[SEL['v_final']]:.0f} ms, M1 Pro MPS, 배치 추론 기준)입니다.</p>
</div>

<h2>2. 평가 조건</h2>
<div class="two">
<div class="card"><h3>데이터 사용 구분</h3>
<ul class="small">
<li><b>학습</b>: 기존 train + 신규 교실 P12·P78 (기존과 동일).</li>
<li><b>선정용 검증셋</b>: 신규 교실 P34 + P56 (4명 · 271장). P34는 epoch 선정, 둘을 합쳐 설정·앙상블 가중치 선정. P56은 기존에 test로 한 번 쓴 세트를 검증으로 전환했습니다.</li>
<li><b>연속 프레임</b>: P34·P56 영상의 0.5초 간격 크롭 728장.</li>
<li><b>다른 교실(외부) 이진 데이터</b> 3,000 박스: 일반화 하한 조건으로만 사용.</li>
<li><b>독립 평가셋</b>: 새 인물 5명 · {IND['n']:,}장. 학습·가중치 선정·임계값에 쓰지 않았습니다.</li>
<li>같은 인물·같은 영상의 프레임은 한 세트에만 들어갑니다 (짝 단위 분할).</li>
</ul></div>
<div class="card"><h3>비교 방식 (결과를 보기 전에 PROTOCOL.md 에 기록)</h3>
<ul class="small">
<li>기준 조건 = 기존 최종 모델의 학습 조건에서 epoch만 12 → 6. 기준선은 seed 2개.</li>
<li>실험마다 한 변수만 변경. 기준선 두 seed의 최댓값을 넘고, 다른 교실 AUROC·기존 데이터 F1이 0.02 넘게 떨어지지 않아야 채택.</li>
<li>앙상블은 단독 최고보다 0.02 이상 높을 때만 채택.</li>
<li><b>주의</b>: 같은 조건에서 seed만 바꿔도 Macro-F1이 c. {abs(cb[0] - cb[1]):.3f}, v. {abs(vb[0] - vb[1]):.3f} 차이 납니다. 검증 인원이 4명뿐이라 이보다 작은 차이는 구분할 수 없습니다.</li>
</ul></div>
</div>

<h2>3. 실험별 결과 (선정용 검증셋)</h2>
<div class="two">
<div class="card"><h3>ConvNeXt-T — 실험별 Macro-F1</h3><p class="small sub">회색 띠 = 기준선 두 seed 범위. 파란 막대 = 채택.</p>{bar_chart(C_ITEMS, min(cb), max(cb), "ConvNeXt-T 실험별 Macro-F1")}</div>
<div class="card"><h3>ViT-S — 실험별 Macro-F1</h3><p class="small sub">회색 띠 = 기준선 두 seed 범위. 파란 막대 = 채택.</p>{bar_chart(V_ITEMS, min(vb), max(vb), "ViT-S 실험별 Macro-F1")}</div>
</div>

{exp("EXP 01 · 입력 크롭 방식",
     "사람 전체 크롭이 세부 행동(손·책상 위 물체)을 놓치는지 확인.",
     "사람 전체(기준) / 상체만 / 손·책상 영역 / 전체+손 2-스트림(백본 공유). 나머지 조건 동일.",
     f"c.: 상체 {d('E01b_c_upper'):.3f}, 손·책상 {d('E01c_c_hands'):.3f}, 2-스트림 {d('E01d_c_dual'):.3f} — 모두 기준선({min(cb):.3f}~{max(cb):.3f}) 미만. v.: 2-스트림만 {d('E01d_v_dual'):.3f} 로 기준선을 넘었으나 미탐률 {d('E01d_v_dual', 'fnr'):.2f}.",
     "없음. 사람 전체 크롭 유지.",
     "손·책상 크롭은 다른 교실 AUROC가 가장 높아(c. " + f3(T['E01c_c_hands']['ext']['auroc']) + ") 세부 영역 정보 자체는 유효해 보이나, 고정 비율로 자른 영역이 자세에 따라 손을 벗어납니다. 손 위치 검출 없이는 한계가 있습니다.",
     table(DEV_HEAD, [dev_row("E00_c_base_s42", "c. 기준선 seed 42", "base"), dev_row("E00_c_base_s7", "c. 기준선 seed 7", "base"),
                      dev_row("E01b_c_upper", "c. 상체"), dev_row("E01c_c_hands", "c. 손·책상"), dev_row("E01d_c_dual", "c. 전체+손 2-스트림"),
                      dev_row("E00_v_base_s42", "v. 기준선 seed 42", "base"), dev_row("E00_v_base_s7", "v. 기준선 seed 7", "base"),
                      dev_row("E01b_v_upper", "v. 상체"), dev_row("E01c_v_hands", "v. 손·책상"), dev_row("E01d_v_dual", "v. 전체+손 2-스트림")]))}

{exp("EXP 02 · 입력 해상도",
     "작은 물체(쪽지·휴대폰)가 224 입력에서 뭉개지는지, 이득이 실제 화소 정보에서 오는지 확인.",
     "224(기준) / 384 / 448. 대조군 '384 단순 확대' = 크롭을 224 수준으로 줄였다가 384로 확대.",
     f"384: c. {d('E02b_c_384'):.3f}, v. {d('E02b_v_384'):.3f} 로 두 모델 모두 기준선 초과. 단순 확대: c. {d('E02x_c_384up'):.3f}, v. {d('E02x_v_384up'):.3f}. 448: c. {d('E02c_c_448'):.3f}, v. {d('E02c_v_448'):.3f}.",
     f"384 채택. v.는 원본 해상도가 단순 확대보다 {d('E02b_v_384') - d('E02x_v_384up'):.3f} 높아 화소 정보의 기여가 보이고, c.는 그 차이가 {d('E02b_c_384') - d('E02x_c_384up'):.3f} 로 seed 편차보다 작습니다.",
     "448은 오히려 하락(배치 8로 줄인 영향 가능). 독립 평가셋의 사람 크롭은 대부분 200~540px라 384 입력이 사실상 확대이고, 추론 시간은 c. 기준 약 " + f"{lat[SEL['c_final']] / lat['E00_c_base_s42']:.1f}배입니다.",
     table(DEV_HEAD, [dev_row("E00_c_base_s42", "c. 224 기준선 seed 42", "base"), dev_row("E02x_c_384up", "c. 384 단순 확대"),
                      dev_row("E02b_c_384", "c. 384 원본 해상도", "final"), dev_row("E02c_c_448", "c. 448"),
                      dev_row("E00_v_base_s42", "v. 224 기준선 seed 42", "base"), dev_row("E02x_v_384up", "v. 384 단순 확대"),
                      dev_row("E02b_v_384", "v. 384 원본 해상도", "final"), dev_row("E02c_v_448", "v. 448")]))}

{exp("EXP 03 · 클래스 불균형과 판정 기준",
     "정상 오탐률만 낮추지 않고 미탐률과 행동별 재현율을 함께 개선.",
     "학습: 클래스 손실 가중치 / Weighted Sampling / Focal Loss. 판정: normal bias 적용·미적용, 클래스별 임계값(정상 오탐률 ≤ 0.15 조건).",
     f"학습 변형은 c.·v. 모두 기준선 미만 (c. 클래스 가중치 {d('E03b_c_cw'):.3f}, Sampling {d('E03c_c_sampler'):.3f}, Focal {d('E03d_c_focal'):.3f}). 클래스별 임계값은 한 쌍에서 정한 값을 다른 쌍에 적용하면 argmax보다 낮음 (c. 384: {dc['threshold_crossfit']['dev_new']['macro_f1']:.3f} 대 {dc['argmax']['macro_f1']:.3f}).",
     f"없음. normal bias는 오탐과 미탐을 맞바꿀 뿐 Macro-F1을 올리지 못해 b=0으로 두었습니다 (기존 최종은 b=1.3). 클래스 가중치는 오탐률을 {d('E00_c_base_s42', 'fpr'):.2f} → {d('E03b_c_cw', 'fpr'):.2f} 로 낮추나 미탐률이 {d('E00_c_base_s42', 'fnr'):.2f} → {d('E03b_c_cw', 'fnr'):.2f} 로 오릅니다.",
     "임계값이 사람마다 달라 2명씩의 검증으로는 안정적으로 정할 수 없습니다. 웹캠 앱에서는 임계값을 직접 조정해 볼 수 있습니다.",
     "<p class='small sub' style='margin-top:10px'>c. 384의 normal bias 곡선 (선정용 검증셋)</p>" + table(["normal bias b", "Macro-F1", "정상 오탐률", "미탐률"], bias_rows))}

{exp("EXP 04 · 개별 모델 개선 (c.·v.)",
     "채택된 조건을 묶어 c.·v. 각각의 최종 모델을 학습 (같은 분할·같은 기준).",
     "c.: 384 · 12 epoch. v.: 2-스트림 + 384 · 12 epoch.",
     f"c. {d('E04_c_384_e12'):.3f} (오탐률 {d('E04_c_384_e12', 'fpr'):.2f}, 미탐률 {d('E04_c_384_e12', 'fnr'):.2f}), v. {d('E04_v_dual384_e12'):.3f} — 둘 다 6 epoch 384 단일 모델보다 낮음.",
     "조합의 추가 이득 없음. 학습 전에 적어 둔 규칙대로 6 epoch 384 모델을 c.·v. 최종으로 사용.",
     "12 epoch c.는 미탐이 거의 없지만 정상의 절반 이상을 경고로 판정합니다. epoch마다 검증 점수가 크게 출렁여(0.42~0.72) 체크포인트 선정 자체가 불안정합니다.",
     table(DEV_HEAD, [dev_row("R_N16", "기존 c. (N16, 224 · 12 epoch)", "base"), dev_row("E02b_c_384", "c. 384 · 6 epoch", "final"), dev_row("E04_c_384_e12", "c. 384 · 12 epoch"),
                      dev_row("R_N18", "기존 v. (N18)", "base"), dev_row("E02b_v_384", "v. 384 · 6 epoch", "final"), dev_row("E04_v_dual384_e12", "v. 2-스트림+384 · 12 epoch")]))}

{exp("EXP 05 · 앙상블",
     "c.와 v.의 강점이 다른 행동에서 서로 보완되는지 확인.",
     "Soft Voting / 가중 Soft Voting / 검증 기반 클래스별 가중치(행동별 F1 비율). 가중치는 한 쌍에서 정해 다른 쌍에 적용(교차 적합)한 점수로 평가.",
     f"384 모델: 단독 c. {ENS['single_c']['macro_f1']:.3f} · v. {ENS['single_v']['macro_f1']:.3f} → Soft Voting {ENS['soft_voting']['macro_f1']:.3f}, 가중 {ENS['weighted_crossfit']['macro_f1']:.3f}, 클래스별 {ENS['classwise_crossfit']['macro_f1']:.3f}. 기존 모델(N16+N18)에서는 클래스별 {ENS_OLD['classwise_crossfit']['macro_f1']:.3f} 로 단독({ENS_OLD['single_c']['macro_f1']:.3f})과 차이 없음.",
     f"클래스별 가중 앙상블 채택. 오탐률 {ENS['single_c']['fpr']:.3f} → {ENS['classwise_crossfit']['fpr']:.3f}, 미탐률 {ENS['single_c']['fnr']:.3f} → {ENS['classwise_crossfit']['fnr']:.3f} 로 함께 내려갑니다.",
     "단순 Soft Voting은 v.의 휴대폰 재현율 0에 끌려 단독보다 나쁩니다. 독립 평가셋에서는 클래스별 가중치의 이점이 Soft Voting 대비 나타나지 않았습니다(5절).",
     table(["구성", "Macro-F1", "정상 오탐률", "미탐률", "쪽지", "건네기", "두리번", "휴대폰"],
           [[("final" if k == "classwise_crossfit" else ""), lab, f3(ENS[k]["macro_f1"]), f3(ENS[k]["fpr"]), f3(ENS[k]["fnr"])] + [f"{ENS[k]['recall'][c]:.2f}" for c in WARN]
            for k, lab in (("single_c", "c. 384 단독"), ("single_v", "v. 384 단독"), ("soft_voting", "Soft Voting (0.5:0.5)"),
                           ("weighted_crossfit", "가중 Soft Voting (교차 적합)"), ("classwise_crossfit", "클래스별 가중치 (교차 적합)"))]))}

{exp("EXP 06 · 연속 프레임 안정화",
     "순간 오분류를 걸러 내고, 한 번의 행동이 여러 번 세어지지 않게 하며, 행동의 시작·종료를 확정.",
     "추론 단계만 변경: 시간 기준 이동평균 → 판정 → 행동별 상태기계(시작 확정 시간 이상 지속되면 시작, 종료 확정 시간 이상 끊기면 종료). 두리번은 확정된 구간 수만 누적.",
     f"검증 인물 영상(실제 구간 {tn['segments']['n_actual']}개): 탐지 {tn['segments']['detected']} → {ts['segments']['detected']}개, 오경보 구간 {tn['segments']['false_events']} → {ts['segments']['false_events']}개, 예측 구간 수 {tn['segments']['n_predicted']} → {ts['segments']['n_predicted']}.",
     f"오경보 구간이 약 1/3로 줄고 탐지는 유지. 두리번 횟수는 실제 {ts['counts']['looking_around']['actual']}회에 예측 {tn['counts']['looking_around']['predicted']} → {ts['counts']['looking_around']['predicted']}회.",
     "독립 평가셋에서는 오경보와 함께 탐지 구간도 줄었습니다(5절). 0.5초 간격 프레임 기준으로 정한 값이라 웹캠(초당 수 프레임)에서는 슬라이더로 다시 맞춰야 할 수 있습니다.",
     table(["행동", "실제 구간", "예측 (안정화 전)", "예측 (안정화 후)"],
           [[KO[c], tn["counts"][c]["actual"], tn["counts"][c]["predicted"], ts["counts"][c]["predicted"]] for c in WARN]))}

<h2>4. 기존 실험과의 중복 분석</h2>
<div class="card">
{table(["명세 항목", "기존 기록", "이번 처리"], [
    ["사람 전체 크롭", "N07·N12 (notes 7.6~7.7)", "재실험 없이 기준 조건으로 사용"],
    ["384 해상도", "N08·N09 — 신규 데이터만 학습, 이득 없음", "기존+신규 학습 조건에서 새로 실험 (조건이 달라 중복 아님)"],
    ["Soft Voting · 스칼라 가중 앙상블", "N03·N06·N19 — 일관된 이득 없음", "기존 모델로 재계산만 하고, 클래스별 가중치를 새로 실험"],
    ["normal bias", "notes 7.9 — b=1.3 선정", "적용·미적용 곡선만 다시 계산"],
    ["정규화·Fine-tuning·seed 반복", "N15~N21", "재실험 없음"],
    ["상체·손 크롭, 2-스트림, 448, 클래스 가중치, Sampling, Focal, 클래스별 임계값, 연속 프레임", "기록 없음", "이번에 새로 실험"],
], "kv2")}
</div>

<h2>5. 독립 평가셋 결과 <span class="sub small">새 인물 5명 · 교실 카메라 · 선정 고정 후 1회 평가</span></h2>
<div class="card">
<h3>행동별 재현율 — 기존 최종 대 새 최종 <span class="sub small">확실(high) 라벨 {nh['n']:,}장</span></h3>
{group_chart([KO[c] for c in ALL], [oh['recall'][c] for c in ALL], [nh['recall'][c] for c in ALL], "기존 최종 (N16 + b=1.3)", "새 최종 (final_v3)", "독립 평가셋 행동별 재현율")}
<p class="small sub">확실 라벨 표본 수: {" · ".join(f"{KO[c]} {nh['support'][c]}" for c in ALL)}. 건네기는 표본이 매우 적습니다.</p>
</div>
<div class="card">
<h3>모델별 프레임 단위 지표</h3>
{table(["모델", "Accuracy", "Macro-F1", "정상 오탐률", "미탐률 (확실)", "미탐률 (전체)", "쪽지", "건네기", "두리번", "휴대폰", "구간 탐지 (1프레임 이상)", "구간 탐지 (과반)"],
       [ind_row("final_v2", "base"), ind_row("final_v3", "final"), ind_row("c_v3"), ind_row("v_v3"), ind_row("ens_soft_v3"), ind_row("c_v2"), ind_row("v_v2"),
        ind_row("E00_c_base_s42"), ind_row("E04_c_384_e12")])}
<p class="small sub">Accuracy·Macro-F1·오탐률·행동별 재현율은 확실 라벨 기준. 구간 탐지는 기존 평가와 같은 정의(행동 구간 43개 중 경고로 판정된 프레임이 있는 구간)입니다.</p>
</div>
<div class="two">
<div class="card"><h3>새 최종 모델 Confusion Matrix <span class="sub small">확실 라벨</span></h3>{cm_table(nh['confusion_matrix'])}</div>
<div class="card"><h3>기존 최종 모델 Confusion Matrix <span class="sub small">확실 라벨</span></h3>{cm_table(oh['confusion_matrix'])}</div>
</div>
<div class="card">
<h3>연속 프레임 안정화 적용 결과 <span class="sub small">같은 행동으로 확정된 구간이 실제 구간과 겹쳐야 탐지로 계산 (위 표보다 엄격)</span></h3>
{table(["모델", "탐지 (안정화 전)", "오경보 구간 (전)", "탐지 (안정화 후)", "오경보 구간 (후)", "프레임 오탐률 (후)", "프레임 미탐률 (후)"],
       [seg_row("final_v2", "base"), seg_row("final_v3", "final"), seg_row("c_v3"), seg_row("v_v3"), seg_row("ens_soft_v3")])}
<h3 style="margin-top:16px">새 최종 모델 — 실제 횟수와 예측 횟수 (5명 합계)</h3>
{table(["행동", "실제 구간 수", "예측 (안정화 전)", "예측 (안정화 후)", "차이 (후 − 실제)", "학생별 절대 오차 합", "행동 있는 학생 중 탐지", "행동 없는 학생 중 오경보"], cnt_rows(new))}
</div>
<div class="card"><h3>학생별 지표</h3>
{table(["학생", "프레임 수", "오탐률 (기존)", "오탐률 (새)", "미탐률 (기존)", "미탐률 (새)"], stud)}
</div>
<div class="card"><h3>해석</h3>
<ul>
<li>검증셋의 큰 개선(Macro-F1 {d('R_N16'):.3f} → {fd['macro_f1']:.3f})은 독립 평가셋에서 작은 개선({oh['macro_f1']:.3f} → {nh['macro_f1']:.3f})으로만 나타났습니다. 검증셋은 학습과 같은 교실·같은 카메라이기 때문입니다.</li>
<li>쪽지는 모든 모델에서 재현율이 0입니다. 독립 평가셋의 쪽지·휴대폰 장면은 사람 크롭이 작고 물체가 가려진 경우가 많아, 지금의 학습 데이터로는 배우지 못한 모습입니다.</li>
<li>연속 프레임 안정화는 오경보 구간을 {new['temporal_none']['segments']['false_events']} → {new['temporal_selected']['segments']['false_events']}개로 줄이지만 탐지도 {new['temporal_none']['segments']['detected']} → {new['temporal_selected']['segments']['detected']}개로 줄어, 이 데이터에서는 이득과 손실이 함께 있습니다.</li>
<li>독립 평가셋에서는 단순 Soft Voting이 클래스별 가중 앙상블과 거의 같았습니다. 클래스별 가중치의 우위는 검증셋에 한정된 결과일 수 있습니다.</li>
</ul></div>

<h2>6. 실시간 웹캠 테스트 환경</h2>
<div class="card">
<pre>cd ~/Desktop/sj-dl_v0
.venv/bin/python webcam/webcam_app.py                    # 기존 최종 모델로 시작
.venv/bin/python webcam/webcam_app.py --model final_v3   # 새 최종 모델로 시작</pre>
<ul>
<li>표시: 실시간 영상, 모델 입력 크롭, 현재 예측, 5개 행동 확률, 쪽지·건네기·휴대폰 0/1, 두리번 누적 횟수, FPS·추론 시간.</li>
<li>모델 선택: 새 최종(final_v3), 독립셋까지 학습한 후보(final_v4), 기존 최종(final_v2), c.·v.(기존·384), 기존 앙상블.</li>
<li>조정: 판정 방식, normal bias, 행동별 임계값, 이동평균·시작 확정·종료 확정 시간, 횟수·상태 초기화.</li>
<li>기록: 실제 수행 행동 입력(키 0~4)과 예측 비교, 시간별 예측 로그(<span class="kbd">webcam/logs/session_시각/</span>).</li>
</ul>
<p><b>웹캠 테스트 결과는 아직 없습니다.</b> 앱은 영상 파일 입력으로 동작만 점검했고, 실제 카메라 앞에서 행동을 수행하는 테스트는 직접 해 보셔야 합니다. 그 결과는 독립 평가셋 결과와 따로 기록합니다.</p>
</div>

<h2>7. 한계와 다음 단계</h2>
<div class="card">
<ul>
<li><b>가장 큰 한계는 데이터입니다.</b> 학습 인물 4명·한 교실·한 카메라 각도로는 어떤 학습 설정도 새 인물·새 각도의 쪽지·휴대폰을 잡지 못했습니다.</li>
<li>검증 인원 4명으로는 Macro-F1 0.08 이내의 차이를 구분할 수 없어, 채택된 384와 앙상블의 이득도 seed를 늘려 재확인할 필요가 있습니다.</li>
<li>독립 평가셋을 이번에 한 번 더 봤으므로, 이후 이 세트로 설정을 고르면 더 이상 독립 평가가 아닙니다.</li>
<li>추가 촬영이 가능해지면 독립 평가셋과 같은 각도·거리의 쪽지·휴대폰 장면을 우선 확보하는 것이 가장 효과적일 것으로 봅니다.</li>
</ul></div>
<h2>8. 후속 실험 — 기존 독립 평가셋을 학습에 추가 (E08, 2026-12-14)</h2>
<div class="banner" role="note">
<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 2 1 21h22L12 2zm0 6 1 0 .4 7h-2.8L11 8h1zm0 9.2a1.4 1.4 0 1 1 0 2.8 1.4 1.4 0 0 1 0-2.8z"/></svg>
<div><strong>이 절의 모델은 기존 독립 평가셋(e01~e05)을 학습했습니다.</strong> 5절까지의 독립 평가 결과와 섞어 읽으면 안 됩니다. 평가는 앞으로 새로 촬영할 영상으로 합니다.</div>
</div>
{exp("EXP 08 · 독립 평가셋을 학습 데이터로 전환",
     "새 카메라 각도·작은 인물 크기의 장면을 학습에 넣으면 그 환경의 미탐이 줄어드는지 확인.",
     "최종 계열 조건(384 · 6 epoch)에 독립셋 크롭 추가(정상은 절반만). ① e04 를 빼고 학습해 e04 로 참고 측정, ② 5명 모두 학습해 새 후보 final_v4 구성.",
     f"e04(같은 영상의 다른 사람) 앙상블 Macro-F1 {V4['leave_e04_out']['before']['ensemble']['macro_f1']:.3f} → {V4['leave_e04_out']['after']['ensemble']['macro_f1']:.3f}, 오탐률 {V4['leave_e04_out']['before']['ensemble']['fpr']:.3f} → {V4['leave_e04_out']['after']['ensemble']['fpr']:.3f}, 미탐률 {V4['leave_e04_out']['before']['ensemble']['fnr']:.3f} → {V4['leave_e04_out']['after']['ensemble']['fnr']:.3f}. 기존 교실 검증셋: final_v3 {V4['dev_new']['final_v3']['macro_f1']:.3f} → final_v4 {V4['dev_new']['final_v4']['macro_f1']:.3f}.",
     "확인되지 않음. 빼 둔 학생에서 두리번·휴대폰 재현율은 올랐으나 오탐률이 함께 올라 종합 점수는 내려갔고, 쪽지·건네기는 여전히 거의 0입니다. 기존 교실 성능도 떨어졌습니다. <b>최종 모델은 final_v3 유지</b>, final_v4 는 웹캠 비교용 후보로만 등록.",
     "쪽지·휴대폰 표본이 한 학생(e05)에게 몰려 있고 e04 는 같은 영상 속 사람이라 측정 자체가 제한적입니다. 새 환경용 검증 데이터가 없어 좋은 epoch 를 고를 기준도 없습니다. 사람 4명을 더하는 정도로는 과적합이 풀리지 않았습니다.",
     table(["평가", "모델", "Macro-F1", "정상 오탐률", "미탐률", "쪽지", "건네기", "두리번", "휴대폰"],
           [[tag, lab, f3(m["macro_f1"]), f3(m["fpr"]), f3(m["fnr"])] + [f"{m['recall'][c]:.2f}" for c in WARN] for tag, lab, m in (
               ("e04 (추가 전)", "c. 384", V4["leave_e04_out"]["before"]["c"]), ("e04 (추가 전)", "v. 384", V4["leave_e04_out"]["before"]["v"]),
               ("e04 (추가 전)", "앙상블 (final_v3)", V4["leave_e04_out"]["before"]["ensemble"]),
               ("e04 (e04 제외 학습)", "c. 384", V4["leave_e04_out"]["after"]["c"]), ("e04 (e04 제외 학습)", "v. 384", V4["leave_e04_out"]["after"]["v"]),
               ("e04 (e04 제외 학습)", "앙상블", V4["leave_e04_out"]["after"]["ensemble"]),
               ("기존 교실 검증셋", "final_v3", V4["dev_new"]["final_v3"]), ("기존 교실 검증셋", "c. (5명 모두 학습)", V4["dev_new"]["c"]),
               ("기존 교실 검증셋", "v. (5명 모두 학습)", V4["dev_new"]["v"]), ("기존 교실 검증셋", "final_v4", V4["dev_new"]["final_v4"]))]))}
<p class="small sub">생성: <span class="kbd">reports/make_v3_report.py</span> · 원자료: <span class="kbd">models/v3/analysis/table.json</span>, <span class="kbd">SELECTION.json</span>, <span class="kbd">indep/results.json</span></p>
</main>
<div class="tooltip" id="tip"></div>
<script>
const tip=document.getElementById('tip');
document.querySelectorAll('.hov').forEach(g=>{{
  g.addEventListener('mousemove',e=>{{tip.textContent=g.dataset.tip;tip.style.opacity=1;
    tip.style.left=Math.min(e.clientX+12,innerWidth-290)+'px';tip.style.top=(e.clientY+12)+'px';}});
  g.addEventListener('mouseleave',()=>tip.style.opacity=0);
}});
</script>
</body>
</html>
"""
if os.path.exists(R(OUT)) and "--force" not in sys.argv:
    print("이미 있음 (덮어쓰려면 --force):", OUT)
else:
    open(R(OUT), "w", encoding="utf-8").write(page)
    print("wrote", OUT, len(page))

"""데이터 명세서 생성 → reports/data_specification.html

    cd sj-model && ../.venv/bin/python src/evaluation/make_data_spec.py

장수는 모두 분할 · 인덱스 CSV 에서 직접 집계한다. 학습 구성은 학습 코드(train_v2 / train_v3)의 규칙으로 다시 계산해
models/v2/logs, models/v3/logs 에 찍힌 값과 대조하고, 다르면 중단한다. 데이터 파일은 읽기만 한다.
"""
import sys
import collections
import csv
import glob
import os
import re
import statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R, rlistdir  # noqa: E402
S = os.path.join(ROOT, "sj-data")
C = ["normal", "note", "passing", "looking_around", "phone_use"]
KO = ["정상", "쪽지", "건네기", "두리번", "휴대폰"]


def rd(p):
    with open(R(os.path.join(S, p)), encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def cnt(rows, w=1):
    c = collections.Counter(r["label"] for r in rows)
    return [c[x] * w for x in C]


def add(*a):
    return [sum(x) for x in zip(*a)]


def sel(rows, **k):
    return [r for r in rows if all(r[a] in (b if isinstance(b, (list, tuple, set)) else [b]) for a, b in k.items())]


def stride2(rows):  # 정상은 2장 중 1장 (train_v3 의 stride 규칙)
    n = [r for r in rows if r["label"] == "normal"]
    return n[1::2], [r for r in rows if r["label"] != "normal"]


old, new = rd("splits.csv"), rd("new_splits.csv")
ext, ext2, indep, seq = (rd(f"v3_cache/{n}_index.csv") for n in ("ext", "ext2", "indep", "seq"))
t1 = {v: rd(f"v3_cache/{v}_index.csv") for v in ("t1", "t1v2", "t1v3", "t1v4", "t1v5", "t1v6")}
evr = rd("v3_cache/evr2v2_index.csv")
evr1 = rd("v3_cache/evr2v1_index.csv")
ilab = rd("independent_eval/labels.csv")
vman = rd("video_manifest.csv")

# ---------------------------------------------------------------- 학습 구성 재계산 + 로그 대조
OT, NT = sel(old, split="train"), sel(new, split="train")


def comp(new_repeat=4, drop=(), indep_ids=(), t1v=None, t1r=(), more=False, use_old=True):
    """→ (서로 다른 이미지 수, 반복 포함 수) 클래스별"""
    o = [r for r in OT if r["label"] not in drop] if use_old else []
    n = [r for r in NT if r["label"] not in drop]
    u, w = add(cnt(o), cnt(n)), add(cnt(o), cnt(n, new_repeat))
    if indep_ids:
        for sid in indep_ids:
            a, b = stride2(sel(indep, student_id=sid))
            u, w = add(u, cnt(a), cnt(b)), add(w, cnt(a), cnt(b))
    if t1v:
        a, b = stride2(sel(t1[t1v], video=list(t1r)))
        u, w = add(u, cnt(a), cnt(b)), add(w, cnt(a), cnt(b, 4))
    if more:
        a, b = sel(ext2, label="normal"), [r for r in ext2 if r["label"] != "normal"]
        u, w = add(u, cnt(a), cnt(b)), add(w, cnt(a), cnt(b, 4))
    return u, w


E5 = ["e01", "e02", "e03", "e04", "e05"]
R4 = ("r0b", "r1", "r2", "r6")
COMP = [  # (모델, 데이터 설명, 비고, 구성, 대조할 로그)
    ("Stage 5 (s5_*, 9개 구조)", "기존 train", "Stage 1~4 는 같은 이미지의 클래스 일부만 사용", (cnt(OT), cnt(OT)), None),
    ("N01 · N02 · N07~N10", "공개 교실 영상 train", "", comp(1, use_old=False), "v2/logs/N01_convnext_new.log"),
    ("N04 · N05 · N12", "기존 + 공개 교실 영상", "", comp(1), "v2/logs/N04_convnext_oldnew.log"),
    ("N13~N18 · N20 · N21", "기존 + 공개 교실 영상 ×4", "N16 = 이전 최종 모델", comp(4), "v2/logs/N16_convnext_ft_s5_crop224_r4.log"),
    ("E00~E04", "위와 같음", "E02b_c · E02b_v = 현재 최종 final_v3", comp(4), "v3/logs/E02b_c_384.log"),
    ("E08 lo4", "+ 5인 교실 영상 (e04 제외)", "불채택", comp(4, indep_ids=["e01", "e02", "e03", "e05"]), "v3/logs/E08_c_384_lo4.log"),
    ("E08 all", "+ 5인 교실 영상 5명", "final_v4 후보, 불채택", comp(4, indep_ids=E5), "v3/logs/E08_c_384_all.log"),
    ("E09", "+ T1 r0b·r1·r2·r6 (t1)", "라벨 오류로 무효", comp(4, t1v="t1", t1r=R4), "v3/logs/E09_c_384_t1.log"),
    ("E09b", "+ T1 r0b·r1·r2·r6 (t1v2)", "1에폭 도중 중단, 완성 모델 없음", comp(4, t1v="t1v2", t1r=R4), "v3/logs/E09b_c_384_t1v2.log"),
    ("E10", "+ 외부 2종 검수분", "불채택", comp(4, more=True), "v3/logs/E10_c_384_ext2.log"),
    ("E11", "기존 쪽지 제외 + T1 r0b·r1·r6 (t1v3)", "불채택", comp(4, ("note",), t1v="t1v3", t1r=("r0b", "r1", "r6")), "v3/logs/E11_c_384_t1note.log"),
    ("E12", "기존 쪽지 제외 + T1 r0b·r1·r2·r6 (t1v5)", "불채택", comp(4, ("note",), t1v="t1v5", t1r=R4), "v3/logs/E12_c_384_t1v5.log"),
]
for name, _, _, (u, w), log in COMP:
    if log:
        txt = open(R(os.path.join(ROOT, "models", log)), encoding="utf-8").read()
        got = eval(re.search(r"train=(\[[\d, ]+\])", txt)[1])  # noqa: S307 - 우리 로그의 정수 목록
        assert got == w, (name, "로그", got, "재계산", w)

# ---------------------------------------------------------------- 겹침 점검
ov = [r for r in old if re.search(r"IMG_(3485|4719|9313)_MOV", r["path"])]
ov_tr, ov_va = sel(ov, split="train"), sel(ov, split="val")
assert len(ov) == len(ov_tr) + len(ov_va)
assert {re.search(r"IMG_\d+", r["path"])[0] for r in ov_tr} == {"IMG_4719"} and {re.search(r"IMG_\d+", r["path"])[0] for r in ov_va} == {"IMG_3485"}


def nkey(f):
    s = re.sub(r"\.(jpg|jpeg|png)$", "", os.path.basename(f).lower())
    s = re.sub(r"\.rf\.[0-9a-f]+$", "", s)
    s = re.sub(r"^\d\d_(?=[a-z])", "", s)
    s = re.sub(r"(_jpg|_png|_jpeg)(_\d+)?$", "", s)
    return re.sub(r"(-copy|_\d)+$", "", s)


okeys = collections.defaultdict(list)
for r in old:
    okeys[nkey(r["path"])].append(r)
dup2 = [r for r in ext2 if nkey(r["file"]) in okeys]
dup2_src = {nkey(r["file"]) for r in dup2}
assert all(r["split"] == "train" for k in dup2_src for r in okeys[k])

# ---------------------------------------------------------------- HTML
f_ = lambda n: f"{n:,}" if n else "<span class=z>0</span>"


def table(head, rows, cls="", txt=(0,)):
    h = "".join(f"<th{' class=t' if i in txt else ''}>{x}</th>" for i, x in enumerate(head))
    b = "".join("<tr>" + "".join(f"<td{' class=t' if i in txt else ''}>{f_(x) if isinstance(x, int) else x}</td>" for i, x in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="wrap"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def classes(rows, first="구분"):
    """rows = [(이름, counts)]"""
    return table([first, *KO, "합계"], [(n, *c, f"<b>{sum(c):,}</b>") for n, c in rows])


def kv(*items):
    return "<dl>" + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in items) + "</dl>"


def med(rows, k="box_h"):
    v = [int(r[k]) for r in rows]
    return f"중앙값 {statistics.median(v):.0f}px ({min(v)}~{max(v)})"


files = {c: len([f for f in rlistdir(f"{S}/images/{c}") if f.lower().endswith((".jpg", ".jpeg", ".png"))]) for c in C}
raw = [files[c] for c in C]
extb = collections.Counter(r["y"] for r in ext)
extv = collections.Counter(r["video"].replace("_MOV", "") for r in ext)
by = lambda rows, k, v: cnt(sel(rows, **{k: v}))
T5, T6 = t1["t1v5"], t1["t1v6"]
RN = {"r0b": "r0b 기준 자세", "r1": "r1 정상·부정 1", "r2": "r2 정상·부정 2", "r3": "r3 정상·부정 3", "r6": "r6 자유 정상"}

TR, SE, EV, NO = '<b class="p tr">학습</b>', '<b class="p se">선정</b>', '<b class="p ev">평가</b>', '<span class=z>–</span>'
sub = lambda a, b: f"{a}<br><small>{b}</small>"
matrix = table(
    ["데이터", "Stage 1~5", "N 계열 (v2)", "E00~E04<br>(final_v3)", "E08", "E09 · E09b", "E10", "E11", "E12"],
    [
        ("D1 기존 train", TR, sub(TR, "신규만 쓴 실험 제외"), TR, TR, TR, TR, sub(TR, "쪽지 제외"), sub(TR, "쪽지 제외")),
        ("D1 기존 val", SE, sub(EV, "참고"), sub(SE, "하한 조건"), *[sub(EV, "참고")] * 5),
        ("D1 기존 test", sub(EV, "Stage 5 의 c. · v."), EV, *[sub(EV, "참고")] * 6),
        ("D2 공개 교실 영상 train", NO, *[TR] * 7),
        ("D2 val (P34)", sub(EV, "Stage 5 의 c. · v."), *[SE] * 7),
        ("D2 test (P56)", sub(EV, "Stage 5 의 c. · v."), EV, *[SE] * 6),
        ("D2-진단 클립 크롭", sub(EV, "진단"), *[NO] * 7),
        ("D2-연속 프레임", NO, NO, SE, SE, *[NO] * 4),
        ("D3 외부 교실 (이진)", sub(EV, "Stage 5 의 c."), EV, sub(SE, "하한 조건"), *[sub(EV, "참고")] * 5),
        ("D4 5인 교실 영상", NO, sub(EV, "N16 · N18"), EV, TR, *[NO] * 4),
        ("D5 외부 2종 검수분", NO, NO, NO, NO, NO, TR, NO, NO),
        ("D6 T1 촬영본", NO, NO, sub(EV, "final_v3"), sub(EV, "final_v4"), sub(TR, "r3 는 평가"), EV, sub(TR, "r2 · r3 는 평가"), sub(TR, "r3 는 평가")),
        ("D7 새 인물 2라운드", NO, NO, sub(EV, "final_v3"), NO, NO, NO, NO, EV),
    ], "mx")

CSS = """
:root{--bg:#fafaf8;--fg:#1d1f21;--mut:#62666b;--line:#dcddda;--card:#fff;--tr:#1c5fb0;--se:#8a5a00;--ev:#1f6f43;--warn:#a13224;--head:#f0f0ec}
@media(prefers-color-scheme:dark){:root{--bg:#141516;--fg:#e9e9e6;--mut:#a0a4a8;--line:#34373a;--card:#1b1d1f;--tr:#7db2f2;--se:#e0b35a;--ev:#77c798;--warn:#f0988b;--head:#232628}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.7 system-ui,-apple-system,"Apple SD Gothic Neo","Malgun Gothic",sans-serif;word-break:keep-all;overflow-wrap:anywhere}
main{max-width:1060px;margin:0 auto;padding:44px 24px 90px}h1{font-size:27px;line-height:1.3;margin:0 0 4px}h2{font-size:20px;margin:52px 0 8px;padding-top:14px;border-top:2px solid var(--fg)}
h3{font-size:16.5px;margin:36px 0 6px}p{margin:8px 0;max-width:78ch}.mut,small{color:var(--mut)}small{font-size:12px}ul,ol{padding-left:22px;max-width:80ch}li{margin:6px 0}
.wrap{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;width:100%;font-size:13.5px;background:var(--card)}th,td{border-bottom:1px solid var(--line);padding:7px 10px;text-align:right;vertical-align:top;font-variant-numeric:tabular-nums;white-space:nowrap}
th{background:var(--head);font-size:12.5px}th.t,td.t{text-align:left}td.l,.long td.t{white-space:normal;min-width:110px}.cp td.t{white-space:normal;min-width:120px}.cp th,.cp td{padding:7px 8px}.mx td,.mx th{text-align:center;line-height:1.35}.mx td.t,.mx th.t{text-align:left}.mx small{white-space:normal;display:inline-block;max-width:92px}
.p{font-weight:650}.tr{color:var(--tr)}.se{color:var(--se)}.ev{color:var(--ev)}.z{color:var(--mut);opacity:.65}
dl{display:grid;grid-template-columns:92px 1fr;gap:4px 14px;margin:10px 0;font-size:14px}dt{color:var(--mut)}dd{margin:0}code{font:12.5px ui-monospace,Menlo,monospace;background:var(--head);padding:1px 4px;border-radius:3px}
.warn{border:1px solid var(--warn);padding:12px 18px;margin:18px 0;background:var(--card);border-radius:6px}.warn b:first-child{color:var(--warn)}a{color:var(--tr)}
@media(max-width:640px){main{padding:28px 16px 60px}dl{grid-template-columns:1fr;gap:0}dd{margin-bottom:8px}}
@media print{body{background:#fff}h3,tr{break-after:avoid;break-inside:avoid}}
"""
u3, w3 = COMP[4][3]
H = []
H.append(f"""<h1>시험 응시자 행동 인식 모델 데이터 명세서</h1>
<p class="mut">2026-12-16 기준 · 정상, 쪽지, 건네기, 두리번거리기, 휴대폰 5개 클래스 · 사람 단위 이미지 분류</p>
<p>모델의 학습, 선정, 평가에 쓴 모든 데이터의 출처, 수량, 라벨 방법, 분할과 한계를 정리한 문서입니다.
현재 최종 모델 <b>final_v3</b> 는 D1 과 D2 의 train 이미지 <b>{sum(u3):,}장</b>으로 학습했습니다. D2 는 4번씩 반복해 한 에폭에 {sum(w3):,}장이 들어갑니다.
D4 · D5 · D6 을 추가해 다시 학습한 모델(E08~E12)은 모두 채택하지 않았습니다.</p>
<div class="warn"><b>먼저 확인할 점.</b> D3(외부 교실 평가셋)은 지금까지 학습에 쓰지 않은 독립 데이터로 기록돼 있었지만, D1 에 같은 영상에서 잘라 낸 이미지가 {len(ov)}장 들어 있습니다(train {len(ov_tr)}, val {len(ov_va)}).
D3 결과를 처음 보는 교실의 성능으로 인용하면 안 됩니다. 자세한 내용은 <a href="#issues">5장</a>에 있습니다.</div>""")

H.append("<h2>1. 전체 구성</h2>")
H.append(table(["데이터", "출처", "인원", "라벨된 수량", "용도"], [
    ("D1 기존 인터넷 이미지", "여러 공개 데이터와 스톡 이미지 혼합", "미상", f"{len(old):,}장", "학습 · 선정 · 평가"),
    ("D2 공개 교실 영상", "Hashemite University 부정행위 영상 37개", "8명", f"{len(new):,}장", "학습 · 선정 · 평가"),
    ("D3 외부 교실 (이진)", "Roboflow Exam Normal Behavior v1", "프레임당 10~18명", "10,201 박스", "평가 · 선정 보조"),
    ("D4 5인 교실 영상", "직접 촬영, 영상 1개", "5명", f"{len(ilab):,}장", "평가 → 12-14 부터 학습"),
    ("D5 외부 2종 검수분", "Roboflow Student Cheating · CheatingDetection", "미상", f"{len(ext2):,}장", "학습 (E10 만)"),
    ("D6 T1 촬영본", "직접 촬영, 영상 5개 사용", "4명", f"{len(T6):,}장", "학습 · 같은 인물 평가"),
    ("D7 새 인물 2라운드", "직접 촬영, 영상 1개", "5명", f"{len(evr):,}장", "평가 전용"),
], "long", (0, 1, 2, 4)))
H.append("""<p>D2 원본 영상에서는 위 593장 외에 진단용 크롭과 연속 프레임 크롭도 만들었습니다(3장 D2 참고). D6 수량은 최신 라벨(t1v6) 기준입니다.</p>
<h3>어느 모델에 무엇을 썼나</h3>
<p>‘선정’은 체크포인트, 설정, 앙상블 가중치를 고르거나 채택 조건으로 쓴 경우입니다. 선정에 쓴 데이터의 점수는 독립 평가 결과가 아닙니다.</p>""" + matrix)

H.append("<h2>2. 클래스와 라벨 기준</h2>")
H.append(table(["클래스", "라벨 기준", "헷갈리기 쉬운 정상 행동"], [
    ("정상 <code>normal</code>", "시선이 본인 시험지, 책상 또는 정면을 향하고 다른 물체나 주고받는 동작이 없음", "턱 괴기, 머리 만지기, 스트레칭, 물 마시기"),
    ("쪽지 <code>note</code>", "시험지가 아닌 작은 종이, 메모, 손바닥 글씨를 보거나 쥐고 있음", "본인 시험지를 들거나 넘기기"),
    ("건네기 <code>passing</code>", "옆이나 뒤 사람 쪽으로 팔을 뻗어 종이나 물체를 주고받음", "기지개, 손 들기, 책상 정리"),
    ("두리번거리기 <code>looking_around</code>", "고개나 상체가 다른 응시자 쪽으로 크게 돌아감", "생각하며 위나 정면 보기"),
    ("휴대폰 <code>phone_use</code>", "손, 무릎, 책상 위의 휴대폰을 보거나 조작함", "지우개나 계산기 사용"),
], "long", (0, 1, 2)))
H.append("""<ul><li>한 이미지에 라벨은 하나입니다. 두 행동이 동시에 일어나는 장면은 표현하지 못합니다.</li>
<li>D6 과 D7 에서는 휴대폰이나 쪽지를 보는 행동임을 알고 있으면 <b>물체가 화면에 보이지 않아도</b> 해당 클래스로 라벨하고 <code>confidence=low</code> 로 표시합니다.</li>
<li>5개 클래스에 없는 부정 행동(귀 만지기, 옷 속에 손 넣기, 책상 아래 손, 자리 비움 등)과 불명확한 구간은 정상으로 넣지 않고 제외합니다.</li>
<li>예외로 D3 은 cheating / not_cheating 이진 라벨입니다. 모델의 경고 4개 클래스를 묶어 비교합니다.</li></ul>
<h3>공통 전처리</h3>
<p>사람 검출기(Faster R-CNN R50-FPN v2, COCO)로 찾은 상자에 좌우 25%, 위 12%, 아래 8% 여백을 더해 자르고, 비율을 유지한 채 정사각형(224, 384 또는 448px)에 맞춥니다.
Stage 1~5 와 N01 · N02 · N04 · N05 · N08 은 사람 크롭 없이 원본을 사용했습니다. 증강(축소, 흑백, 무작위 자르기, 좌우 반전, 회전, 색 변화, 흐림, 일부 지우기)은 학습에만 적용합니다.</p>""")

H.append("<h2>3. 데이터별 명세</h2>")
H.append("<h3>D1. 기존 인터넷 이미지</h3>" + kv(
    ("위치", "<code>sj-data/images/&lt;클래스&gt;/</code>, 분할 <code>sj-data/splits.csv</code>, 원본 <code>sj-data/sj-image/</code>"),
    ("출처", "공개 데이터셋, 영상 프레임, 스톡 이미지가 섞여 있습니다. 파일명으로 보아 베트남과 인도네시아 자료가 많고, 휴대폰은 Roboflow 내보내기입니다. <b>개별 출처 주소와 라이선스 기록은 없습니다.</b>"),
    ("형식", "사람 단위로 이미 잘린 이미지, 크기 중앙값 248×357px (건네기 추가 전 2,682장 기준)"),
    ("라벨", "원본 폴더 이름을 따름"),
    ("정제", f"{sum(raw):,}장에서 완전 중복, 클래스 간 거의 같은 이미지, 이어폰 의심, 짧은 변 32px 미만, 분할 충돌을 빼고 {len(old):,}장 사용"),
    ("분할", "같은 영상이나 연속 촬영으로 보이는 이미지를 한 그룹으로 묶어 그룹 단위로 분할 (seed 42)")))
H.append(classes([("수집", raw)] + [(s, by(old, "split", s)) for s in ("train", "val", "test")] + [("사용 합계", cnt(old))]))
H.append("<p>한계: 클래스마다 출처와 화질이 다릅니다. 휴대폰 이미지는 크기가 작고(64px 미만 112장이 모두 휴대폰), 흑백 이미지 92장은 모두 두리번입니다. 모델이 행동 대신 화질이나 출처를 배울 위험이 있습니다. 건네기에는 필기로만 보이는 프레임 등 라벨 오류도 남아 있습니다.</p>")

pairs = [("P12", "train"), ("P78", "train"), ("P34", "val"), ("P56", "test")]
H.append("<h3>D2. 공개 교실 영상 (Hashemite University)</h3>" + kv(
    ("위치", "이미지 <code>sj-data/new_images/</code>, 분할 <code>sj-data/new_splits.csv</code>, 원본 영상 <code>sj-data/sj-image/Dataset_cheating/</code>"),
    ("촬영", "교실 1곳, Canon 70D, 약 3m 거리, 1920×1080, 24fps. 영상 37개, 개당 약 5~14초. 8명(여 4, 남 4)이 2명씩 짝지어 촬영"),
    ("형식", "한 사람이 중심인 반쪽 화면 크롭, 크기 중앙값 약 1130×920px"),
    ("라벨", "영상별 행동을 참고해 프레임 단위로 라벨링"),
    ("분할", "짝 단위. 같은 사람과 같은 영상이 두 분할에 걸치지 않습니다.")))
H.append(classes([(f"{p} → {s}", by(new, "pair", p)) for p, s in pairs] + [("합계", cnt(new))], "짝 → 분할"))
ts = [("연속 프레임 P34", by(seq, "split", "val")), ("연속 프레임 P56", by(seq, "split", "test"))]
act = collections.Counter(r["activity"] for r in vman)
H.append(f"<p>같은 영상 37개에서 만든 보조 데이터 두 가지입니다.</p>" + classes([("진단용 클립 크롭", [act[c] for c in C])] + ts))
H.append("""<ul><li><b>진단용 클립 크롭</b> (<code>sj-data/video_frames/</code>): 영상 하나에 라벨 하나를 붙인 것이라, 행동이 없는 프레임에도 부정 라벨이 붙어 있습니다. Stage 모델의 진단에만 썼습니다.</li>
<li><b>연속 프레임 크롭</b> (<code>v3_cache/seq_index.csv</code>): 시간 순 크롭으로 연속 프레임 판정 시간을 정하는 데 썼습니다. 이미지 파일이 프로젝트 밖 <code>~/Desktop/sj-data/output/</code> 에 있어 그 폴더를 옮기면 재현할 수 없습니다.</li></ul>
<p>한계: 학습 인물이 4명뿐이고 교실과 카메라가 하나입니다. P56 은 N 계열의 test 였으나 E00 부터 선정에 쓰여 더 이상 test 가 아닙니다.</p>""")

H.append("<h3>D3. 외부 교실 이진 라벨 (Exam Normal Behavior v1)</h3>" + kv(
    ("위치", "<code>sj-data/Exam Normal Behavior.v1i.yolov8 (1)/</code>, 선정용 표본 <code>v3_cache/ext_index.csv</code>"),
    ("출처", "Roboflow 작업공간 <code>-ehgir</code>, 라이선스 <b>Private</b> 로 표기"),
    ("형식", "교실 전체 프레임 800장, 영상 3개 (IMG_3485 86장, IMG_4719 439장, IMG_9313 275장). IMG_9313 은 3840×2160, 나머지는 1920×1080"),
    ("라벨", "사람 상자 10,201개: cheating 675, not_cheating 9,526"),
    ("사용", f"N 계열은 전체 상자로 평가. v3 부터는 cheating 전부와 무작위 not_cheating 을 합친 {len(ext):,}개 표본 사용 (cheating {extb['1']}, not_cheating {extb['0']:,})")))
H.append(f"<p>한계: D1 과 원본 영상이 겹칩니다(5장). 세 영상이 같은 반이라 인물도 겹치고, cheating 의 정의가 우리 4개 행동과 다릅니다.</p>")

hi, md = sel(ilab, confidence="high"), sel(ilab, confidence="medium")
H.append("<h3>D4. 5인 교실 영상 (이전 독립 평가셋)</h3>" + kv(
    ("위치", "<code>sj-data/independent_eval/</code>, 원본 영상 <code>../sj-data/독립평가셋/부정행위 영상 (1).mov</code>"),
    ("촬영", "직접 촬영, 교실 고정 카메라, 1620×1080, 30fps, 337초. 5명(e01~e05)"),
    ("형식", f"초당 2장의 사람 크롭. 사람 상자 높이 {med(indep)}"),
    ("라벨", f"시각 구간표(<code>segments.csv</code>)로 라벨. 확실 {len(hi):,}장, 중간 {len(md):,}장. 구간 경계 ±0.5초와 불명확 구간 등 324장 제외"),
    ("사용", f"final_v3 선정을 고정한 뒤 평가. <b>2026-12-14 부터 학습 데이터로 전환</b>해 E08 에 사용했고, 검출에 실패한 1장을 뺀 {len(indep):,}장에서 정상은 2장 중 1장만 썼습니다.")))
H.append(classes([(e, by(ilab, "student_id", e)) for e in E5] + [("합계", cnt(ilab)), ("이 중 확실 라벨", cnt(hi))], "인물"))
H.append("<p>한계: 쪽지 148장 중 108장, 휴대폰 403장 중 242장이 e05 한 명입니다. 확실한 건네기는 2장뿐입니다. E08 이후 모델에는 독립 평가로 쓸 수 없습니다.</p>")

H.append("<h3>D5. 외부 데이터 2종 검수분</h3>" + kv(
    ("위치", "<code>v3_cache/ext2_index.csv</code>, 검수 기록 <code>sj-data/ext2/</code>"),
    ("출처", '<a href="https://universe.roboflow.com/computer-vision-gl7yn/student-cheating-itih7/dataset/2">Student Cheating v2</a> (SC, 970장), <a href="https://universe.roboflow.com/yolov8cheatingdetection/cheatingdetection-cojs9/dataset/1">CheatingDetection v1</a> (CD, 582장). 둘 다 CC BY 4.0'),
    ("정제", "변형본을 빼면 원본 381장, 근접 중복 7장을 더 빼 374장. 사람 크롭 641장을 모두 눈으로 검수해 329장을 제외"),
    ("라벨", "원본 라벨을 5개 클래스로 대응한 뒤 검수 (1장 수정)"),
    ("분할", "받은 분할은 같은 원본의 변형본이 여러 분할에 걸쳐 있어 쓰지 않고, 전부 학습에 사용")))
H.append(classes([("SC", by(ext2, "source", "SC")), ("CD", by(ext2, "source", "CD")), ("합계", cnt(ext2))], "출처"))
H.append("<p>한계: 두리번 115장 중 111장이 SC 에서 왔고, 가장 필요한 쪽지와 건네기는 5장과 3장뿐입니다. 화질과 시점도 교실 고정 카메라와 다릅니다.</p>")

H.append("<h3>D6. T1 촬영본</h3>" + kv(
    ("위치", "영상 <code>sj-data/추가 촬영본/</code>, 구간 라벨 <code>sj-data/t1_train/segments*.csv</code>, 크롭 <code>v3_cache/t1*/</code>"),
    ("촬영", "2026-12-14 수령. 직접 촬영, 교실 고정 카메라 1대, 1920×1080, 30fps. 4명(A~D), 대본이 있는 연기"),
    ("영상", "r0b 146초, r1 251초, r2 254초, r3 252초, r6 300초. <code>0_기준자세1.mp4</code>(349초)는 r6 과 같은 촬영분이라 사용하지 않음"),
    ("형식", f"부정 구간 초당 5장(긴 구간 일부 2.5장), 정상 2초에 1장. 사람 상자 높이 {med(T6)}"),
    ("라벨", "r1 · r2 는 촬영 측 정답표, r3 는 큐시트와 확인 질문을 영상과 대조. 구간 앞뒤 0.4초 제외")))
H.append(classes([(RN[v], by(T6, "video", v)) for v in RN] + [("합계", cnt(T6))], "영상 (t1v6)"))
H.append(classes([(p, by(T6, "student_id", p)) for p in "ABCD"], "인물 (t1v6)"))
H.append("<p>라벨은 다섯 번 고쳐 여섯 버전이 있고, 버전마다 쓰인 모델이 다릅니다. 이전 버전은 모두 보존돼 있습니다.</p>")
VN = {"t1": ("최초 라벨 (영상만 보고 작성)", "E09 학습 (무효)"), "t1v2": ("r1 의 C 수정", "E09b 학습 (중단), E10 평가"), "t1v3": ("r1 정답표 전체 반영", "E11 학습 · 평가"),
      "t1v4": ("r2 정답표 반영", "재평가만"), "t1v5": ("안 보이는 휴대폰 · 쪽지 포함", "E12 학습"), "t1v6": ("r3 제외 구간 추가", "E12 · final_v3 의 r3 평가")}
H.append(table(["버전", "바뀐 점", "사용", *KO, "합계"], [(k, *VN[k], *cnt(t1[k]), len(t1[k])) for k in VN], "", (0, 1, 2)))
lowp = len([r for r in T6 if r["label"] == "phone_use" and r["confidence"] == "low"])
assert lowp == cnt(T6)[4]
H.append(f"<p>한계: 휴대폰 {lowp}장은 <b>모두 기기가 보이지 않는</b> 장면입니다. 쪽지 {cnt(T6)[1]}장 중 {by(T6, 'student_id', 'A')[1]}장, 두리번 {cnt(T6)[3]}장 중 {by(T6, 'student_id', 'A')[3]}장이 A 한 명이며, 실제로 E11 · E12 는 r3 에서 A 를 쪽지로 잘못 판정하는 경향을 보였습니다. r3 는 전체 정답표가 없습니다.</p>")

lowe = cnt(sel(evr, confidence="low"))
H.append("<h3>D7. 새 인물 2라운드 (평가 전용)</h3>" + kv(
    ("위치", "영상 <code>../sj-data/독립평가셋/2라운드.mp4</code>, 라벨 <code>sj-data/eval_r2/segments_v2.csv</code>, 크롭 <code>v3_cache/evr2v2_index.csv</code>"),
    ("촬영", "직접 촬영, 1920×1080, 30fps, 128.6초. 기록상 학습에 없는 5명(s1~s5). 교실과 카메라 위치는 T1 과 같아 보입니다."),
    ("형식", f"샘플링은 D6 과 같음. 사람 상자 높이 {med(evr)}"),
    ("라벨", f"촬영 측 정답표에 영상으로 시작과 끝을 맞춤(v2). 예측 전에 만든 임시 라벨 v1({len(evr1)}장)은 v2 로 대체"),
    ("사용", "final_v3 와 E12 의 평가에만 사용. <b>학습이나 모델 선정에 쓰지 않습니다.</b>")))
H.append(classes([(f"s{i}", by(evr, "student_id", f"s{i}")) for i in range(1, 6)] + [("합계", cnt(evr)), ("이 중 물체가 안 보임 (low)", lowe)], "인물"))
H.append("<p>한계: 휴대폰 32장은 모두 s2 의 한 구간이며 기기가 보이지 않습니다. 사람 검출에 실패한 14장(건네기 12장 포함)이 빠져 있습니다. 새 인물 평가일 뿐 새 장소 평가는 아닙니다.</p>")

H.append("<h2>4. 모델별 학습 구성</h2><p>‘이미지’는 서로 다른 학습 이미지 수, 클래스별 수치는 반복을 포함해 한 에폭에 들어가는 수입니다. N13 이후 D2 는 전체를 4번, D5 · D6 은 부정 행동만 4번 반복했고, D4 · D6 의 정상은 2장 중 1장만 썼습니다.</p>")
H.append(table(["모델", "학습 데이터", "이미지", *KO, "합계", "비고"], [(n, d, sum(u), *w, sum(w), b or NO) for n, d, b, (u, w), _ in COMP], "cp", (0, 1, 9)))
H.append("<p>ConvNeXt-T 와 ViT-S 는 ImageNet 사전학습 가중치에서 시작했습니다. E 계열 모델은 모두 Stage 5 가중치에서 이어 학습했으므로, 표에서 뺀 기존 쪽지 이미지도 E11 · E12 의 시작 가중치에는 반영돼 있습니다.</p>")

H.append(f"""<h2 id="issues">5. 사용할 때 주의할 점</h2><ol>
<li><b>D3 은 독립 평가셋이 아닙니다.</b> D1 의 {len(ov)}장이 D3 과 같은 영상에서 나왔습니다. IMG_4719 에서 온 {len(ov_tr)}장은 train(정상 {cnt(ov_tr)[0]}, 두리번 {cnt(ov_tr)[3]}), IMG_3485 에서 온 {len(ov_va)}장은 val(정상 {cnt(ov_va)[0]}, 두리번 {cnt(ov_va)[3]})에 있습니다.
파일명이 같고, 표본을 전체 프레임과 나란히 놓아 교실과 학생이 같은 것을 확인했습니다. 사람만 잘라 낸 이미지라 이미지 해시 비교로는 드러나지 않았습니다. IMG_9313 에서 온 이미지는 찾지 못했지만 같은 반 영상입니다.
D1 로 학습한 모든 모델의 D3 점수가 영향을 받으며, 영향의 크기는 측정하지 않았습니다.</li>
<li><b>D5 에도 D1 과 같은 촬영분이 있는 것으로 보입니다.</b> 검수분 {len(ext2)}장 중 {len(dup2)}장(원본 {len(dup2_src)}개)의 원본 파일명(촬영 시각이 들어간 연속 촬영 이름)이 D1 train 과 같습니다. 이미지끼리 대조하지는 않았습니다. 양쪽 다 학습용이라 평가에는 영향이 없지만 ‘기존 데이터와 중복 0건’이라는 기록은 다시 확인해야 합니다.</li>
<li><b>새 인물 평가로 쓸 수 있는 데이터는 D7 하나입니다.</b> 영상 1개, 5명, 같은 교실이므로 다른 장소의 성능은 알 수 없습니다.</li>
<li><b>같은 영상의 연속 프레임은 서로 독립적인 표본이 아닙니다.</b> D4 · D6 · D7 은 장수가 많아 보여도 실제 행동 구간은 몇 개에서 몇십 개입니다.</li>
<li><b>라이선스를 확인해야 합니다.</b> D1 은 출처와 이용 조건 기록이 없고, D3 은 Private 입니다. D2 의 README 에는 연구 활용 취지만 있고 라이선스 조항이 없습니다. D5 는 사용 시 출처를 표시해야 합니다(CC BY 4.0).</li>
<li><b>얼굴이 식별되는 영상입니다.</b> D3 에는 교복을 입은 학생들이 나오고, D4 의 <code>students.csv</code> 와 생성 스크립트에는 참가자 이름이 있습니다. 외부에 공유하기 전에 이름을 지우고 참가자 동의 범위를 확인해야 합니다. 이 문서에는 이름을 적지 않았습니다.</li></ol>""")

H.append("<h2>6. 보관 중이지만 쓰지 않은 데이터</h2>" + table(["파일", "내용", "쓰지 않은 이유"], [
    ("독립평가셋/0라운드.mp4", "64초, 1920×1080", "평가 사용이 승인되지 않음"),
    ("독립평가셋/3라운드.mp4 · 4라운드.mp4", "214초 · 176초, 1920×1080", "정답표는 받았으나 평가 범위가 2라운드로 한정됨"),
    ("추가 촬영본/0_기준자세1.mp4", "349초", "r6 과 같은 촬영분"),
    ("sj-data/images/reach_out/", f"{len(rlistdir(S + '/images/reach_out'))}개 파일", "D1 건네기(passing)의 원본 사본"),
], "long", (0, 1, 2)))
H.append("<p>T1 의 4라운드와 5라운드 영상은 아직 프로젝트 폴더에 없습니다.</p>")

H.append("<h2>7. 라벨 파일 형식</h2>" + table(["파일", "한 행", "주요 열"], [
    ("splits.csv", "D1 이미지 1장", "path, label, group(분할 그룹), split, w, h"),
    ("new_splits.csv", "D2 이미지 1장", "path, label, video, subject, pair, side, frame, t_ms, split"),
    ("segments*.csv (D6 · D7)", "사람 1명의 행동 구간 1개", "video, person, start_s, end_s, label(5개 클래스 또는 exclude), confidence, cue, note"),
    ("independent_eval/labels.csv", "D4 크롭 1장", "file, student_id, label, confidence, time_s, x1~y2(사람 상자), occlusion"),
    ("v3_cache/*_index.csv", "크롭 1장", "path, label, student_id, confidence, x0~y1(크롭 안의 사람 상자), box_h. ext 는 label 대신 y(1=cheating)"),
], "long", (0, 1, 2)))
H.append("<p class=mut>위치는 따로 적지 않으면 <code>sj-model/</code> 기준이며 <code>v3_cache/</code> 는 <code>sj-data/v3_cache/</code> 입니다. 장수는 분할 및 인덱스 파일에서 집계했고, 학습 구성은 학습 로그와 일치함을 확인했습니다. 정제 과정과 사용 이력은 <code>notes.md</code> 와 <code>models/v3/PROTOCOL.md</code> 를 따랐습니다. 다시 만들려면 <code>reports/make_data_spec.py</code> 를 실행하세요.</p>")

out = os.path.join(ROOT, "reports", "data_specification.html")
with open(R(out), "w", encoding="utf-8") as fp:
    fp.write(f'<!DOCTYPE html>\n<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>데이터 명세서 — 시험 응시자 행동 인식</title><style>{CSS}</style></head><body><main>' + "\n".join(H) + "</main></body></html>\n")
print("OK", out, "| final_v3", sum(u3), sum(w3), "| D3 겹침", len(ov_tr), len(ov_va), "| D5 겹침", len(dup2), len(dup2_src))

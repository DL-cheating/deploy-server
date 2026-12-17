"""통합 백엔드 행동별 채점 (보고서용). 규칙은 결과 보기 전에 고정 — 기준값 조정에 쓰지 않음.
- 최종 성능 = test3 + test4 (기준 조정에 안 쓴 영상). 부정행위5인 = 개발 중 본 영상 → 참고
- 정답 줄: 한 시각만 있으면 3초. 겹침 허용 ±1.5초 (cj 공식 채점과 같음)
- 귀 ear_touch      : 종류 ear. 정밀도도 ear 와 겹쳐야
- 기울기 tilt       : 종류 tilt. 정밀도는 tilt 또는 cheat 와 겹치면 (cj 공식 규칙, 12/11 결정)
- 손 책상 아래      : cheat/tilt 줄 중 설명에 손 + (밑|아래|내리) ('내려다' 제외)  ※ 12/16 확인 채점 때 고정한 규칙
- 자리 비움         : 종류 leave
- 안경              : 재현율 = 설명에 '안경 벗/낌/끼', 정밀도 = '안경' 들어간 줄과 겹치면
- 손 내리고 숙임 (cj+jh 합친 경고): 재현율 = 휴대폰 정답, 정밀도 = other 아닌 정답 아무거나와 겹치면
- sj 4종 (other 제외): 휴대폰 '폰' / 쪽지 '쪽지' / 건네기 '건네|받음|전달' / 두리번 '옆사람|둘러|뒤돌아|훔쳐|고개 돌려|두리번'
사용: python score_all.py <프로젝트 폴더> [sj 접미사 _sjsig|_sj]  → 표 출력 + main/outputs/_score_report.csv
"""
import csv, re, sys
from pathlib import Path

ROOT = Path(sys.argv[1]); SJ = sys.argv[2] if len(sys.argv) > 2 else "_sjsig"
ANS = ROOT / "cj-dl/cj-eval/answers"; OUT = ROOT / "main/outputs"
VIDEOS = [("T1_test3", "T1_test3.txt", "시험"), ("T1_test4", "T1_test4.txt", "시험"), ("부정행위5인", "부정행위 영상.txt", "참고")]


def sec(x):
    m, s = x.strip().split(":") if ":" in x else ("0", x)
    return int(m) * 60 + float(s)


def answers(f):
    out = []
    for l in open(ANS / f, encoding="utf-8"):
        if l.startswith("#") or l.count("|") < 3:
            continue
        seat, tm, kind, desc = [p.strip() for p in l.split("|")[:4]]
        a, b = (tm.split("-") + [None])[:2]
        a = sec(a); b = sec(b) if b else a + 3
        out.append(dict(seat=seat, a=a, b=b, kind=kind, desc=desc))
    return out


wrist = lambda x: x["kind"] in ("cheat", "tilt") and "손" in x["desc"] and re.search("밑|아래|내리", x["desc"]) and "내려다" not in x["desc"]
nonother = lambda pat: (lambda x: x["kind"] != "other" and re.search(pat, x["desc"]))
# (표시 이름, 담당, behaviors, 재현율 정답, 정밀도 정답)
GROUPS = [
    ("귀 만지기", "cj", ["ear_touch"], lambda x: x["kind"] == "ear", lambda x: x["kind"] == "ear"),
    ("몸 기울기", "cj", ["tilt"], lambda x: x["kind"] == "tilt", lambda x: x["kind"] in ("tilt", "cheat")),
    ("손 책상 아래", "jh", ["wrist_under_desk"], wrist, wrist),
    ("자리 비움", "jh", ["absent"], lambda x: x["kind"] == "leave", lambda x: x["kind"] == "leave"),
    ("안경 벗음·착용", "sy", ["glasses_off", "glasses_on"], lambda x: re.search("안경 ?벗|안경 ?낌|안경 ?끼", x["desc"]),
     lambda x: "안경" in x["desc"]),
    ("휴대폰 사용", "sj", ["phone_use"], nonother("폰"), nonother("폰")),
    ("쪽지", "sj", ["note"], nonother("쪽지"), nonother("쪽지")),
    ("물건 건네기", "sj", ["passing"], nonother("건네|받음|전달"), nonother("건네|받음|전달")),
    ("두리번거림", "sj", ["looking_around"], nonother("옆사람|둘러|뒤돌아|훔쳐|고개 돌려|두리번"),
     nonother("옆사람|둘러|뒤돌아|훔쳐|고개 돌려|두리번")),
    # 12/16 추가: 손 책상 아래 + 깊게 숙임 동시. 재현율은 휴대폰 정답, 정밀도는 아무 부정행위(other 제외)와 겹치면
    ("손 내리고 숙임(합친 경고)", "cj+jh", ["posture_suspect"], nonother("폰"), lambda x: x["kind"] != "other"),
]


def hit(r, a, tol=1.5):
    return r["seat_id"] == a["seat"] and float(r["start_sec"]) <= a["b"] + tol and float(r["end_sec"]) >= a["a"] - tol


def rows_of(name):
    base = [r for r in csv.DictReader(open(OUT / f"{name}_combined.csv", encoding="utf-8-sig")) if r["module"] != "sj"]
    p = OUT / f"{name}_combined{SJ}.csv"
    sj = [r for r in csv.DictReader(open(p, encoding="utf-8-sig")) if r["module"] == "sj"] if p.exists() else None
    return base, sj


res = {}          # (group, video) → (정답, 맞힌 정답, 기록, 맞은 기록) or None
for name, f, _ in VIDEOS:
    ans = answers(f)
    base, sj = rows_of(name)
    for g, mod, behs, rg, pg in GROUPS:
        if mod == "sj" and sj is None:
            res[g, name] = None; continue
        recs = [r for r in (sj if mod == "sj" else base) if r["behavior"] in behs]
        gold, pgold = [a for a in ans if rg(a)], [a for a in ans if pg(a)]
        res[g, name] = (len(gold), sum(any(hit(r, a) for r in recs) for a in gold),
                        len(recs), sum(any(hit(r, a) for a in pgold) for r in recs))


def summ(vals):
    vals = [v for v in vals if v]
    return tuple(map(sum, zip(*vals))) if vals else None


def fmt(v):
    if not v:
        return "미실행", "미실행", "-"
    g, rh, n, ph = v
    R = rh / g if g else None; P = ph / n if n else None
    F = 2 * P * R / (P + R) if R and P else (0.0 if R is not None and P is not None else None)
    rs = f"{rh}/{g} ({R:.0%})" if g else "정답 없음"
    ps = f"{ph}/{n} ({P:.0%})" if n else "기록 0건"
    return rs, ps, (f"{F:.2f}" if F is not None else "-")


hdr = ["행동", "담당", "시험 재현율 (test3+4)", "시험 정밀도", "F1", "test3 재현·정밀", "test4 재현·정밀", "참고: 부정행위5인 재현·정밀"]
table = []
for g, mod, *_ in GROUPS:
    t = summ([res[g, "T1_test3"], res[g, "T1_test4"]]) if all(res[g, v] for v in ("T1_test3", "T1_test4")) else None
    one = lambda v: " / ".join(fmt(res[g, v])[:2])
    table.append([g, mod, *fmt(t), one("T1_test3"), one("T1_test4"), one("부정행위5인")])
w = csv.writer(open(OUT / "_score_report.csv", "w", encoding="utf-8-sig", newline=""))
w.writerow(hdr); w.writerows(table)
print(f"(sj 결과: _combined{SJ}.csv)")
for row in [hdr] + table:
    print(" | ".join(row))

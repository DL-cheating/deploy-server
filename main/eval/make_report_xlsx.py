"""main/outputs/백엔드_성능지표.xlsx — 보고서·발표용 통합 백엔드 지표. score_all.py 결과(_score_report_sj단독.csv)로 만듦"""
import csv, sys
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

OUT = Path(sys.argv[1]) / "main/outputs"
rd = lambda f: list(csv.reader(open(OUT / f, encoding="utf-8-sig")))
solo = rd("_score_report_sj단독.csv")
link = rd("_score_report_sj연결.csv")
old = rd("_score_report_sj단독_휴대폰3초전.csv")   # 휴대폰 3초 기준 넣기 전 (연결 비교는 같은 조건끼리)
wb = Workbook()
H = Font(bold=True, color="FFFFFF"); HF = PatternFill("solid", fgColor="305496"); T = Font(bold=True, size=14)
thin = Side(style="thin", color="BFBFBF"); B = Border(left=thin, right=thin, top=thin, bottom=thin)


def table(ws, r0, rows, widths=None):
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = ws.cell(r0 + i, j + 1, v); c.border = B
            c.alignment = Alignment(wrap_text=True, vertical="center")
            if i == 0:
                c.font = H; c.fill = HF
    if widths:
        for j, w in enumerate(widths):
            ws.column_dimensions[chr(65 + j)].width = w
    return r0 + len(rows) + 1


def notes(ws, r, lines):
    for k, s in enumerate(lines):
        ws.cell(r + k, 1, s)


ws = wb.active; ws.title = "통합 성능 (test3+4)"
ws["A1"] = "통합 백엔드 행동별 성능 — 시험 영상 test3 + test4 (cj·jh·sy 기준 조정에 쓰지 않은 영상)"; ws["A1"].font = T
ws["A2"] = "sj 는 원래 모델 그대로(단독 판정). 마지막 열 부정행위5인은 개발 영상이라 참고용"
r = table(ws, 4, solo, [16, 7, 20, 18, 7, 24, 24, 26])
notes(ws, r, [
    "※ 재현율 = 정답 행동 중 잡은 비율, 정밀도 = 경고 중 맞은 비율, F1 = 둘의 조화평균. 정답 줄 앞뒤 1.5초 여유",
    "※ 자리 비움(정답 1건)·물건 건네기(2건)·안경(3건)·휴대폰(4건)은 정답 수가 적어 1건 차이로 크게 흔들림",
    "※ 종료 후 작성(sy 필기): 정답 1건뿐이고 시험 종료 시각 기록이 없어 채점 불가",
    "※ 부정행위5인: cj·jh·sy 는 기준을 맞출 때 본 영상, sj 는 최종 모델(final_v4) 학습에 쓴 영상 → 모두 성능 근거로 쓰지 말 것",
    "※ 휴대폰: 3초 이상 이어진 경우만 경고 (12/16 변경, 오탐 12→4건, 맞힌 행동 그대로) — '휴대폰 기준 강화' 시트",
    "※ 손 내리고 숙임: 손 책상 아래(jh) + 깊게 숙임(cj)이 겹칠 때 '휴대폰 등 의심' 경고. 재현율은 휴대폰 정답 기준, 정밀도는 아무 부정행위와 겹치면 맞음",
    "※ sj: test3·4 는 학습엔 안 썼지만 sj 모델 선정에 쓴 영상 (sj DATA_SPEC) → sj 숫자는 완전한 독립 평가는 아님",
])

ws2 = wb.create_sheet("sj 단독 vs 신호연결")
ws2["A1"] = "sj — 단독 판정 vs 다른 모델 신호(몸 기울기·손 책상 아래·자리 비움) 연결"; ws2["A1"].font = T
rows = [["행동", "test3+4 단독 재현·정밀", "test3+4 연결 재현·정밀", "부정행위5인 단독", "부정행위5인 연결"]]
for a, b in zip(old[1:], link[1:]):
    if a[1] == "sj":
        rows.append([a[0], f"{a[2]} / {a[3]}", f"{b[2]} / {b[3]}", a[7], b[7]])
rows.append(["합계 (4행동)", "6/29 (21%) / 6/45 (13%)", "2/29 (7%) / 2/26 (8%)", "35/44 (80%) / 29/40 (72%)", "18/44 (41%) / 13/16 (81%)"])
r = table(ws2, 3, rows, [16, 28, 28, 28, 28])
notes(ws2, r, [
    "※ 두 영상 모두 신호 연결은 경고를 줄이지만(정밀도 ↑ 또는 비슷) 맞힌 행동이 절반 이하로 줄어듦(재현율 ↓) → 기본값은 sj 원래 방식(단독)",
    "※ 부정행위5인은 sj 학습 영상이라 점수가 높게 나옴 — 단독·연결 비교의 방향만 참고",
    "※ 이 비교는 휴대폰 3초 기준을 넣기 전 결과끼리 비교함",
])

wsp = wb.create_sheet("휴대폰 기준 강화")
wsp["A1"] = "휴대폰 오탐 줄이기 (12/16) — 살짝 숙여도 휴대폰 경고가 뜨던 문제"; wsp["A1"].font = T
ph_old = next(x for x in old if x[0] == "휴대폰 사용"); ph_new = next(x for x in solo if x[0] == "휴대폰 사용")
combo = next(x for x in solo if x[0].startswith("손 내리고 숙임"))
rows = [["항목", "test3+4 재현율", "test3+4 정밀도", "test3 / test4 경고 수", "참고: 부정행위5인"],
        ["휴대폰 — 전 (모든 길이)", ph_old[2], ph_old[3], "8 / 4", ph_old[7]],
        ["휴대폰 — 후 (3초 이상만)", ph_new[2], ph_new[3], "4 / 0", ph_new[7]],
        ["손 내리고 숙임 (새 합친 경고)", combo[2], combo[3], "1 / 2", combo[7]]]
r = table(wsp, 3, rows, [30, 18, 18, 22, 26])
notes(wsp, r, [
    "※ 3초 기준: 값을 바꿔가며 고르지 않고 한 번만 적용. 단 test3·4 의 휴대폰 오탐을 본 뒤 정한 것이라 이 숫자는 완전한 독립 평가가 아님",
    "※ 손 내리고 숙임: 휴대폰이 카메라에 안 보여도 '손 내리고 깊게 숙임'은 휴대폰 사용 때 나타나는 자세라 따로 경고",
    "  - 휴대폰 정답과 직접 겹친 건 없음(재현율 0) → 휴대폰 탐지가 아니라 '의심 자세' 경고로만 씀",
    "  - 경고 3건 중 2건이 실제 부정행위 구간과 겹침 (건수가 적어 참고만)",
    "※ 휴대폰 정답은 test3+4 합쳐 4건뿐이라 1건 차이로 크게 흔들림",
])

ws3 = wb.create_sheet("팀원 자체 평가")
ws3["A1"] = "팀원별 개별 모델 자체 평가 (각자 문서 기준 — 통합 결과와 다른 지표)"; ws3["A1"].font = T
rows = [["담당", "기능", "평가 방법", "결과", "출처"],
        ["cj", "귀 만지기", "학생 하나씩 빼고 검증 (개발 영상, 2단계 검증 모델)", "재현율 70%, 정밀도 69% (23/33, 29/42)", "cj-dl/cj-eval/notes.md"],
        ["cj", "몸 기울기", "개발 영상 3개 채점 (규칙 조정에 쓴 영상)", "재현율 80%, 정밀도 61% (24/30, 41/67)", "cj-dl/cj-eval/notes.md"],
        ["jh", "손 책상 아래", "평가 영상 9개 (규칙 조정에 쓴 영상)", "F1 0.82", "jh-dl/jh-model/jh_docs/jh_2_wrist_off.md"],
        ["sy", "안경 착용 분류", "사진 551장 5겹 교차검증", "정답률 99.1% (546/551)", "sy-dl/sy-model/notes.md"],
        ["sy", "필기", "-", "문서에 수치 없음", "sy-dl/sy-model/wrist.md"],
        ["sj", "쪽지·건네기·두리번·휴대폰", "같은 출처 검증 / 새 인물 5명(3·4라운드) 평가",
         "macro-F1 0.90 이상 / 부정행동 21% 경고, 정상 오탐 8%, 행동별 재현율 평균 0.29, AUROC 0.55",
         "sj-dl/sj-model/reports/final/FINAL_REPORT.md"]]
table(ws3, 3, rows, [7, 22, 40, 48, 42])

ws4 = wb.create_sheet("실시간 경고 지연")
ws4["A1"] = "행동 시작 → 경고까지 걸리는 시간 (test4, 판정 확정 순간 기준, 처리 속도 지연은 제외)"; ws4["A1"].font = T
rows = [["담당", "행동", "경고 시점", "지연"],
        ["cj", "귀 만지기", "시작 확정 + 0.5초 동안 2단계 검증 평균이 기준 이상", "중앙값 0.8초 (최대 0.9초)"],
        ["cj", "몸 기울기", "시작 확정 순간", "중앙값 1.1초 (최대 8.7초)"],
        ["jh", "손 책상 아래·자리 비움", "조건이 정해진 시간 이어진 순간", "약 2초"],
        ["sy", "안경 벗음·착용", "3번 연속 확인으로 바뀜 확정", "약 2초"],
        ["sj", "쪽지·건네기·두리번", "확정 순간", "약 0.7초"],
        ["sj", "휴대폰", "확정 순간, 단 시작 후 최소 3초", "3초 이상"],
        ["cj+jh", "손 내리고 숙임", "두 경고가 모두 뜬 순간", "두 경고 중 늦은 쪽"],
        ["sy", "종료 후 작성", "시험 종료 후 5초 판정", "종료 후 약 5~6초"]]
r = table(ws4, 3, rows, [7, 24, 50, 26])
notes(ws4, r, ["※ cj 귀 0.5초 대기는 개발 영상(부정행위5인)으로만 정함: 바로 경고 시 43% 가 나중에 검증 탈락(취소) → 0.5초 3%, 미리 경고 놓침 0",
               "※ 이 노트북(CPU)에서는 처리 자체가 영상보다 느려 카메라 실시간 운영에는 GPU 등 더 빠른 장비 필요"])

ws5 = wb.create_sheet("채점 기준")
ws5["A1"] = "채점 기준 (결과를 보기 전에 고정, 기준값 조정에 쓰지 않음)"; ws5["A1"].font = T
rows = [["행동", "정답(재현율)", "정밀도에서 맞음으로 보는 것"],
        ["귀 만지기", "답지 종류 ear", "ear 와 겹침"],
        ["몸 기울기", "답지 종류 tilt", "tilt 또는 cheat 와 겹침 (폰 보며 숙이기 등 자세로 구분 불가, 12/11 결정)"],
        ["손 책상 아래", "cheat·tilt 줄 중 설명에 손 + 밑/아래/내리 ('내려다' 제외)", "같음"],
        ["자리 비움", "답지 종류 leave", "같음"],
        ["안경", "설명에 '안경 벗/낌/끼'", "설명에 '안경' 들어간 줄과 겹침"],
        ["휴대폰", "other 제외, 설명에 '폰'", "같음"],
        ["손 내리고 숙임", "other 제외, 설명에 '폰'", "other 아닌 정답 아무거나와 겹침"],
        ["쪽지", "other 제외, 설명에 '쪽지'", "같음"],
        ["물건 건네기", "other 제외, 설명에 '건네|받음|전달'", "같음"],
        ["두리번거림", "other 제외, 설명에 '옆사람|둘러|뒤돌아|훔쳐|고개 돌려|두리번'", "같음"],
        ["공통", "한 시각만 적힌 정답은 3초 구간, 앞뒤 1.5초 여유 (cj 공식 채점과 같음)", ""]]
table(ws5, 3, rows, [14, 60, 60])
wb.save(OUT / "백엔드_성능지표.xlsx"); print("saved")

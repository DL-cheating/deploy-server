#!/usr/bin/env python3
"""교실 카메라 촬영용 큐카드 생성 (참가자 5명: s09~s13).

출력 (이 파일과 같은 폴더):
  cue_schedule.csv  라벨링용 대본 (라운드별 영상의 박수 시점 = 0초)
  cue_cards.html    인쇄용 큐카드 (진행자용 1장 + 참가자별 1장, A4)

실행: python3 make_cue_cards.py
"""
import csv
import html
import random
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEED = 42

PEOPLE = ['s09', 's10', 's11', 's12', 's13']
P = {p: i for i, p in enumerate(PEOPLE)}  # 시각 엇갈림 순서

# 자리: F=앞줄, B=뒷줄(앞줄에서 두세 줄 뒤), 1/2/3 = 왼쪽/가운데/오른쪽 (앉은 사람이 칠판을 볼 때 기준)
SEAT_NAME = {'F1': '앞줄 왼쪽', 'F2': '앞줄 가운데', 'F3': '앞줄 오른쪽',
             'B1': '뒷줄 왼쪽', 'B2': '뒷줄 가운데', 'B3': '뒷줄 오른쪽'}
CYCLE = ['F1', 'F2', 'F3', 'B3', 'B2', 'B1']  # 라운드마다 한 칸씩 이동 → 6라운드 동안 모든 자리를 한 번씩
START = {'s09': 0, 's10': 1, 's11': 2, 's13': 4, 's12': 5}  # 1라운드 B3 은 빈자리

N_ROUNDS = 6      # 행동 라운드
ROUND_S = 180     # 행동 라운드 길이(초)
NORMAL_S = 300    # 정상 전용 라운드 길이(초)
CUE_S = 8         # 행동 하나 길이(초)
N_SLOTS = 5       # 라운드당 1인 행동 수


def seat(person, r):
    """r = 1..6 (0라운드는 1라운드 자리, 7라운드는 6라운드 자리)."""
    r = min(max(r, 1), N_ROUNDS)
    return CYCLE[(START[person] + r - 1) % len(CYCLE)]


def slot_time(person, j):
    """사람마다 6초씩 엇갈린 30초 간격: 동시에 행동하는 사람이 최대 2명."""
    return 15 + 30 * j + 6 * P[person]


# 라운드별 건네기 (건네는 사람, 받는 사람, 방법, 라벨). 짝은 그 라운드에 같은 줄 바로 옆자리.
PASSING = {
    1: ('s12', 's13', '쪽지', 'note;passing'),
    2: ('s09', 's12', '시험지 통째로', 'passing'),
    3: ('s10', 's11', '책상 아래로 쪽지', 'note;passing'),
    4: ('s13', 's12', '지우개와 함께 쪽지', 'note;passing'),
    5: ('s09', 's10', '손에 숨겨 쪽지', 'note;passing'),
    6: ('s11', 's10', '연습장 종이', 'passing'),
}

TYPES = ['phone', 'note', 'look']
LABEL = {'phone': 'phone_use', 'note': 'note', 'look': 'looking_around', 'pass': 'passing', 'hn': 'normal'}
KO = {'phone': '휴대폰', 'note': '쪽지', 'look': '두리번', 'pass': '건네기', 'hn': '정상 동작'}
VARIANTS = {
    'phone': ['손에 들고 화면 보기', '책상 위에 두고 조작', '무릎 위에서 보기', '책상 서랍에서 꺼내 보기',
              '시험지 밑에 숨겨 보기', '가로로 들고 보기', '필통 뒤에 세워 보기'],
    'note': ['손바닥 글씨 보기', '손가락만 한 쪽지 쥐고 보기', '손바닥만 한 쪽지 펴 보기', '시험지 밑 쪽지 꺼내 보기',
             '소매 속 쪽지 꺼내 보기', '필통 속 쪽지 보기', '무릎 위 쪽지 내려다보기'],
    'look': ['왼쪽 · 고개만', '오른쪽 · 고개만', '왼쪽 · 상체까지', '오른쪽 · 상체까지',
             '뒤돌아보기', '몸 기울여 옆 시험지 보기', '1~2초씩 3번 옆 보기'],
}
HN_VARIANTS = ['계산기 들고 계산', '지우개로 지우기', '필통 뒤적이기', '떨어진 펜 줍기', '시험지 들고 읽기',
               '시험지 넘기기', '천장 보며 생각', '엎드리듯 필기', '목 좌우 스트레칭', '손 들어 질문',
               '기지개 켜기', '벽시계 올려다보기']
INTENSITY = ['작게', '분명히']


def build():
    rng = random.Random(SEED)
    cues = []  # dict(round, person, j, t, kind, variant, intensity, partner, role, label)
    type_count = {p: Counter() for p in PEOPLE}   # 변형 순환용
    pass_count = Counter()
    extra_turn = {p: P[p] for p in PEOPLE}        # 4번째 행동 종류를 사람마다 돌아가며

    for r in range(1, N_ROUNDS + 1):
        slots = {p: [None] * N_SLOTS for p in PEOPLE}
        times = {p: [slot_time(p, j) for j in range(N_SLOTS)] for p in PEOPLE}

        # 1) 건네기: 받는 사람의 시각이 앞당겨지면 첫 칸, 늦춰지면 마지막 칸을 써서 이웃 행동과 겹치지 않게
        g, rv, how, lab = PASSING[r]
        assert seat(g, r)[0] == seat(rv, r)[0] and abs(int(seat(g, r)[1]) - int(seat(rv, r)[1])) == 1, r
        j = 0 if P[g] < P[rv] else N_SLOTS - 1
        tp = slot_time(g, j)
        right = int(seat(rv, r)[1]) > int(seat(g, r)[1])
        k = pass_count[r]
        inten = INTENSITY[r % 2]
        slots[g][j] = dict(kind='pass', variant=f"{'오른쪽' if right else '왼쪽'} {rv}에게 · {how}",
                           intensity=inten, partner=rv, role='giver', label=lab)
        slots[rv][j] = dict(kind='pass', variant=f"{'왼쪽' if right else '오른쪽'} {g}에게서 · {how}",
                            intensity=inten, partner=g, role='receiver', label=lab)
        times[rv][j] = tp
        pass_count[g] += 1
        pass_count[rv] += 1

        # 2) 정상 동작(hn) 1개: 건네기와 같은 시간대에 걸리는 사람은 그 칸을 정상 동작으로
        hn_j = {}
        for p in PEOPLE:
            if p in (g, rv):
                continue
            for jj in range(N_SLOTS):
                if abs(times[p][jj] - tp) < CUE_S:
                    hn_j[p] = jj
        for p in PEOPLE:
            if p not in hn_j:
                free = [jj for jj in range(N_SLOTS) if slots[p][jj] is None]
                hn_j[p] = rng.choice(free)
            slots[p][hn_j[p]] = dict(kind='hn', variant=HN_VARIANTS[(2 * P[p] + r - 1) % len(HN_VARIANTS)],
                                     intensity='', partner='', role='', label='normal')

        # 3) 나머지 칸: 휴대폰·쪽지·두리번을 라운드마다 한 번씩 + 남는 칸은 돌아가며
        for p in PEOPLE:
            free = [jj for jj in range(N_SLOTS) if slots[p][jj] is None]
            kinds = TYPES[:]
            while len(kinds) < len(free):
                kinds.append(TYPES[extra_turn[p] % 3])
                extra_turn[p] += 1
            for _ in range(200):  # 같은 종류가 연달아 오지 않게 섞기
                rng.shuffle(kinds)
                if all(a != b for a, b in zip(kinds, kinds[1:])):
                    break
            for jj, kind in zip(free, kinds):
                n = type_count[p][kind]
                type_count[p][kind] += 1
                slots[p][jj] = dict(kind=kind, variant=VARIANTS[kind][(n + 2 * P[p]) % 7],
                                    intensity=INTENSITY[(n + P[p]) % 2], partner='', role='', label=LABEL[kind])

        for p in PEOPLE:
            for jj in range(N_SLOTS):
                cues.append(dict(round=r, person=p, j=jj, t=times[p][jj], **slots[p][jj]))

    check(cues)
    return cues


def check(cues):
    for r in range(1, N_ROUNDS + 1):
        rc = [c for c in cues if c['round'] == r]
        for sec in range(ROUND_S):
            active = [c for c in rc if c['kind'] != 'hn' and c['t'] <= sec < c['t'] + CUE_S]
            assert len(active) <= 2, (r, sec, [(c['person'], c['kind']) for c in active])
        for p in PEOPLE:
            ts = sorted(c['t'] for c in rc if c['person'] == p)
            assert len(ts) == N_SLOTS
            assert all(b - a - CUE_S >= 15 for a, b in zip(ts, ts[1:])), (r, p, ts)
            assert ts[-1] + CUE_S <= ROUND_S - 10, (r, p, ts)


def mmss(s):
    return f'{s // 60}:{s % 60:02d}'


def write_csv(cues):
    rows = []
    for p in PEOPLE:
        rows.append(dict(round=0, round_type='normal_only', person=p, seat=seat(p, 1), seat_name=SEAT_NAME[seat(p, 1)],
                         cue=0, start_s=0, end_s=NORMAL_S, start=mmss(0), label='normal', variant='정상 전용 라운드',
                         intensity='', role='', partner='', tags='normal_round'))
    for c in sorted(cues, key=lambda c: (c['round'], c['t'], c['person'])):
        tags = []
        if c['kind'] == 'hn':
            tags.append('hn')
        if c['intensity']:
            tags.append('subtle' if c['intensity'] == '작게' else 'obvious')
        rows.append(dict(round=c['round'], round_type='action', person=c['person'], seat=seat(c['person'], c['round']),
                         seat_name=SEAT_NAME[seat(c['person'], c['round'])], cue=c['j'] + 1, start_s=c['t'],
                         end_s=c['t'] + CUE_S, start=mmss(c['t']), label=c['label'], variant=c['variant'],
                         intensity=c['intensity'], role=c['role'], partner=c['partner'], tags=';'.join(tags)))
    for p in PEOPLE:
        rows.append(dict(round=7, round_type='normal_only', person=p, seat=seat(p, 6), seat_name=SEAT_NAME[seat(p, 6)],
                         cue=0, start_s=0, end_s=NORMAL_S, start=mmss(0), label='normal', variant='정상 전용 라운드',
                         intensity='', role='', partner='', tags='normal_round'))
    with open(OUT / 'cue_schedule.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


E = html.escape


def mini_map(own):
    """참가자 카드용 작은 자리 그림: 칠판 + 2줄 × 3칸, 내 자리만 칠함."""
    parts = ['<svg class="mini" viewBox="0 0 50 34" aria-hidden="true">',
             '<rect x="15" y="1" width="20" height="3" rx="1" fill="#15181b"/>']
    for s, (x, y) in {'F1': (2, 9), 'F2': (18, 9), 'F3': (34, 9), 'B1': (2, 23), 'B2': (18, 23), 'B3': (34, 23)}.items():
        on = s == own
        parts.append(f'<rect x="{x}" y="{y}" width="14" height="9" rx="2" fill="{"#15181b" if on else "none"}" '
                     f'stroke="#15181b" stroke-width="{1.4 if on else 0.8}"/>')
    parts.append('</svg>')
    return ''.join(parts)


def host_map(r):
    """진행자용 자리 배치도: 참가자 ID 표시."""
    who = {seat(p, r): p for p in PEOPLE}
    pos = {'F1': (4, 22), 'F2': (66, 22), 'F3': (128, 22), 'B1': (4, 62), 'B2': (66, 62), 'B3': (128, 62)}
    g, rv = PASSING[r][0], PASSING[r][1]
    out = [f'<svg class="hmap" viewBox="0 0 186 96" role="img" aria-label="{r}라운드 자리 배치">',
           '<rect x="58" y="2" width="70" height="12" rx="3" fill="#e9ecef" stroke="#15181b" stroke-width=".8"/>',
           '<text x="93" y="11.5" text-anchor="middle" font-size="9" fill="#15181b">칠판</text>']
    for s, (x, y) in pos.items():
        p = who.get(s)
        if p:
            hl = p in (g, rv)
            out.append(f'<rect x="{x}" y="{y}" width="54" height="28" rx="5" fill="{"#e2f2ef" if hl else "#fff"}" '
                       f'stroke="{"#0f7b6c" if hl else "#15181b"}" stroke-width="{1.6 if hl else 1}"/>'
                       f'<text x="{x + 27}" y="{y + 18.5}" text-anchor="middle" font-size="13" font-weight="700" '
                       f'fill="#15181b">{p}</text>')
        else:
            out.append(f'<rect x="{x}" y="{y}" width="54" height="28" rx="5" fill="none" stroke="#9aa3ab" '
                       f'stroke-dasharray="3 3"/><text x="{x + 27}" y="{y + 18}" text-anchor="middle" font-size="10" '
                       f'fill="#5b636b">빈자리</text>')
    out.append('</svg>')
    return ''.join(out)


def participant_sheet(p, cues):
    cards = []
    for r in range(1, N_ROUNDS + 1):
        rows = []
        for c in sorted((c for c in cues if c['person'] == p and c['round'] == r), key=lambda c: c['t']):
            label = '받기' if c['role'] == 'receiver' else KO[c['kind']]
            lv = c['intensity'] or '—'
            rows.append(f'<tr><td class="t">{mmss(c["t"])}</td><td><span class="chip {c["kind"]}">{E(label)}</span></td>'
                        f'<td class="how">{E(c["variant"])}</td>'
                        f'<td class="lv{" big" if lv == "분명히" else ""}">{E(lv)}</td></tr>')
        s = seat(p, r)
        cards.append(f'<article class="card"><div class="c-head"><b class="rn">{r}라운드</b>'
                     f'<span class="seat">자리 · {E(SEAT_NAME[s])}</span>{mini_map(s)}</div>'
                     f'<table class="cues">{"".join(rows)}</table></article>')
    s0, s7 = seat(p, 1), seat(p, 6)
    return f'''
<section class="sheet" id="{p}">
  <header class="sh-head">
    <div class="pid">{p}</div>
    <div><h2>참가자 큐카드</h2><p>시험지처럼 책상 위에 펼쳐 두고 보세요. 접거나 손에 들면 쪽지처럼 찍힙니다.</p></div>
    <div class="date">촬영일 ____________</div>
  </header>
  <ul class="rules">
    <li>앞에 세워 둔 큰 타이머가 적힌 시각이 되면 그 행동을 <b>약 8초</b> 한 뒤, 다시 문제를 풉니다.</li>
    <li>나머지 시간에는 실제 시험처럼 문제를 풉니다. 카메라는 보지 않습니다.</li>
    <li><b>작게</b>는 들키지 않게 조심스럽게, <b>분명히</b>는 누가 봐도 알 수 있게 합니다. <b>정상 동작</b>은 부정행위가 아닌 평범한 동작입니다.</li>
    <li>라운드가 끝나면 다음 카드에 적힌 자리로 옮깁니다. 오른쪽 위 그림에서 칠한 칸이 내 자리입니다.</li>
  </ul>
  <p class="props">준비물: 휴대폰, 쪽지(손가락만 한 것 2장, 손바닥만 한 것 1장), 손바닥 글씨(시작 전 수성펜으로 공식 몇 줄), 계산기, 지우개, 필통, 펜, 연습장</p>
  <div class="strip"><b>0라운드</b><span>정상 5분</span><span class="sp">자리 · {E(SEAT_NAME[s0])}</span><span>아무 행동 없이 문제만 풉니다.</span></div>
  <div class="rounds">{"".join(cards)}</div>
  <div class="strip"><b>7라운드</b><span>정상 5분</span><span class="sp">자리 · {E(SEAT_NAME[s7])}</span><span>6라운드 자리 그대로, 문제만 풉니다.</span></div>
</section>'''


def host_sheet(cues):
    totals = {p: Counter(c['kind'] for c in cues if c['person'] == p) for p in PEOPLE}
    count_rows = ''.join(
        f'<tr><th>{p}</th>' + ''.join(f'<td>{totals[p][k]}</td>' for k in ['phone', 'note', 'look', 'pass', 'hn'])
        + f'<td>{sum(totals[p].values())}</td></tr>' for p in PEOPLE)
    all_k = Counter(c['kind'] for c in cues)
    count_rows += ('<tr class="sum"><th>합계</th>' + ''.join(f'<td>{all_k[k]}</td>' for k in ['phone', 'note', 'look', 'pass', 'hn'])
                   + f'<td>{len(cues)}</td></tr>')
    pass_rows = []
    for r in range(1, N_ROUNDS + 1):
        g, rv, how, _ = PASSING[r]
        t = next(c['t'] for c in cues if c['round'] == r and c['role'] == 'giver')
        pass_rows.append(f'<tr><td>{r}</td><td class="tn">{mmss(t)}</td><td><b>{g}</b> → <b>{rv}</b></td>'
                         f'<td class="tn">{E(SEAT_NAME[seat(g, r)].split()[0])}</td><td>{E(how)}</td></tr>')
    maps = ''.join(f'<figure><figcaption>{r}라운드</figcaption>{host_map(r)}</figure>' for r in range(1, N_ROUNDS + 1))
    return f'''
<section class="sheet host" id="host">
  <header class="sh-head">
    <div class="pid">진행자용</div>
    <div><h2>참가자 5명 · 행동 라운드 6회</h2><p>녹화 약 28분, 준비와 정리를 포함해 약 1시간 10분</p></div>
    <div class="date">촬영일 ____________</div>
  </header>
  <div class="two">
    <div>
      <h3>진행 순서</h3>
      <table class="plain">
        <tr><th>준비</th><td class="tn">15분</td><td>카메라 설치와 시험 촬영, 자리 번호표 붙이기, 큐카드 나눠 주기, 손바닥 글씨 쓰기</td></tr>
        <tr><th>0라운드</th><td class="tn">5분</td><td>정상 전용. 모두 문제만 풉니다 (1라운드 자리).</td></tr>
        <tr><th>1~6라운드</th><td class="tn">각 3분</td><td>큐카드대로 행동. 라운드 사이 2분: 자리 이동, 다음 카드 읽기</td></tr>
        <tr><th>7라운드</th><td class="tn">5분</td><td>정상 전용 (6라운드 자리 그대로)</td></tr>
        <tr><th>정리</th><td class="tn">10분</td><td>세 카메라 파일 저장 확인과 이름 변경, 좌석표 사진</td></tr>
      </table>
    </div>
    <div>
      <h3>라운드마다</h3>
      <ol class="steps">
        <li>세션·라운드 번호를 적은 종이를 카메라에 보여 줍니다.</li>
        <li>박수를 한 번 칩니다. 세 카메라의 시간을 맞추는 기준입니다.</li>
        <li>박수와 동시에 앞의 큰 타이머를 0:00부터 시작합니다.</li>
        <li>3:00(정상 라운드는 5:00)에 “그만”을 외칩니다.</li>
      </ol>
      <p class="memo">타이머는 노트북이나 태블릿 전체 화면으로 칠판 앞에 세워 둡니다. 카메라 화면 안에 들어가지 않게 합니다.</p>
    </div>
  </div>
  <h3>자리 배치 <span class="sub">건네기 짝은 초록색 · 왼쪽·오른쪽은 앉은 사람이 칠판을 볼 때 기준 · 뒷줄은 앞줄에서 두세 줄 뒤</span></h3>
  <div class="maps">{maps}</div>
  <div class="two">
    <div>
      <h3>건네기 일정</h3>
      <table class="plain grid"><tr><th>라운드</th><th>시각</th><th>건네는 사람 → 받는 사람</th><th>줄</th><th>방법</th></tr>{"".join(pass_rows)}</table>
    </div>
    <div>
      <h3>1인당 행동 수</h3>
      <table class="plain grid num"><tr><th></th><th>휴대폰</th><th>쪽지</th><th>두리번</th><th>건네기</th><th>정상 동작</th><th>계</th></tr>{count_rows}</table>
    </div>
  </div>
  <p class="memo">라벨링용 대본: 같은 폴더의 cue_schedule.csv. 라운드마다 영상의 박수 시점을 0:00으로 두고 시작·끝을 영상에 맞춰 고칩니다.</p>
</section>'''


CSS = '''
/* VOICE everyday work tool, printed and handed out
   IDEA the participant sheet reads like an exam paper page, so it lies on the desk without looking like a cheat note
   PICTURE the A4 sheets themselves; every round card carries a mini seat map
   COLOUR slate desk ground on screen, white paper, ink #15181b; blue phone, amber note, raspberry looking, teal passing, grey normal
   TYPE Noto Sans KR 900 for IDs and times, 400/700 for text
   LAYOUT top band with links; sheets stacked and centred; round cards in two columns, one column under 600px */
:root{color-scheme:dark;--desk:#1f2a2e;--paper:#fff;--ink:#15181b;--mute:#5b636b;--rule:#d5d9dd;--phone:#1d5fd1;--note:#b06a00;--look:#b0306a;--pass:#0f7b6c;--hn:#6b7480}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:16px}
body{margin:0;background:var(--desk);color:#e9eef0;font:16px/1.55 "Noto Sans KR","Apple SD Gothic Neo","Malgun Gothic",system-ui,sans-serif;overflow-x:clip}
.top{max-width:210mm;margin:0 auto;padding:32px 16px 8px}
h1{font-size:clamp(32px,6vw,46px);line-height:1.05;letter-spacing:-.02em;font-weight:900;margin:0 0 10px;text-wrap:balance}
.top p{margin:0 0 10px;color:#c6d0d4;max-width:68ch}
nav{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 4px}
nav a{display:inline-flex;align-items:center;min-height:44px;padding:0 16px;border:1px solid #5f7076;border-radius:999px;color:#fff;text-decoration:none;font-weight:700}
nav a:hover{background:#2c3a3f}
nav a:focus-visible{outline:2px solid #fff;outline-offset:2px}
.legend{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0 0}
.sheets{display:grid;justify-items:center;gap:28px;padding:20px 12px 64px}
.sheet{width:min(210mm,100%);background:var(--paper);color:var(--ink);padding:clamp(14px,3.2vw,12mm);border-radius:3px;box-shadow:0 2px 0 #0c1416;font-size:14px;line-height:1.45}
.sh-head{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:6px 16px;align-items:center;border-bottom:2.5px solid var(--ink);padding-bottom:8px}
.pid{font-size:46px;font-weight:900;letter-spacing:-.02em;line-height:1}
.sh-head h2{margin:0;font-size:18px;font-weight:700}
.sh-head p{margin:2px 0 0;font-size:13px;color:var(--mute)}
.date{font-size:13px;white-space:nowrap;align-self:end}
.rules{margin:10px 0 4px;padding-left:20px;font-size:13px}
.rules li{margin:1px 0}
.props{margin:4px 0 8px;font-size:13px;color:var(--mute)}
.strip{display:flex;flex-wrap:wrap;gap:4px 14px;align-items:baseline;border:1px solid var(--rule);border-radius:6px;padding:6px 10px;margin:8px 0;font-size:13.5px}
.strip b{font-size:15px;font-weight:900}
.strip .sp{color:var(--mute)}
.rounds{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}
.card{border:1.5px solid var(--ink);border-radius:8px;padding:6px 9px 3px;break-inside:avoid}
.c-head{display:flex;align-items:center;gap:10px;border-bottom:1px solid var(--rule);padding-bottom:4px;margin-bottom:1px}
.rn{font-size:18px;font-weight:900;white-space:nowrap}
.seat{flex:1;font-size:13px;color:var(--mute)}
.mini{width:50px;height:34px;flex:none}
.cues{width:100%;border-collapse:collapse;font-size:13px}
.cues td{padding:5px 3px;border-bottom:1px solid #eceff1;vertical-align:middle}
.cues tr:last-child td{border-bottom:0}
.t{width:3.1em;font-size:16px;font-weight:900;font-variant-numeric:tabular-nums;white-space:nowrap}
.chip{display:inline-block;padding:1px 7px;border-radius:4px;font-size:12.5px;font-weight:700;white-space:nowrap;color:#fff;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.chip.phone{background:var(--phone)}
.chip.note{background:var(--note)}
.chip.look{background:var(--look)}
.chip.pass{background:var(--pass)}
.chip.hn{background:#fff;color:var(--hn);box-shadow:inset 0 0 0 1.2px var(--hn)}
.how{width:100%}
.lv{white-space:nowrap;text-align:right;font-size:12.5px;color:var(--mute)}
.lv.big{color:var(--ink);font-weight:700}
.host h3{font-size:16px;margin:14px 0 6px}
.host .sub{font-size:12.5px;font-weight:400;color:var(--mute)}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
.plain{width:100%;border-collapse:collapse;font-size:13px}
.plain th,.plain td{text-align:left;padding:5px 6px;border-bottom:1px solid #eceff1;vertical-align:top}
.plain th{white-space:nowrap}
.plain.grid tr:first-child th{font-size:12.5px;color:var(--mute);font-weight:500;border-bottom:1.5px solid var(--ink)}
.plain.num td{text-align:right;font-variant-numeric:tabular-nums}
.plain .sum th,.plain .sum td{font-weight:700;border-bottom:0;border-top:1.5px solid var(--ink)}
.tn{white-space:nowrap;font-variant-numeric:tabular-nums}
.steps{margin:0;padding-left:20px;font-size:13px}
.memo{font-size:12.5px;color:var(--mute);margin:8px 0 0}
.maps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px 14px}
.maps figure{margin:0;border:1px solid var(--rule);border-radius:6px;padding:4px 6px 2px}
.maps figcaption{font-size:13px;font-weight:700}
.hmap{display:block;width:100%;height:auto}
@media(max-width:600px){.rounds,.two{grid-template-columns:minmax(0,1fr)}.maps{grid-template-columns:repeat(2,minmax(0,1fr))}.sh-head{grid-template-columns:auto minmax(0,1fr)}.date{grid-column:1/-1}.pid{font-size:36px}}
@page{size:A4;margin:9mm}
@media print{
html,body{background:#fff}
.top{display:none}
.sheets{display:block;padding:0}
.sheet{width:auto;padding:0;box-shadow:none;border-radius:0;break-after:page}
.sheet:last-child{break-after:auto}
.rounds,.two{grid-template-columns:repeat(2,minmax(0,1fr))}
.maps{grid-template-columns:repeat(3,minmax(0,1fr))}
}
'''


def page(cues):
    legend = ''.join(f'<span class="chip {k}">{KO[k]}</span>' for k in ['phone', 'note', 'look', 'pass', 'hn'])
    nav = '<a href="#host">진행자용</a>' + ''.join(f'<a href="#{p}">{p}</a>' for p in PEOPLE)
    sheets = host_sheet(cues) + ''.join(participant_sheet(p, cues) for p in PEOPLE)
    return f'''<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>촬영 큐카드 5명</title>
<meta name="claude:search" content="교실 카메라 촬영에 쓰는 인쇄용 큐카드 묶음이다. 진행자용 한 장과 참가자별 한 장으로, 라운드마다 앉을 자리와 몇 초에 어떤 행동을 할지가 표로 적혀 있다. A4 종이 모양의 흰 카드가 어두운 바탕 위에 세로로 놓이고 행동 종류는 색 칩으로 구분된다. 촬영 대본, 연기 지시서, 큐시트라고도 부른다.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;900&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<header class="top">
  <h1>촬영 큐카드 · 참가자 5명</h1>
  <p>진행자용 1장과 참가자 s09~s13 각 1장, 모두 A4입니다. 사람마다 라운드당 행동 5개를 6초씩 엇갈려 배치해서, 한 순간에 부정행위를 하는 사람은 최대 2명입니다.</p>
  <p>이 화면에서는 인쇄가 막혀 있습니다. 프로젝트의 shoot_plan/cue_cards.html 파일을 브라우저로 열어 A4로 인쇄하세요. 배경 그래픽을 켜야 색 칩이 나옵니다.</p>
  <nav aria-label="카드로 이동">{nav}</nav>
  <div class="legend">{legend}</div>
</header>
<main class="sheets">{sheets}
</main>
</body>
</html>
'''


def main():
    cues = build()
    write_csv(cues)
    (OUT / 'cue_cards.html').write_text(page(cues), encoding='utf-8')
    k = Counter(c['kind'] for c in cues)
    print('행동 수:', {KO[x]: k[x] for x in ['phone', 'note', 'look', 'pass', 'hn']}, '총', len(cues))
    for p in PEOPLE:
        kp = Counter(c['kind'] for c in cues if c['person'] == p)
        print(p, {KO[x]: kp[x] for x in ['phone', 'note', 'look', 'pass', 'hn']},
              '자리:', [seat(p, r) for r in range(1, N_ROUNDS + 1)])


if __name__ == '__main__':
    main()

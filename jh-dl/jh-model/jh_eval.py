"""
시험 영상 여러 개를 한 번에 돌리고, 정답지(사람별 행동 기록)와 비교해 채점 (12/14)

    python jh_eval.py template <폴더>    영상마다 빈 정답지(<영상이름>_정답.csv) 만들기
    python jh_eval.py run <폴더>         영상마다 감독 프로그램 실행 (5분 영상 1개 ≈ 1시간, 이미 돌린 영상은 건너뜀)
    python jh_eval.py score <폴더>       정답지와 비교해 행동별·자리별 점수 (영상을 다시 돌리지 않음, 몇 초)
    python jh_eval.py link <영상> <결과번호>   감독 프로그램을 따로 돌린 결과(예: 20261212_193051)를 그 영상 결과로 등록

<폴더> 대신 영상 파일을 여러 개 적어도 됨.

정답지 (<영상이름>_정답.csv, 엑셀로 열어서 적으면 됨)
    자리,이름,행동,시작,끝,메모
    D01,조원3,옷,1:50,2:00,가슴 만짐
    D02,조원1,자리비움,4:41,5:10,
    D04,조원2,손목,0:28,0:31,
    D05,조원4,애매-옷,1:11,1:11,스친 건지 모르겠음
  - 자리: 감독 프로그램이 처음에 붙인 번호(D01~). 돌린 뒤 results/seats/jh_<결과번호>.jpg 사진에서 확인
  - 행동: 자리비움 / 손목 / 옷. 앞에 '애매-'를 붙이면 그 구간은 잡아도 안 잡아도 점수에 안 들어감
  - 시작·끝: 영상 시간 (분:초). 끝을 비우면 시작과 같음
  - 프로그램이 잡은 구간이 정답 구간과 앞뒤 2초 안에서 겹치면 '맞힘'

결과: results/eval/runs.json (영상 → 결과번호), results/eval/채점_<날짜시각>.txt
"""

import csv
import datetime
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "eval")
RUNS = os.path.join(OUT, "runs.json")
VIDEO_EXT = (".mov", ".mp4", ".avi", ".mkv", ".m4v")
SLACK = 2  # 초. 정답 구간과 이만큼 떨어져도 겹친 것으로 봄
KINDS = {"자리비움": "자리비움", "손목": "손목 책상 밑", "옷": "옷 만지기"}
HEAD = ["자리", "이름", "행동", "시작", "끝", "메모"]


def videos(args):
    out = []
    for a in args:
        if os.path.isdir(a):
            out += sorted(f for f in glob.glob(os.path.join(a, "*")) if f.lower().endswith(VIDEO_EXT))
        elif os.path.isfile(a):
            out.append(a)
        else:
            print(f"[건너뜀] 없는 파일·폴더: {a}")
    return [os.path.abspath(v) for v in out]


TRUTH_DIR = os.path.join(HERE, "results", "eval", "정답")  # 12/14: 영상 폴더에 둘 수 없으면 여기 (같은 이름)


def truth_path(v):
    """영상 옆 <영상이름>_정답.csv, 없으면 results/eval/정답/ 의 같은 이름 파일"""
    p = os.path.splitext(v)[0] + "_정답.csv"
    q = os.path.join(TRUTH_DIR, os.path.basename(p))
    return q if not os.path.exists(p) and os.path.exists(q) else p


def load_runs():
    if os.path.exists(RUNS):
        with open(RUNS, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_runs(r):
    os.makedirs(OUT, exist_ok=True)
    with open(RUNS, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)


def sec(s):
    s = str(s).strip()
    if not s:
        return None
    p = [float(x) for x in s.split(":")]
    return p[0] * 60 + p[1] if len(p) == 2 else p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0]


def mmss(t):
    t = int(round(t))
    return f"{t // 60}:{t % 60:02d}"


# ---------------------------------------------------------------- template
def cmd_template(vs):
    for v in vs:
        p = truth_path(v)
        if os.path.exists(p):
            print(f"[있음] {p}")
            continue
        with open(p, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(HEAD)
        print(f"[만듦] {p}")


# ---------------------------------------------------------------- run
def cmd_run(vs, extra):
    runs = load_runs()
    todo = [v for v in vs if v not in runs]
    for v in vs:
        if v in runs:
            print(f"[이미 돌림] {os.path.basename(v)} → {runs[v]}")
    for i, v in enumerate(todo, 1):
        print(f"\n===== ({i}/{len(todo)}) {os.path.basename(v)}  시작 {datetime.datetime.now():%H:%M} =====", flush=True)
        cmd = [sys.executable, "-P", "-W", "ignore", os.path.join(HERE, "jh_exam_monitor.py"),
               "--source", v, "--no-show", "--no-record", "--dump"] + extra
        env = {**os.environ, "PYTHONPATH": HERE, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        stamp = None
        p = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            m = re.search(r"events_(\d{8}_\d{6})\.csv", line)
            if m:
                stamp = m.group(1)
        p.wait()
        if stamp is None:
            print(f"[실패] {os.path.basename(v)}: 결과 파일이 안 나옴 (위 오류 확인)")
            continue
        runs = load_runs()
        runs[v] = stamp
        save_runs(runs)
        print(f"[끝] {os.path.basename(v)} → 결과번호 {stamp}, 자리 번호 사진: results/seats/jh_{stamp}.jpg")


def cmd_link(v, stamp):
    v = os.path.abspath(v)
    if not os.path.exists(os.path.join(HERE, "results", f"events_{stamp}.csv")):
        sys.exit(f"results/events_{stamp}.csv 가 없음")
    runs = load_runs()
    runs[v] = stamp
    save_runs(runs)
    print(f"[등록] {os.path.basename(v)} → {stamp}")


# ---------------------------------------------------------------- score
def load_truth(p):
    """→ {행동: {자리: [(시작, 끝, 이름)]}}, {행동: {자리: [(시작, 끝)]}} (애매), 자리→이름, 오류들"""
    tr = {k: {} for k in KINDS.values()}
    ig = {k: {} for k in KINDS.values()}
    names, errs = {}, []
    with open(p, encoding="utf-8-sig") as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            if not any(r.values()):
                continue
            seat, kind = r.get("자리", "").upper(), r.get("행동", "")
            amb = kind.startswith("애매")
            kind = kind.replace("애매-", "").replace("애매", "").strip()
            try:
                a = sec(r.get("시작", ""))
                b = sec(r.get("끝", "")) if r.get("끝") else a
            except ValueError:
                a = b = None
            if not re.fullmatch(r"D\d+", seat) or kind not in KINDS or a is None:
                errs.append(f"{n}번째 줄 무시 ({','.join(r.values())}) — 자리 D01~, 행동 자리비움/손목/옷, 시작 분:초 확인")
                continue
            if r.get("이름"):
                names[seat] = r["이름"]
            (ig if amb else tr)[KINDS[kind]].setdefault(seat, []).append((a, max(a, b), r.get("이름", "")))
    return tr, ig, names, errs


def load_events(stamp):
    ev = {k: [] for k in KINDS.values()}
    with open(os.path.join(HERE, "results", f"events_{stamp}.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            e = "옷 만지기" if r["event"].startswith("옷 만지기") else r["event"]
            if e in ev:
                ev[e].append((r["seat_id"], sec(r["start"]), sec(r["end"])))
    return ev


def near(a, b, x, y):
    return a <= y + SLACK and b >= x - SLACK


def match(events, truth, ign):
    """→ 맞힌 정답 set, 맞힌 잡힘 수, 센 잡힘 수, 오탐 목록, 놓침 목록"""
    hit, good, counted, fps = set(), 0, 0, []
    for seat, a, b in events:
        ok = False
        for i, (x, y, _) in enumerate(truth.get(seat, [])):
            if near(a, b, x, y):
                hit.add((seat, i))
                ok = True
        if ok:
            good += 1
            counted += 1
        elif any(near(a, b, x, y) for x, y, _ in ign.get(seat, [])):
            pass
        else:
            counted += 1
            fps.append((seat, a, b))
    miss = [(s, x, y) for s, v in truth.items() for i, (x, y, _) in enumerate(v) if (s, i) not in hit]
    return hit, good, counted, fps, miss


def f1(hit, tot, good, counted):
    if not tot:
        return None  # 정답이 없으면(정상 영상) F1 대신 오탐 수만 봄
    r = hit / tot
    p = good / counted if counted else None
    r, p = r or 0.0, p if p is not None else 1.0
    return 2 * p * r / (p + r) if p + r else 0.0


def fmt_f1(x):
    return "  -  " if x is None else f"{x:.2f}"


def cmd_score(vs):
    runs = load_runs()
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    total = {k: [0, 0, 0, 0] for k in KINDS.values()}  # 맞힌 정답, 정답 수, 맞힌 잡힘, 센 잡힘
    per_seat = {}  # (영상, 자리) → {행동: [...]}
    used = 0
    for v in vs:
        name = os.path.basename(v)
        tp = truth_path(v)
        if v not in runs:
            say(f"[건너뜀] {name}: 아직 안 돌림 (python jh_eval.py run)")
            continue
        if not os.path.exists(tp):
            say(f"[건너뜀] {name}: 정답지 없음 ({os.path.basename(tp)})")
            continue
        tr, ig, names, errs = load_truth(tp)
        used += 1
        ev = load_events(runs[v])
        say(f"\n■ {name}  (결과번호 {runs[v]})")
        for e in errs:
            say(f"   ! {e}")
        for k in KINDS.values():
            hit, good, counted, fps, miss = match(ev[k], tr[k], ig[k])
            tot = sum(len(x) for x in tr[k].values())
            t = total[k]
            t[0] += len(hit); t[1] += tot; t[2] += good; t[3] += counted
            say(f"   {k:<7} F1 {fmt_f1(f1(len(hit), tot, good, counted))}  맞힘 {len(hit)}/{tot}  오탐 {len(fps)}")
            if miss:
                say("      놓침: " + ", ".join(f"{s}{'(' + names[s] + ')' if s in names else ''} {mmss(x)}" for s, x, _ in sorted(miss)))
            if fps:
                say("      오탐: " + ", ".join(f"{s}{'(' + names[s] + ')' if s in names else ''} {mmss(a)}~{mmss(b)}" for s, a, b in sorted(fps)))
            seats = set(tr[k]) | {s for s, _, _ in ev[k]}
            for s in seats:
                h, g, c, _, _ = match([e for e in ev[k] if e[0] == s], {s: tr[k].get(s, [])}, {s: ig[k].get(s, [])})
                ps = per_seat.setdefault((name, s, names.get(s, "")), {kk: [0, 0, 0, 0] for kk in KINDS.values()})
                ps[k] = [len(h), len(tr[k].get(s, [])), g, c]
    if not used:
        say("\n채점할 영상이 없음")
        return
    say(f"\n===== 전체 ({used}개 영상) =====")
    for k, (h, tot, g, c) in total.items():
        say(f"   {k:<7} F1 {fmt_f1(f1(h, tot, g, c))}  맞힘 {h}/{tot}  잡은 것 중 진짜 {g}/{c}")
    say("\n===== 자리별 (앞줄·뒷줄 비교용) — 맞힘/정답, 오탐 =====")
    say(f"   {'영상':<18}{'자리':<5}{'이름':<6}" + "".join(f"{k:<14}" for k in KINDS.values()))
    for (vn, s, nm), d in sorted(per_seat.items()):
        cells = "".join(f"{f'{h}/{t}, 오탐 {c - g}':<14}" for h, t, g, c in d.values())
        say(f"   {vn[:16]:<18}{s:<5}{nm:<6}{cells}")
    os.makedirs(OUT, exist_ok=True)
    rp = os.path.join(OUT, f"채점_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt")
    with open(rp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n저장: {rp}")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "link":
        if len(rest) != 2:
            sys.exit("python jh_eval.py link <영상> <결과번호>")
        return cmd_link(*rest)
    extra = [a for a in rest if a.startswith("--")]
    vs = videos([a for a in rest if not a.startswith("--")])
    if not vs:
        sys.exit("영상을 못 찾음")
    {"template": lambda: cmd_template(vs), "run": lambda: cmd_run(vs, extra), "score": lambda: cmd_score(vs)}.get(
        cmd, lambda: sys.exit(__doc__))()


if __name__ == "__main__":
    main()

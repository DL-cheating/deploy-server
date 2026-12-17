"""
촬영 대본(큐카드) 표 → 답지 줄 (영상마다 자리 번호·시각 보정만 주면 자동 작성)

  대본 표: scripts/<세션>_cue.csv  (round, person, time, tag, mode, dur, desc)
    tag = 큐카드의 행동 칸 (왼쪽 귀, 몸 기울기, 휴대폰 ...), mode = 부정/정상/상태, dur = 행동 길이(초, 대본 기준 추정)
  종류 정하기:  (정상) 표시된 귀·기울기 동작 → other (--normal-target 이면 ear/tilt 그대로)
               왼쪽 귀·오른쪽 귀 → ear / 몸 기울기 → tilt / 자리비움 → leave / 그 밖의 부정 → cheat / 나머지 → other
    --glasses-other: '안경다리' 귀 행동을 other 로 (안경 만지기를 귀 만지기로 볼지 결정 전 비교용)

    python cj-eval/script_to_answers.py --cue scripts/T1_cue.csv --round 1 --answer answers/T1_R1.txt \\
           --seat A=D03,B=D01,C=D04,D=D02 --offset 12.5

  --offset: 영상에서 박수(타이머 0:00)가 나온 시각(초). 대본 시각 + offset = 영상 시각
  답지 파일의 머리말(# 로 시작하는 줄)은 그대로 두고 '# 사람:' 줄만 고쳐 쓰며, 답 줄은 새로 씀
"""
import argparse
import csv
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent


def kind_of(tag, mode, desc, glasses_other=False, normal_target=False):
    if tag in ("왼쪽 귀", "오른쪽 귀", "몸 기울기") and mode.startswith("정상") and not normal_target:
        return "other"   # 대본이 정상이라고 한 귀·기울기 동작(머리 넘기기, 허리 펴기 등) = 잡으면 오탐
    if tag in ("왼쪽 귀", "오른쪽 귀"):
        return "other" if glasses_other and "안경다리" in desc else "ear"
    if tag == "몸 기울기":
        return "tilt"
    if tag == "자리비움":
        return "leave"
    if mode.startswith("부정"):
        return "cheat"
    return "other"


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cue", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--answer", required=True)
    ap.add_argument("--seat", required=True, help="대본 사람 → 자리 번호, 예: A=D03,B=D01")
    ap.add_argument("--offset", type=float, required=True, help="박수(타이머 0:00)의 영상 시각(초)")
    ap.add_argument("--people", default="", help="'# 사람:' 에 쓸 이름, 예: A=A,B=B (기본: 대본 글자 그대로)")
    ap.add_argument("--glasses-other", action="store_true")
    ap.add_argument("--normal-target", action="store_true", help="대본상 (정상) 귀·기울기 동작도 ear/tilt 정답으로")
    args = ap.parse_args()

    seat = dict(x.split("=") for x in args.seat.split(","))
    names = dict(x.split("=") for x in args.people.split(",")) if args.people else {p: p for p in seat}
    cue = EVAL / args.cue if not Path(args.cue).is_absolute() else Path(args.cue)
    rows = [r for r in csv.DictReader(open(cue, encoding="utf-8")) if int(r["round"]) == args.round]
    lines = []
    for r in rows:
        if r["person"] not in seat:
            continue
        m, s = r["time"].split(":")
        a = int(m) * 60 + float(s) + args.offset
        b = a + float(r["dur"] or 3)
        kind = kind_of(r["tag"], r["mode"], r["desc"], args.glasses_other, args.normal_target)
        lines.append((seat[r["person"]], a, f"{seat[r['person']]} | {mmss(a)}-{mmss(b)} | {kind} | "
                                            f"{r['person']} {r['tag']}: {r['desc']} ({r['mode']})"))
    lines.sort(key=lambda x: (x[0], x[1]))

    ans = EVAL / args.answer if not Path(args.answer).is_absolute() else Path(args.answer)
    head = [ln for ln in ans.read_text(encoding="utf-8").splitlines() if ln.startswith("#")] if ans.exists() else []
    head = [ln for ln in head if not ln.startswith("# 사람") and not ln.startswith("# 변환")]
    head.append("# 사람: " + ", ".join(f"{seat[p]}={names.get(p, p)}" for p in sorted(seat, key=lambda p: seat[p])))
    head.append(f"# 변환: {args.cue} {args.round}라운드, 박수 {args.offset:.1f}초, 자리 {args.seat}"
                + (", 안경다리=other" if args.glasses_other else ""))
    ans.write_text("\n".join(head + [x[2] for x in lines]) + "\n", encoding="utf-8")
    kinds = {}
    for *_, ln in lines:
        k = ln.split("|")[2].strip()
        kinds[k] = kinds.get(k, 0) + 1
    print(f"{ans.name}: {len(lines)}줄  " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

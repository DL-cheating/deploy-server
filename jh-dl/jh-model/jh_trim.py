"""
결과 앞부분 잘라내기 (각도 맞추느라 늦게 시작했을 때)

녹화 N초부터를 '시험 시작'으로 보고, 그 전 사건은 빼고 시간을 N초만큼 당겨서 다시 셉니다.
  - 새 파일: results/summary_<시간>_from<N>.json, results/events_<시간>_from<N>.csv
  - clock(실제 시각)과 video·clip(녹화 파일 안 위치)은 그대로 둠 (녹화 파일은 안 자름)

실행 예
    python jh_trim.py 20261210_160000 --from 35      # 35초부터
    python jh_trim.py --from 1:05                    # 가장 최근 결과, 1분 5초부터
    python jh_trim.py 20261210_162626 --seat S4      # 내 자리만 남김 (다른 자리 결과 빼기)
    python jh_show_result.py 20261210_160000_from35  # 잘라낸 결과 창 보기
"""

import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jh_rules.jh_common import behaviors  # noqa: E402


def sec(x):
    x = str(x).strip()
    if ":" in x:
        m, s = x.split(":")
        return int(m) * 60 + float(s)
    return float(x)


def fmt(s):
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stamp", nargs="?", default="")
    ap.add_argument("--from", dest="start", default="0", help="시험 시작으로 볼 녹화 시간 (초 또는 m:ss)")
    ap.add_argument("--seat", default="", help="이 좌석만 남김 (예: S4, 여러 개는 S1,S4)")
    ap.add_argument("--dir", default="results")
    args = ap.parse_args()

    if args.stamp:
        stamp = args.stamp
    else:
        files = [f for f in glob.glob(os.path.join(args.dir, "summary_*.json")) if "_from" not in f]
        if not files:
            raise SystemExit("results/ 에 결과가 없어요.")
        stamp = os.path.basename(max(files, key=os.path.getmtime))[len("summary_"):-len(".json")]
    n = sec(args.start)

    with open(os.path.join(args.dir, f"summary_{stamp}.json"), encoding="utf-8") as f:
        sm = json.load(f)
    with open(os.path.join(args.dir, f"events_{stamp}.csv"), encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        cols, rows = rd.fieldnames, list(rd)

    only = {x.strip() for x in args.seat.split(",") if x.strip()}
    if only:
        sm["seats"] = [s for s in sm["seats"] if s["seat_id"] in only]
        rows = [r for r in rows if r["seat_id"] in only]
    kept = []
    for r in rows:
        a, b = sec(r["start"]), sec(r["end"])
        if b <= n:
            continue
        a2, b2 = max(a, n) - n, b - n
        r = dict(r, start=fmt(a2), end=fmt(b2), sec=round(b2 - a2, 1) if a < n else r["sec"])
        kept.append(r)

    for s in sm["seats"]:
        ev = [r for r in kept if r["seat_id"] == s["seat_id"]]

        def pick(name):
            return [r for r in ev if r["event"] == name]

        ab, wr = pick("자리비움"), pick("손목 책상 밑") + pick("손목 책상 밖")
        tap, hold = pick("옷 만지기(터치)"), pick("옷 만지기(만짐)")
        s.update({
            "absent": 1 if ab else 0, "absent_count": len(ab),
            "absent_sec": round(sum(float(r["sec"]) for r in ab), 1),
            "wrist_off_count": len(wr), "wrist_off_sec": round(sum(float(r["sec"]) for r in wr), 1),
            "touch_count": len(tap) + len(hold), "touch_tap": len(tap), "touch_hold": len(hold),
            "behaviors": behaviors(ev),
        })
    sm["trimmed_from_sec"] = n
    sm["duration_sec"] = round(max(0.0, sm.get("duration_sec", 0) - n), 1)
    sm["note"] = f"녹화 {fmt(n)}부터를 시험 시작으로 봄"
    for st in sm.get("seats", []):
        st.pop("objects_sec", None)

    tag = f"{stamp}_from{int(n)}" + (f"_{'_'.join(sorted(only))}" if only else "")
    with open(os.path.join(args.dir, f"summary_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(sm, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.dir, f"events_{tag}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(kept)

    print(f"녹화 {fmt(n)}부터 = 시험 00:00  (뺀 사건 {len(rows) - len(kept)}개)")
    print("자리   자리비움(0/1)  손목 책상 밑  옷 만지기 / 동작")
    for s in sm["seats"]:
        print(f"{s['seat_id']:<6} {s['absent']} ({s['absent_sec']:.0f}s)   "
              f"{s['wrist_off_count']}회 ({s['wrist_off_sec']:.0f}s)   "
              f"{s['touch_count']}회 (터치 {s['touch_tap']} · 만짐 {s['touch_hold']})")
    print(f"저장: {args.dir}/summary_{tag}.json, {args.dir}/events_{tag}.csv")


if __name__ == "__main__":
    main()

"""
결과 창 (한국어)

results/summary_*.json + results/events_*.csv 로 결과 창을 띄웁니다.
감독이 끝날 때도 이 창이 뜨고, 나중에 다시 볼 수도 있어요.
결과 창 그림은 results/board_*.png 로도 저장됩니다.

실행 예
    python jh_show_result.py                 # 가장 최근 결과
    python jh_show_result.py 20261210_152344 # 특정 결과 (파일 이름의 시간 부분)
    python jh_show_result.py --no-show       # 창 없이 그림만 저장
"""

import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "C:/Windows/Fonts/malgun.ttf"
FONT_B = "C:/Windows/Fonts/malgunbd.ttf"

# 사건 이름 → (화면 이름, 색 RGB)
EV = {"자리비움": ("자리비움", (255, 90, 90)),
      "손목 책상 밑": ("손목 책상 밑", (255, 90, 255)),
      "손목 책상 밖": ("손목 책상 밑", (255, 90, 255)),  # 12/11 이전 결과 파일
      "옷 만지기(터치)": ("옷 만지기 (터치)", (255, 230, 60)),
      "옷 만지기(만짐)": ("옷 만지기 (만짐)", (255, 170, 40)),
      # 12/11 이전 결과 파일용
      "옷 만지기": ("옷 만지기 덩어리(참고)", (150, 150, 110)),
      "옷 만지기 동작": ("옷 만지기", (255, 230, 60))}


def _font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


def render(sm, ev):
    """요약(dict) + 사건 목록(list of dict) → 결과 창 그림 (BGR)"""
    seats = sm["seats"]
    per_col, cols = 20, 2
    shown = ev[: per_col * cols]
    rows = min(len(shown), per_col)
    W = 1500
    H = 150 + 52 * len(seats) + 70 + 34 * max(rows, 1) + 60
    img = Image.new("RGB", (W, H), (30, 30, 30))
    d = ImageDraw.Draw(img)
    f_t, f_h, f_r, f_e = _font(34, True), _font(24, True), _font(26), _font(21)

    dur = sm.get("duration_sec", 0)
    title = f"결과   {sm.get('start', '')}   (시험 시간 {int(dur // 60):02d}:{int(dur % 60):02d})"
    d.text((30, 25), title, font=f_t, fill=(255, 255, 255))
    if sm.get("trimmed_from_sec"):
        n = sm["trimmed_from_sec"]
        d.text((30, 72), f"녹화 {int(n // 60):02d}:{int(n % 60):02d} 부터를 시험 시작(00:00)으로 봄",
               font=f_e, fill=(180, 180, 180))

    y = 110
    cx = [30, 130, 300, 470, 680]
    touch = any("touch_count" in s for s in seats)  # 12/15: 옷 만지기 제외 후 결과에는 칸 없음 (예전 결과 파일은 그대로 보임)
    heads = ["좌석", "수험번호", "자리비움", "손목 책상 밑"] + (["옷 만지기 (터치 · 만짐)"] if touch else [])
    for x, h in zip(cx, heads):
        d.text((x, y), h, font=f_h, fill=(180, 180, 180))
    y += 42
    for s in seats:
        flag = s["absent"] or s.get("touch_count") or s["wrist_off_count"]
        c = (255, 120, 120) if flag else (190, 255, 190)
        vals = [s["seat_id"], s.get("exam_no") or "-",
                f"{'O' if s['absent'] else 'X'}  ({s.get('absent_sec', 0):.0f}초)",
                f"{s['wrist_off_count']}회  ({s.get('wrist_off_sec', 0):.0f}초)"]
        if touch:
            vals.append(f"{s['touch_count']}회  (터치 {s['touch_tap']} · 만짐 {s['touch_hold']})" if "touch_tap" in s
                        else f"{s.get('touch_moves', '-')}회  (덩어리 {s.get('touch_count', '-')}회)")
        for x, v in zip(cx, vals):
            d.text((x, y), str(v), font=f_r, fill=c)
        y += 52

    y += 20
    d.text((30, y), "감지 기록   좌석   행동            시험 시간 (실제 시각)          길이", font=f_h, fill=(180, 180, 180))
    y0 = y + 42
    if not ev:
        d.text((30, y0), "감지된 행동 없음", font=f_r, fill=(200, 200, 200))
    for i, r in enumerate(shown):
        name, c = EV.get(r["event"], (r["event"], (255, 255, 255)))
        ck = f" ({r.get('clock_start', '')}~{r.get('clock_end', '')})" if r.get("clock_start") else ""
        txt = f"{r['seat_id']}   {name}   {r['start']}~{r['end']}{ck}   {float(r['sec']):.1f}초"
        d.text((30 + 740 * (i // per_col), y0 + 34 * (i % per_col)), txt, font=f_e, fill=c)
    if len(ev) > len(shown):
        d.text((30, H - 45), f"+{len(ev) - len(shown)}개 더 있음 → events 파일 참고", font=f_e, fill=(180, 180, 180))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def show(stamp, folder="results", no_show=False):
    with open(os.path.join(folder, f"summary_{stamp}.json"), encoding="utf-8") as f:
        sm = json.load(f)
    with open(os.path.join(folder, f"events_{stamp}.csv"), encoding="utf-8-sig") as f:
        ev = sorted(csv.DictReader(f), key=lambda r: (r["start"], r["seat_id"]))
    b = render(sm, ev)
    out = os.path.join(folder, f"board_{stamp}.png")
    cv2.imwrite(out, b)
    print(f"[결과 창] {out}")
    if not no_show:
        win = "result  (any key / X to close)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        h, w = b.shape[:2]
        cv2.resizeWindow(win, min(w, 1500), min(h, 900))
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
        cv2.imshow(win, b)
        while cv2.waitKey(100) == -1 and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 1:
            pass
        cv2.destroyAllWindows()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stamp", nargs="?", default="", help="결과 파일 이름의 시간 부분 (비우면 가장 최근)")
    ap.add_argument("--dir", default="results")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    if args.stamp:
        stamp = args.stamp
    else:
        files = sorted(glob.glob(os.path.join(args.dir, "summary_*.json")), key=os.path.getmtime)
        if not files:
            raise SystemExit("results/ 에 결과가 없어요.")
        stamp = os.path.basename(files[-1])[len("summary_"):-len(".json")]
    show(stamp, args.dir, args.no_show)


if __name__ == "__main__":
    main()

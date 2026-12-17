"""T1 촬영본 라벨 검토용 시트: 한 사람(자리 영역)의 연속 크롭을 시각과 함께 격자로 저장.
    ../.venv/bin/python src/preprocessing/t1_sheet.py r1 FL 50 80 0.5 out.jpg
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R  # noqa: E402
from prepare_t1 import SRC, VIDEOS

# 자리 영역(1920x1080 기준, 사람 + 책상) — 검토용 고정 영역
SEATS = dict(FL=(600, 640, 1010, 1010), BL=(760, 560, 1020, 800), BR=(1150, 540, 1470, 800), FR=(1230, 640, 1680, 1010))
WIDE = dict(L=(560, 540, 1060, 1020), R=(1130, 520, 1700, 1020), ALL=(380, 460, 1920, 1080))


def sheet(vid, seat, t0, t1, step, out, cols=8, cw=300):
    x0, y0, x1, y1 = {**SEATS, **WIDE}[seat]
    c = cv2.VideoCapture(R(f"{SRC}/{VIDEOS[vid]}"))
    tiles = []
    t = t0
    while t <= t1 + 1e-6:
        c.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, im = c.read()
        if not ok:
            break
        cr = im[y0:y1, x0:x1]
        cr = cv2.resize(cr, (cw, int(cw * cr.shape[0] / cr.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.putText(cr, f"{t:.1f}", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(cr, f"{t:.1f}", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(cr)
        t += step
    h = tiles[0].shape[0]
    rows = []
    for i in range(0, len(tiles), cols):
        r = tiles[i:i + cols]
        r += [np.zeros_like(tiles[0])] * (cols - len(r))
        rows.append(np.hstack(r))
    cv2.imwrite(R(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    a = sys.argv
    sheet(a[1], a[2], float(a[3]), float(a[4]), float(a[5]), a[6], *(int(x) for x in a[7:]))

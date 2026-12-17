"""책상 윗면 경계 자동 찾기 (12/11, 12/12: 책상 색을 처음 몇 초에 배움 → 흰 책상이 아니어도 됨)

사람 1명 앞에 있는 흰 책상 윗면을 사진에서 찾아 [x1, 윗면(몸 쪽 모서리), x2, 앞 모서리] 를 돌려줌.
  - 흰색 = 밝고(V) 색이 거의 없는(S) 픽셀. 바닥·벽·회색 옷은 이보다 어두워서 안 섞임 (조원 영상: 책상 V 225~245, 바닥 128, 벽 112)
  - 어깨선 아래로 내려가며, 사람 폭 안에서 흰 픽셀이 WHITE_FRAC 이상인 줄이 연달아 나오는 첫 줄 = 몸 쪽 모서리
  - 거기서 더 내려가 흰 픽셀이 확 줄어드는 줄 = 앞(카메라 쪽) 모서리
  - 팔·시험지가 책상 위에 있어도 되게, 사람 폭 전체가 아니라 비율로 봄
못 찾으면 None → 예전 방식(손목 높이로 짐작)으로 대신함.
"""

import cv2
import numpy as np

WHITE_V = 200       # 이 밝기 이상 (임의값)
WHITE_S = 45        # 이 채도 이하 (임의값)
WHITE_FRAC = 0.25   # 한 줄에서 흰 픽셀이 이 비율 이상이면 '책상 줄' (팔·앞사람 머리가 일부 가려도 되게, 임의값)
END_FRAC = 0.15     # 앞 모서리: 흰 픽셀이 이 비율 아래로 떨어지는 줄
RUN = 0.08          # 책상 줄이 어깨 너비의 이 비율만큼 연달아 이어져야 진짜 책상 (작은 흰 물건 무시)
START = 0.3         # 어깨선에서 어깨 너비의 이 비율 아래부터 찾기 (흰 옷깃 무시)
MAX_DEPTH = 1.3     # 어깨선에서 어깨 너비의 이 비율 아래까지만 찾기 (뒷줄 사람이 앞줄 책상을 잡지 않게)


COLOR_DIST = 22    # 배운 책상 색과 Lab 거리가 이 안이면 책상 (임의값)
PAPER_V = 200      # 시험지·공책(아주 밝고 색 없음)은 책상 색과 달라도 '책상 위'
PAPER_S = 45


def white_mask(frame):
    """(예전) 흰 책상 고정. 책상 색을 못 배웠을 때만 씀"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return (hsv[..., 2] >= WHITE_V) & (hsv[..., 1] <= WHITE_S)


def learn_desk_color(frame, people):
    """처음 자리 훑을 때: 사람마다 손 올려 둔 높이의 '양옆' 책상에서 색을 뽑아 가장 흔한 색 = 책상 색 (Lab).
    가운데는 시험지가 있을 수 있어서 피함. 못 뽑으면 None (12/12: 흰색 고정 대신, 다른 색 책상 대비)"""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    H, W = frame.shape[:2]
    samples = []
    for p in people:
        k, kc = p["kxy"], p["kc"]
        if min(kc[5], kc[6]) < 0.5:
            continue
        wr = [k[j][1] for j in (9, 10) if kc[j] >= 0.5]
        if not wr:
            continue
        sw = abs(k[5][0] - k[6][0])
        x1, x2 = p["box"][0], p["box"][2]
        y1, y2 = int(max(wr) + 0.05 * sw), int(min(H, max(wr) + 0.35 * sw))
        for a, b in ((x1 - 0.6 * sw, x1 - 0.1 * sw), (x2 + 0.1 * sw, x2 + 0.6 * sw)):
            a, b = int(max(0, a)), int(min(W, b))
            if b - a < 3 or y2 - y1 < 3:
                continue
            ys, xs = np.mgrid[y1:y2:3, a:b:3]
            samples.append(lab[(ys * W + xs).ravel()])
    if not samples:
        return None
    s = np.concatenate(samples).astype(int)
    q = s // 8
    keys, counts = np.unique(q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2], return_counts=True)
    top = keys[np.argmax(counts)]
    m = (q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]) == top
    return s[m].mean(axis=0)


def desk_mask(frame, color):
    """배운 책상 색에 가까운 픽셀 + 밝은 종이. color 가 None 이면 흰 책상 고정"""
    if color is None:
        return white_mask(frame)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = np.sqrt(((lab - np.asarray(color, dtype=np.float32)) ** 2).sum(axis=2))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    paper = (hsv[..., 2] >= PAPER_V) & (hsv[..., 1] <= PAPER_S)
    return (d <= COLOR_DIST) | paper


def find_desk(mask, person):
    """mask: white_mask 결과, person: {"box", "kxy", "kc"} → [x1, top, x2, bottom] 또는 None"""
    k, kc = person["kxy"], person["kc"]
    x1, y1, x2, y2 = [int(v) for v in person["box"]]
    H, W = mask.shape
    if min(kc[5], kc[6]) >= 0.5:
        sw = abs(k[5][0] - k[6][0])
        sh_y = (k[5][1] + k[6][1]) / 2
        cx = (k[5][0] + k[6][0]) / 2
    else:
        sw = (x2 - x1) / 2
        sh_y = y1 + (y2 - y1) * 0.25
        cx = (x1 + x2) / 2
    sw = max(sw, 10)
    bx1, bx2 = int(max(0, cx - 1.0 * sw)), int(min(W, cx + 1.0 * sw))
    ys, ye = int(sh_y + START * sw), int(min(H, sh_y + MAX_DEPTH * sw + RUN * sw + 2))
    if ye - ys < 5 or bx2 - bx1 < 5:
        return None
    frac = mask[ys:ye, bx1:bx2].mean(axis=1)
    run = max(2, int(RUN * sw))
    top = None
    for i in range(len(frac) - run):
        if (frac[i:i + run] >= WHITE_FRAC).all():
            top = i
            break
    if top is None:
        return None
    # 앞 모서리: 더 아래까지 보고 흰 줄이 끝나는 곳 (못 찾으면 어깨 너비 0.6 만큼)
    ye2 = int(min(H, ys + top + 2.0 * sw))
    frac2 = mask[ys + top:ye2, bx1:bx2].mean(axis=1)
    bottom = None
    for i in range(run, len(frac2) - run):
        if (frac2[i:i + run] < END_FRAC).all():
            bottom = i
            break
    if bottom is None or bottom < 0.3 * sw:
        bottom = int(0.6 * sw)
    return [bx1, ys + top, bx2, ys + top + bottom]

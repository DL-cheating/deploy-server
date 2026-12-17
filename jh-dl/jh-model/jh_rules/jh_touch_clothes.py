"""3) 옷(얼굴 밑) 만지기 → 백엔드 출력 횟수

방법: YOLO pose
  손목이 '양 어깨 사이 & 쇄골 ~ 배(책상 윗면 위)' 영역 안에 닿으면 1회.
  쇄골보다 위(목, 턱 괴기)는 정상 행동으로 보고 세지 않음 (12/11)
  쇄골선은 어깨와 얼굴 위치 중 더 아래 것으로 정하고, 얼굴 가까이 있는 손은 빼고 셈 (12/11 조원 영상)
    → 귀·머리카락·안경 주변은 다른 팀원 담당, 목·턱 괴기는 정상 행동
    → 관절로는 턱 괴기와 목 만지기를 구분할 수 없었는데, 둘 다 안 세면 구분할 필요가 없음
  (→ 이미지) 단계: 12/11 상반신 이미지로 학습해 봤지만 녹화 1개로는 진짜 만지기를 놓쳐서 뺌
  12/13: 손 인식(MediaPipe, jh_hands.py)으로 손 모양까지 봄 → 책상에 붙은 손(필기), 어깨선 위로 올라간 손(귀·머리·안경),
         손가락을 세운 손(턱 괴기, 얼굴로 가는 손)은 빼고, 손을 못 찾으면 안 셈. 손 인식이 없으면 예전 방식
  12/13: 마지막으로 손 사진 판정 모델(jh_touch_cls.py, 우리 녹화로 학습)이 '옷을 만지는 손'이라고 해야 셈
  12/13: 그리고 시간 흐름 모델(jh_touch_seq.py, 1D-CNN)이 앞뒤 움직임을 보고 '옷 만지기'라고 해야 셈 (판정 0.6초 늦음)
"""

import math

from . import jh_hands, jh_touch_cls
from .jh_common import KP_CONF, L_SH, L_WR, R_SH, R_WR, inside

FACE = (0, 1, 2, 3, 4)  # 코, 눈, 귀

NAME = "옷 만지기"
TOUCH_SEC = 1.0   # 임의값 (12/10: 2초 → 1.5초 → 1초, 감지를 잘 못해서)

# 세기 (임의값, 팀이 세는 기준을 정하면 조정): 손이 영역에 닿을 때마다 1회
#   0.1초 이상 닿으면 1회, MOVE_RELEASE_SEC 이상 떼야 다음 회 (그 안에 다시 만지면 같은 1회 + 전체 시간)
#   그 1회의 시간이 HOLD_SEC 미만이면 '터치'(잠깐 닿음), 이상이면 '만짐'(오래 만짐)  (12/11)
MODE = "ens"  # 12/15: "ens" = 평가 영상으로 학습한 두 모델 평균 (jh_touch_ens.py), "rule" = 예전 방식(영역·손 모양·손 사진·흐름 모델)
TAP_NAME = "옷 만지기(터치)"
HOLD_NAME = "옷 만지기(만짐)"
HOLD_SEC = TOUCH_SEC
MOVE_PRESS_SEC = 0.1   # 임의값 (12/10: 0.3 → 0.1초, 살짝 닿는 것도 셈)
MOVE_RELEASE_SEC = 2.0  # 12/11: 0.5 → 2초. 짧은 시간 안에 여러 번 만지면 따로 세지 않고 1회 + 전체 시간으로 기록 (임의값)
MOVE_RELEASE_MISS = 2  # 떼었다고 보려면 '영역 밖' 판정이 연달아 이만큼 (12/11: 한 장면만 놓쳐도 쪼개져서)
SIDE = 0.2    # 영역을 어깨 너비의 이 비율만큼 좌우로 넓힘 (12/10 녹화본으로 조정: 0.1 → 0.2)
COLLAR = 0.2  # 영역 위쪽 = 어깨선에서 어깨 너비의 이 비율만큼 아래 (대략 쇄골) (12/11, 임의값)
              #   목·턱을 만지면 손목 관절은 손가락보다 아래라 어깨선 0 ~ 0.27 에 찍힘 (오전 학습용 녹화)
              #   → 0.2: 턱 괴기 3/3, 목 5/6 안 셈 / 상반신 6/6, 팔 5/6, 어깨 4/6 셈 (노트북 각도 기준)
CHEST = 0.8   # 어깨선에서 어깨 너비의 이 비율만큼 아래까지 (12/10 녹화본으로 조정: 0.7 → 0.8)
DESK_GAP = 0.2   # 단, 책상 윗면보다 어깨 너비의 이 비율만큼 위까지만 → 책상 위에서 필기하는 손은 제외
                 #   (12/11 조원 영상: 10px 이면 책상 가장자리에 둔 손이 대부분 오탐 → 0.2, 임의값)
FACE_GAP = 0.4   # 영역 위쪽은 얼굴(코·눈·귀) 가장 아래보다 어깨 너비의 이 비율만큼 아래부터 (임의값)
                 #   높은 카메라에서 고개를 숙이면 얼굴이 어깨선 가까이 내려와, 어깨만 보면 귀·턱 만지기가 쇄골 아래로 찍힘
FACE_R = 0.7     # 손목이 얼굴 관절에서 어깨 너비의 이 비율 안이면 얼굴 만지기로 보고 안 셈 (임의값)
FACE_CONF = 0.5
# 12/13 손 인식 기준 (어깨 너비 대비, 모두 임의값. 조원 영상에서 진짜 6건 유지 + 오탐 31 → 12)
HAND_DESK = 0.2   # 손 가장 아래가 책상(평소 손목 높이)보다 이만큼 위여야 함 → 책상에 붙은 손(필기) 제외
HAND_TOP = -0.1   # 손 가장 위가 어깨선보다 이만큼 넘게 위면 제외 (귀·머리·안경)
HAND_UP = 0.2     # 손가락 뿌리(중지)가 손목보다 이만큼 넘게 위면 제외 (손을 세움 = 턱 괴기·얼굴로 가는 손)
FRAME = None      # 부르는 쪽이 현재 화면을 넣어 줌 (없으면 손 인식 안 함)
TRACE = None      # 12/14: 리스트를 넣어 주면 가슴 영역에 들어온 손마다 (자리, 손목, 손 모양 통과, 손 사진) 기록 (학습·분석용)
WR_CONF = 0.4     # 옷을 쥐면 손목이 가려져 신뢰도가 떨어져서, 이 규칙만 기준을 낮춤 (0.5 → 0.4)


def zone(person, seat=None):
    """쇄골 ~ 배 영역 (x1, y1, x2, y2). 양 어깨가 안 보이면 None"""
    k, kc = person["kxy"], person["kc"]
    if min(kc[L_SH], kc[R_SH]) < KP_CONF:
        return None
    sx1, sx2 = sorted([k[L_SH][0], k[R_SH][0]])
    sw = sx2 - sx1
    sh_y = (k[L_SH][1] + k[R_SH][1]) / 2
    top = sh_y + COLLAR * sw
    face = [k[j][1] for j in FACE if kc[j] >= FACE_CONF]
    if face:
        top = max(top, max(face) + FACE_GAP * sw)
    bottom = sh_y + CHEST * sw
    if seat is not None:
        desk = seat.get("desk_wr") or seat["desk"]  # 평소 손목 높이로 짐작한 책상 (사진 책상보다 이 규칙엔 잘 맞음, 12/11)
        bottom = min(bottom, desk[1] - DESK_GAP * sw)
    if bottom <= top:
        return None
    return (sx1 - SIDE * sw, top, sx2 + SIDE * sw, bottom)


def judge(person, seat):
    return bool(candidates(person, seat))


def candidates(person, seat):
    """한 장면만 보고 '옷 만지기'일 수 있는 손목 번호들 (시간 흐름 모델은 jh_touch_seq.Delay 에서 따로)"""
    if person is None:
        return []
    k = person["kxy"]
    sw = abs(k[L_SH][0] - k[R_SH][0])
    hands = None
    out = []
    for j in (L_WR, R_WR):
        if not wrist_in(person, seat, j):
            continue
        if hands is None:
            hands = jh_hands.find(FRAME, person) if FRAME is not None else False
        if hands is False or hands is None:
            out.append(j)  # 손 인식 없음 → 예전 방식
            continue
        ok = hand_ok(jh_hands.match(hands, k[j], sw), k, sw, seat)
        if TRACE is not None:
            TRACE.append((seat["id"] if seat else None, j, ok, jh_touch_cls.crop(FRAME, person, j)))
        if not ok:
            continue
        p = jh_touch_cls.prob(FRAME, person, j)
        if p is None or p >= jh_touch_cls.CLS_THR:  # 모델이 없으면 손 모양 규칙까지만
            out.append(j)
    return out


def wrist_in(person, seat, j):
    """손목 j 가 가슴 영역 안이고 얼굴 가까이가 아닌지 (학습 데이터 고를 때도 씀)"""
    z = zone(person, seat)
    if z is None:
        return False
    k, kc = person["kxy"], person["kc"]
    if kc[j] < WR_CONF or not inside(k[j], z):
        return False
    sw = abs(k[L_SH][0] - k[R_SH][0])
    face = [k[f] for f in FACE if kc[f] >= FACE_CONF]
    return not (face and min(math.hypot(k[j][0] - f[0], k[j][1] - f[1]) for f in face) < FACE_R * sw)


def hand_ok(h, k, sw, seat):
    """손 모양으로 봤을 때 옷을 만지는 손인지 (12/13)"""
    if h is None:
        return False  # 손을 못 찾음 → 안 셈
    sh_y = (k[L_SH][1] + k[R_SH][1]) / 2
    if seat is not None:
        desk = seat.get("desk_wr") or seat["desk"]
        if (desk[1] - h[:, 1].max()) / sw < HAND_DESK:
            return False  # 책상에 붙은 손
    if (h[:, 1].min() - sh_y) / sw < HAND_TOP:
        return False      # 어깨선 위로 올라간 손
    if (h[0, 1] - h[9, 1]) / sw > HAND_UP:
        return False      # 손가락을 세운 손
    return True

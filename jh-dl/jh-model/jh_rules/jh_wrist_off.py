"""2) 손목 책상 위에 없음 → 백엔드 출력 횟수, 가중치 x 2 (사전경고 했음)

방법: YOLO pose
  '손이나 손목이 책상 밑으로 간 것'만 셈. 한 손만 내려가도 됨.

  12/11 저녁 (자리 먼저 훑을 때): 사람마다 '평소 자세'와 비교
    - 처음 몇 초 동안 팔을 책상 위에 올려 둔 자세(팔꿈치·손목 위치)를 자리마다 저장 (arm_pose)
    - 손목이 평소보다 어깨 너비의 DROP 이상 아래로 내려가고, 책상 윗면(사진에서 찾은 흰 윗면) 근처 이하에 있으면 '책상 밑'
    - 그 상태가 WRIST_SEC 이상 이어지면 1회
    조원 5명 영상(5:36) + 조원 메모로 채점: 잡음 17/23 그대로, 오탐 44 → 23 (예전 '책상 모서리 띠' 방식 대비)
    - 12/12: 손이 책상 밑으로 들어가 안 보이면 AI 가 손목을 앞사람 머리 위에 찍음 → 그 손목은 '안 보임'으로 보고,
      직전에 손목이 평소보다 내려가 있었으면 '책상 밑' (HIDE_EDGE)
  평소 자세가 없으면 (seats.json 으로 실행) 예전 방식:
    - 손목이 책상의 몸 쪽 모서리 띠에 걸림 / 모서리 근처에서 사라짐 → '책상 밑'

  세지 않는 것 (12/11): 손목이 화면 밖으로 나감, 공중에서 팔을 휘저음, 얼굴·옷 쪽으로 올라감
    → 팔 휘젓기 같은 동작은 다른 팀원 담당이라 섞이지 않게 함
"""

import numpy as np

from .jh_common import KP_CONF, L_SH, L_WR, R_SH, R_WR, occluded

NAME = "손목 책상 밑"
OLD_NAME = "손목 책상 밖"  # 12/11 이전 결과 파일 이름
WRIST_SEC = 1.5   # 12/11: 2초 → 1.5초 (조원 영상에서 짧게 내린 손을 놓쳐서, 임의값)

# 평소 자세 비교 (12/11 조원 영상으로 정한 임의값)
DROP = 0.2        # 손목이 평소보다 어깨 너비의 이 비율 이상 아래로 내려가면
DESK_FAR = 9.0    # 그리고 손목이 책상 윗면보다 어깨 너비의 이 비율보다 더 안쪽(책상 위 깊숙이)이면 책상 위 (12/12)
DESK_NEAR = -0.05  # 그리고 손목이 책상 윗면보다 어깨 너비의 이 비율 위 ~ 그 아래에 있으면 (책상 위로 들어 올린 손 제외)

# 예전 방식: 책상 모서리 띠
EDGE_IN = 0.2     # 모서리에서 책상 안쪽(필기하는 쪽)으로 책상 높이의 이 비율까지
EDGE_OUT = 0.0    # 모서리에서 몸 쪽(위)으로 책상 높이의 이 비율까지

HIDE_EDGE = 0.05  # 손목이 사라졌을 때(앞사람 머리 위에 찍힘), 직전에 평소보다 이만큼 이상 내려가 있었으면 '책상 밑' (12/12, 임의값)
                  #   조원 영상: 조원1이 책상 밑으로 손을 넣으면 AI 가 손목을 앞사람(조원3) 머리 위에 찍음 → 손목 F1 0.57 → 0.61

HIDE_ELBOW = 0.13  # (12/12 조원 영상) 사라진 손목 쪽 팔꿈치가 평소보다 어깨 너비의 이만큼 이상 내려가 있어야 함 (손을 내리면 팔꿈치도 내려감)
HIDE_CONF = 1.01   # 앞사람 머리 위에 찍힌 손목의 AI 확실도가 이 값보다 낮을 때만 '사라짐' (진짜 손이면 확실도가 높음)

SMALL_DROP = 0.1  # 12/15: 조금(이 비율 이상)만 내려가도 확실도가 SMALL_CONF 미만이면 '책상 밑' (9.0 = 안 씀, 임의값)
#   손이 책상 밑으로 들어가면 손목 점이 모서리에 걸려 조금만 내려가고 흐릿해짐. 9개 영상 F1 0.74 → 0.82, 오탐 그대로
SMALL_CONF = 0.8  # 임의값
VANISH_CONF = 0.0  # 12/15 실험: 손목 확신도가 이 값 미만(안 보임)이고 앞사람 가림 없고 팔꿈치가 보이며 내려가 있으면 '책상 밑' (0 = 안 씀)
#   12/15 시험(0.5로 켬): 9개 영상 42/52 오탐 9 F1 0.83 (끔 0.82). 늘어난 건 1건뿐이고 다른 고사장(먼 자리·어두움·검은 소매·물건 가림) 오탐 위험 → 꺼 둠. Desktop/오후 최종 시험 때 켜고 끈 결과 비교 예정
VANISH_EL = 0.0    # 그 팔꿈치가 평소보다 어깨 너비의 이만큼 이상 내려가 있어야 함
VANISH_OCC = 0.0   # 앞사람에 가린 정도가 이 값 이하일 때만
VIS_CONF = 0.92   # 보이는 손목이 내려가도, AI 확실도가 이 값보다 낮을 때만 '책상 밑' (12/12)
                  #   책상 밑으로 내린 손은 모서리에 반쯤 가려 확실도가 낮고(0.76~0.88), 책상 위에서 팔을 편 손은 다 보여서 높음(0.95)

LOW_CONF = False  # 확실도 높은(다 보이는) 손은 '내려가던 중'으로 기억하지 않음
HIDE_SAME = True  # 사라진 손목은 '같은 손'이 직전에 내려가던 중이었는지로 봄 (False = 두 손 중 더 내려간 쪽, 예전 방식)

L_EL, R_EL = 7, 8
PEOPLE = []   # 이번 장면의 모든 사람 (감독 프로그램이 장면마다 넣어 줌) → 앞사람 머리 위 손목 찾기용
_low = {}     # 자리 → 마지막으로 보인 손목이 평소보다 내려간 정도 (어깨 너비 단위)
LEARN_N = 15  # 처음 5초에 손목이 가려져 못 배웠으면, 나중에 손목이 '확실히 보인' 장면을 이만큼 모아 평소 위치로 씀 (12/12)
LOW_FAR = 9.0     # 손목이 책상 윗면 선보다 어깨 너비의 이만큼 넘게 아래면 '내려가던 중'으로 기억하지 않음
HIDE_MEM = 999.0  # 사라지기 전 마지막으로 보인 지 이 초 이내일 때만 '내려가던 손이 사라짐'
NOW = None        # 지금 시각(초). 감독 프로그램이 장면마다 넣어 줌
_low_t = {}
EL_HIDE = 0.18    # 팔이 가린 장면: 팔꿈치가 평소보다 어깨 너비의 이만큼 이상 내려가면 '책상 밑' (12/13, 조원 영상에 맞춘 값)
EL_VETO = True    # 그쪽 손목이 앞사람 머리 위가 아닌 곳에 제대로 보이면 팔꿈치를 안 씀 (12/13)
EL_CONF = 0.85    # 그 팔꿈치의 AI 확실도가 이 이상일 때만
SW_MAX = 9.0      # 어깨 너비가 평소의 이 배보다 넓으면(앞으로 숙이거나 다르게 앉음) 판단 안 함 (12/13)
UP_MAX = -9.0     # 한 손목이 평소보다 어깨 너비의 이만큼 넘게 위에 있으면(얼굴 쪽으로 듦) 판단 안 함 (12/13, -9 = 안 씀)
SW_MIN = 0.0      # 어깨 너비가 평소의 이 배보다 좁으면(몸을 돌림) 이 장면은 판단 안 함 (12/12)
DX_MAX = 0.5      # 어깨 가운데가 자리에서 평소 어깨 너비의 이만큼 넘게 옆으로 옮겨 가면 판단 안 함
TILT_MAX = 0.3    # 어깨 높이 차이가 어깨 너비의 이 비율을 넘으면(몸을 옆으로 기울임) 이 장면은 판단 안 함
BASE_UP = 0.2      # 평소 자세를 배울 때, 손목이 팔꿈치보다 어깨 너비의 이만큼 넘게 위면 버림 (12/13)
RELEARN_SEC = 3.0  # 자리 복귀·앞사람 떠남/복귀 때 평소 자세를 이 초 동안 다시 배움 (그동안 판단 안 함, 12/13)
AWAY_SEC = 5.0     # 자리에 이 초 넘게 사람이 없다가 나타나면 '복귀'
_relearn, _away, _front_seen, _front_left = {}, {}, set(), set()
ARRIVE_SEC = 0.0  # 앞사람이 복귀한 지 이 초가 안 됐으면 '손 사라짐' 판정을 안 함 (자리 비웠다 돌아온 앞사람 → 12/12)
FRONT_GAP = 10.0  # 앞사람이 이 초 넘게 안 보였다가 다시 오면 '자리 비웠다 복귀'로 봄
_front_t, _front_last = {}, {}
RELEARN_N = 60    # 보인 손 위치가 이만큼 모이면 평소 위치를 최근 것들의 중앙값으로 고침 (0 = 안 고침)
                  #   12/14: 1~3라운드 영상에서 시작 박수 때 손을 든 자세를 '평소'로 배워서, 그냥 필기해도 '책상 밑'(B 16회 오탐)
                  #   → 처음 5초만 믿지 않고 계속 고침 (임의값)
RELEARN_W = 5000  # 최근 이만큼만 씀 (12/14: 300 → 5000 ≈ 영상 전체. 300(약 20초)이면 책상 밑 손까지 '평소'로 배워서
                  #   조원 영상 손목 0.87 → 0.76. 5000 이면 새 영상 4개 오탐 17 → 6, 조원 영상 0.84, 5개 합계 0.66 → 0.75)
RELEARN_CONF = KP_CONF  # 이 확실도 이상인 손 위치만 모음 (12/14: 0.92 → 0.5, 0.92 이상은 너무 드물어 거의 안 고쳐짐)
_hist = {}
_seen = {}    # (자리, 손목) → 확실히 보인 장면의 손목 높이들 (평소 위치를 아직 못 배웠을 때만 모음)
_last = {}  # (자리, 손목) → 마지막으로 보인 곳이 '책상 모서리'였는지 (예전 방식)


def arm_pose(person):
    """[팔꿈치L, 팔꿈치R, 손목L, 손목R] 위치 (어깨 중심 기준, 어깨 너비 단위). 어깨가 안 보이면 None.
    안 보이는 관절은 nan → 여러 장면의 중앙값을 평소 자세로 씀"""
    k, kc = person["kxy"], person["kc"]
    if min(kc[L_SH], kc[R_SH]) < KP_CONF:
        return None
    sw = abs(k[L_SH][0] - k[R_SH][0])
    if sw < 1:
        return None
    ox, oy = (k[L_SH][0] + k[R_SH][0]) / 2, (k[L_SH][1] + k[R_SH][1]) / 2
    nan = float("nan")
    # 12/12: 앞사람 머리 위에 찍힌 손목은 진짜 손목이 아님 → 배우지 않음 (PEOPLE 은 부르는 쪽이 넣어 줌)
    out = [[float(k[j][0] - ox) / sw, float(k[j][1] - oy) / sw]
           if kc[j] >= KP_CONF and not (j in (L_WR, R_WR) and on_front_head(person, j)) else [nan, nan]
           for j in (L_EL, R_EL, L_WR, R_WR)]
    # 12/13: 책상에 올려 둔 손은 팔꿈치보다 위로 올라가지 않음 → 팔꿈치보다 BASE_UP 넘게 위에 찍힌 손목은 잘못 찍힌 점
    for w, e in ((2, 0), (3, 1)):
        if out[w][1] == out[w][1] and out[e][1] == out[e][1] and out[w][1] < out[e][1] - BASE_UP:
            out[w] = [nan, nan]
    return out


BASE_DESK = -0.25  # 12/14: 평소 자세는 손목이 책상 윗면 선보다 어깨 너비의 이 비율 위 ~ 그 아래(=책상 위에 올린 손)일 때만 배움
                   #   촬영 시작 박수처럼 손을 책상 위 공중으로 든 장면은 버림 (임의값. -0.25: 7개 영상 손목 0.77 → 0.71, 조원 영상 0.84 → 0.78 — 책상선이 실제보다 낮게 잡혀 평소 손 일부도 빠짐)


def shoulder_frame(person):
    """(어깨 가운데 y, 어깨 너비). 어깨가 안 보이면 None"""
    k, kc = person["kxy"], person["kc"]
    if min(kc[L_SH], kc[R_SH]) < KP_CONF:
        return None
    sw = abs(k[L_SH][0] - k[R_SH][0])
    return ((k[L_SH][1] + k[R_SH][1]) / 2, sw) if sw >= 1 else None


def desk_pose(ap, sh, top):
    """arm_pose 에서 책상 위에 올린 손목만 남김 (책상보다 위로 든 손목은 nan).
    두 손 다 들었으면(박수 등) 팔꿈치도 nan → 그 장면은 평소 자세에 안 씀"""
    if ap is None or sh is None:
        return None
    oy, sw = sh
    t = (top - oy) / sw + BASE_DESK  # 책상 윗면 선 (어깨 기준, 어깨 너비 단위)
    nan = float("nan")
    out = [list(a) for a in ap]
    for w in (2, 3):
        if not (out[w][1] == out[w][1] and out[w][1] >= t):
            out[w] = [nan, nan]
    if out[2][1] != out[2][1] and out[3][1] != out[3][1]:
        out[0], out[1] = [nan, nan], [nan, nan]
    return out


def judge(person, seat):
    if seat.get("base") is not None:
        return judge_base(person, seat)
    return judge_edge(person, seat)


def head_box(q):
    """앞사람 머리 영역 (박스 위 ~ 어깨선 조금 아래, 어깨 폭)"""
    k, c, b = q["kxy"], q["kc"], q["box"]
    if min(c[L_SH], c[R_SH]) >= KP_CONF:
        sw = abs(k[L_SH][0] - k[R_SH][0])
        sy = (k[L_SH][1] + k[R_SH][1]) / 2
        cx = (k[L_SH][0] + k[R_SH][0]) / 2
        return (cx - 0.55 * sw, b[1] - 5, cx + 0.55 * sw, sy + 0.1 * sw)
    return (b[0], b[1], b[2], b[1] + (b[3] - b[1]) * 0.35)


def on_front_head(person, j):
    """손목 j 가 앞사람(박스 아래가 더 아래) 머리 위에 찍혔는지 = 진짜 손목은 안 보임"""
    x, y = person["kxy"][j]
    for q in PEOPLE:
        if q is person or q["box"][3] <= person["box"][3]:
            continue
        hb = head_box(q)
        if hb[0] <= x <= hb[2] and hb[1] <= y <= hb[3]:
            return True
    return False


def start_relearn(sid):
    if NOW is not None:
        _relearn[sid] = (NOW, [])


def front_cover(person, sw, oy):
    """앞사람 머리가 내 팔 영역(어깨 아래 1.2 어깨너비, 양옆 0.5)을 덮고 있는지"""
    k = person["kxy"]
    x1, x2 = sorted([k[L_SH][0], k[R_SH][0]])
    r = (x1 - 0.5 * sw, oy, x2 + 0.5 * sw, oy + 1.2 * sw)
    for q in PEOPLE:
        if q is person or q["box"][3] <= person["box"][3]:
            continue
        hb = head_box(q)
        if min(r[2], hb[2]) > max(r[0], hb[0]) and min(r[3], hb[3]) > max(r[1], hb[1]):
            return True
    return False


def judge_base(person, seat):
    sid = seat["id"]
    if person is None:
        for key in (sid, (sid, L_WR), (sid, R_WR)):
            _low.pop(key, None)
            _low_t.pop(key, None)
        if NOW is not None:
            _away.setdefault(sid, NOW)  # 자리에 사람이 안 보이기 시작한 시각
        return False
    if NOW is not None and sid in _away:
        if NOW - _away.pop(sid) >= AWAY_SEC:
            start_relearn(sid)  # 자리 비웠다 돌아옴 → 평소 자세 다시 배우기 (12/13)
    k, kc = person["kxy"], person["kc"]
    if min(kc[L_SH], kc[R_SH]) < KP_CONF:
        return False
    sw = abs(k[L_SH][0] - k[R_SH][0])
    if sw < 1:
        return False
    oy = (k[L_SH][1] + k[R_SH][1]) / 2
    top = seat["desk"][1]
    lean = abs(k[L_SH][1] - k[R_SH][1]) / sw > TILT_MAX
    if seat.get("pt"):
        px, _, psw = seat["pt"]
        lean = lean or not (SW_MIN <= sw / psw <= SW_MAX) or abs((k[L_SH][0] + k[R_SH][0]) / 2 - px) / psw > DX_MAX
    if UP_MAX > -9 and seat.get("base") is not None:
        for j, bi in ((L_WR, 2), (R_WR, 3)):
            b = seat["base"][bi][1]
            if kc[j] >= KP_CONF and b == b and not on_front_head(person, j) and (k[j][1] - oy) / sw - b < UP_MAX:
                lean = True  # 한 손을 얼굴 쪽으로 높이 듦 → 몸이 기울어 다른 손도 평소와 비교하기 어려움
    if lean:
        for key in (sid, (sid, L_WR), (sid, R_WR)):
            _low.pop(key, None)  # 돌린 자세에서 본 손 위치는 기억하지 않음
        return False  # 몸을 옆으로 돌리거나 숙여 어깨가 좁아지거나 옮겨 감 → 평소 자세와 비교할 수 없음 (12/12: 조원4 2:34)
    if NOW is not None:
        # 앞사람이 FRONT_GAP 초 넘게 자리를 비우거나(떠남), 비웠다가 돌아오면(복귀)
        # → 내 손이 보이는 정도가 바뀌니 내 평소 자세를 다시 배움 (12/13, 예전엔 복귀 뒤 15초 멈춤)
        if front_cover(person, sw, oy):
            _front_seen.add(sid)
            gone = _front_last.pop(sid, None)
            if gone is not None and NOW - gone >= FRONT_GAP:
                _front_t[sid] = NOW
                start_relearn(sid)
        elif sid in _front_seen:
            gone = _front_last.setdefault(sid, NOW)  # 앞사람이 안 보이기 시작한 시각
            if NOW - gone >= FRONT_GAP and sid not in _front_left:
                _front_left.add(sid)
                start_relearn(sid)
        if sid in _front_left and front_cover(person, sw, oy):
            _front_left.discard(sid)
    if sid in _relearn:
        t0, got = _relearn[sid]
        ap = arm_pose(person)
        if ap is not None:
            got.append(ap)
        if NOW - t0 < RELEARN_SEC:
            return False  # 다시 배우는 중 → 판단 안 함
        del _relearn[sid]
        if got:
            new = np.nanmedian(np.array(got, dtype=float), axis=0)
            for a in range(4):
                for c in range(2):
                    if new[a][c] == new[a][c]:
                        seat["base"][a][c] = float(new[a][c])
        for d in (_low, _low_t, _seen, _hist):
            for key in [x for x in d if x == sid or (isinstance(x, tuple) and x[0] == sid)]:
                d.pop(key, None)
    hidden = []
    for j, e, be in ((L_WR, L_EL, 0), (R_WR, R_EL, 1)):
        h = on_front_head(person, j) and kc[j] < HIDE_CONF
        if h and HIDE_ELBOW > -9:
            eb = seat["base"][be][1]
            h = kc[e] >= KP_CONF and eb == eb and (k[e][1] - oy) / sw - eb >= HIDE_ELBOW
        hidden.append(h)
    for j, h in zip((L_WR, R_WR), hidden):
        # 사라진 그 손이 직전에 내려가던 중이었으면 → 책상 밑 (12/12: 다른 손이 아니라 같은 손 기준)
        fresh = NOW is None or NOW - _low_t.get((sid, j), NOW) <= HIDE_MEM
        if NOW is not None and NOW - _front_t.get(sid, -1e9) < ARRIVE_SEC:
            fresh = False  # 앞사람이 방금 와서 가린 것 → 손이 움직여 사라진 게 아님
        if h and fresh and _low.get((sid, j) if HIDE_SAME else sid, -9) >= HIDE_EDGE:
            return True
    under, lows = False, []
    for (j, bi), hid in zip(((L_WR, 2), (R_WR, 3)), hidden):
        if VANISH_CONF > 0 and kc[j] < VANISH_CONF and not hid and not on_front_head(person, j):
            # 12/15 실험: 앞사람에 안 가렸는데 손목만 안 보이고, 그쪽 팔꿈치는 보이며 평소보다 내려가 있음 → 책상 밑
            e, be = (L_EL, 0) if j == L_WR else (R_EL, 1)
            eb = seat["base"][be][1]
            if (kc[e] >= KP_CONF and eb == eb and (k[e][1] - oy) / sw - eb >= VANISH_EL
                    and occluded(person, PEOPLE) <= VANISH_OCC):
                under = True
        if kc[j] < KP_CONF or hid or on_front_head(person, j):
            continue  # 안 보이거나 앞사람 머리 위에 찍힘 → 이 장면은 이 손목으로 판단하지 않음
        base_y = seat["base"][bi][1]
        if base_y != base_y:  # 처음 5초에 이 손목이 안 보였음 → 보이는 장면에서 배움
            if (k[j][1] - top) / sw < BASE_DESK:
                continue  # 12/14: 책상보다 위로 든 손은 평소 자세로 배우지 않음
            got = _seen.setdefault((sid, j), [])
            got.append((k[j][1] - oy) / sw)
            if len(got) < LEARN_N:
                continue  # 아직 덜 배움 → 판단하지 않음
            base_y = sorted(got)[len(got) // 2]
            seat["base"][bi][1] = base_y
        y = (k[j][1] - oy) / sw
        if RELEARN_N and kc[j] >= RELEARN_CONF:
            # 확실히 보이는(=책상 위) 손 위치를 계속 모아서 평소 위치를 고침 (12/12: 처음에 가려져 잘못 배운 경우 대비)
            h = _hist.setdefault((sid, j), [])
            h.append(y)
            del h[:-RELEARN_W]
            if len(h) >= RELEARN_N:
                base_y = sorted(h)[len(h) // 2]
        drop = y - base_y
        lows.append(drop)
        # 다 보이는(확실도 높은) 손은 책상 위 → '내려가던 중'으로 기억하지 않음 (12/12: 앞사람이 비켰을 때 잘못 배운 평소 위치 때문에 오탐)
        z = (k[j][1] - top) / sw
        if z <= LOW_FAR:  # 책상 모서리보다 너무 아래(지나가는 사람 등)는 기억하지 않음
            _low[(sid, j)] = drop if (kc[j] < VIS_CONF or not LOW_CONF) else min(drop, 0.0)
            _low_t[(sid, j)] = NOW
        if drop >= DROP and kc[j] < VIS_CONF and DESK_NEAR <= (k[j][1] - top) / sw <= DESK_FAR:
            under = True
        # 12/15: 손이 책상 밑으로 들어가면 손목 점이 책상 모서리에 남아 조금만 내려가고 확실도가 떨어짐 (3라운드1 조원3)
        if drop >= SMALL_DROP and kc[j] < SMALL_CONF and DESK_NEAR <= (k[j][1] - top) / sw <= DESK_FAR:
            under = True
    if lows:
        _low[sid] = max(lows)
    return under


def judge_hidden(person, seat):
    """팔이 앞사람에 많이 가린 장면 (12/13): 손목은 못 믿으니 팔꿈치만 봄.
    팔꿈치가 평소보다 EL_HIDE 이상 내려가 있으면 '책상 밑', 아니면 False ('아님')"""
    if person is None or seat.get("base") is None:
        return False
    k, kc = person["kxy"], person["kc"]
    if min(kc[L_SH], kc[R_SH]) < KP_CONF:
        return False
    sw = abs(k[L_SH][0] - k[R_SH][0])
    if sw < 1:
        return False
    oy = (k[L_SH][1] + k[R_SH][1]) / 2
    sid = seat["id"]
    if NOW is not None and NOW - _front_t.get(sid, -1e9) < ARRIVE_SEC:
        return False  # 앞사람이 방금 복귀
    if sid in _relearn:
        return False  # 평소 자세 다시 배우는 중
    if abs(k[L_SH][1] - k[R_SH][1]) / sw > TILT_MAX:
        return False  # 몸 기울임
    if seat.get("pt") and (abs((k[L_SH][0] + k[R_SH][0]) / 2 - seat["pt"][0]) / seat["pt"][2] > DX_MAX
                           or not (SW_MIN <= sw / seat["pt"][2] <= SW_MAX)):
        return False  # 몸이 옆으로 옮겨 가거나 앞뒤로 움직임
    for j, bi in ((L_WR, 2), (R_WR, 3)):
        b = seat["base"][bi][1]
        if UP_MAX > -9 and kc[j] >= KP_CONF and b == b and not on_front_head(person, j) and (k[j][1] - oy) / sw - b < UP_MAX:
            return False  # 한 손을 얼굴 쪽으로 높이 듦
    for e, j, be in ((L_EL, L_WR, 0), (R_EL, R_WR, 1)):
        if EL_VETO and kc[j] >= KP_CONF and not on_front_head(person, j):
            continue  # 이 손목은 제대로 보임(앞사람 머리 위 아님) → 팔꿈치 말고 손목 판정을 믿음 (손을 얼굴 쪽으로 들어도 팔꿈치는 내려감)
        b = seat["base"][be][1]
        if kc[e] >= EL_CONF and b == b and (k[e][1] - oy) / sw - b >= EL_HIDE:
            return True
    return False


def judge_edge(person, seat):
    sid = seat["id"]
    if person is None:
        _last.pop((sid, L_WR), None)
        _last.pop((sid, R_WR), None)
        return False
    k, kc = person["kxy"], person["kc"]
    _, top, _, bottom = seat["desk"]
    h = bottom - top

    def under(j):
        if kc[j] >= KP_CONF:
            y = k[j][1]
            u = top - EDGE_OUT * h <= y <= top + EDGE_IN * h
            _last[(sid, j)] = u
            return u
        return _last.get((sid, j), False)  # 안 보이면: 마지막에 모서리였을 때만 계속 '책상 밑'

    return under(L_WR) or under(R_WR)

"""여러 모델 결과를 합쳐 만드는 경고 (12/16 사용자 요청)

posture_suspect '손 내리고 숙임 (휴대폰 등 의심)':
  같은 자리에서 jh '손 책상 아래' 와 cj '깊게 숙임'(기울기 기록 중 bow_deep 포함) 이 동시에 이어지는 구간.
  휴대폰이 화면에 안 잡혀도 휴대폰을 볼 때의 자세를 잡으려는 것. 새 기준값 없음 (두 모델이 확정한 경고가 겹치는지만 봄).
  실시간 경고 시각 = 두 경고가 모두 뜬 뒤 (둘 중 늦은 alert_sec). 그 뒤에도 겹침이 이어질 때만.
  12/16 확인: test3 1건·test4 2건 중 2건이 실제 부정행위(휴대폰 아닌 쪽지·손 등), 부정행위5인 0건.
  ※ cj 기울기 이름(bow_deep)은 행동이 끝날 때 확정되므로, 실시간에선 깊게 숙임 여부를 그 순간의 숙임 특징으로 봐야 함
"""


def posture_suspect(events):
    out = []
    seats = {e["seat_id"] for e in events if e.get("seat_id")}
    f = lambda e, k: float(e[k]) if e.get(k) not in (None, "") else float(e["start_sec"])
    for s in sorted(seats):
        wr = [e for e in events if e.get("seat_id") == s and e["behavior"] == "wrist_under_desk"]
        bw = [e for e in events if e.get("seat_id") == s and e["behavior"] == "tilt" and "bow_deep" in e.get("detail", "")]
        for a in wr:
            for b in bw:
                s0, s1 = max(float(a["start_sec"]), float(b["start_sec"])), min(float(a["end_sec"]), float(b["end_sec"]))
                al = max(f(a, "alert_sec"), f(b, "alert_sec"), s0)
                if s1 > s0 and al <= s1:
                    out.append(dict(seat_id=s, behavior="posture_suspect", start_sec=s0, end_sec=s1, alert_sec=al,
                                    module="cj+jh", detail=f"손 책상 아래({a['start_sec']}~) + 깊게 숙임({b['start_sec']}~)"))
    return out


ABSENT_PRE = 3.0   # 자리비움 시작 전 이 시간(일어나는 동작)까지 같은 자리 다른 경고를 뺌


def absent_suppress(events):
    """자리비움 중인 자리의 다른 경고 정리 (12/17 사용자 요청: 일어나 나가는데 쪽지·건네기가 뜸).
    jh 가 자리가 비었다고 판정한 구간(과 일어나는 ABSENT_PRE 초 전)에 시작한 같은 자리의 다른 경고는
    빈 자리를 판정한 것이라 뜻이 없음 (걸어가는 사람·옆 사람을 그 자리로 봄).
      - 자리비움 알림보다 늦게 뜰 경고 → 안 띄움
      - 이미 떠 버린 경고 → 자리비움 알림 순간에 취소 (프론트 '… 취소')
    반환: (남길 경고, 취소 경고)"""
    f = lambda e, k: float(e[k]) if e.get(k) not in (None, "") else float(e["start_sec"])
    absent = [e for e in events if e["behavior"] == "absent" and e.get("seat_id")]
    keep, cancel = [], []
    for e in events:
        a = next((a for a in absent if e is not a and a["seat_id"] == e.get("seat_id")
                  and float(a["start_sec"]) - ABSENT_PRE <= float(e["start_sec"]) <= float(a["end_sec"])), None)
        if a is None:
            keep.append(e)
        elif f(e, "alert_sec") < f(a, "alert_sec"):
            cancel.append(dict(e, end_sec=f(a, "alert_sec"), alert_sec=f(e, "alert_sec"),
                               detail=(e.get("detail") or "") + " / 자리비움으로 취소"))
    return keep, cancel


# ---- 휴대폰 확인 (12/17 사용자 요청: 진짜 휴대폰이 보이거나, 손 내리고 깊게 숙였을 때만 휴대폰 경고) ----
PHONE_CONF = 0.25    # YOLO11n 'cell phone' 확률 (ultralytics 흔한 기준)
PHONE_NEAR = 2.0     # sj 휴대폰 구간 앞뒤 이 시간 안의 확인 신호
PHONE_HAND = 0.25    # 손목에서 (사람 키 × 이 값) 안 = 손에 든 휴대폰
PHONE_STATIC = (30.0, 10)   # 30초 동안 같은 곳 10번 이상 = 책상 위에 놓인 물건 (test2 계산기 오검출)


def phone_seen(name, cj_frames):
    """phone_detect.py 결과(main/cache/phone/<영상>.pkl) → [(자리, 시각)] 손에 들고 움직이는 휴대폰만. 결과가 없으면 None"""
    import bisect
    import pickle
    import paths
    f = paths.MAIN / "cache" / "phone" / f"{name}.pkl"
    if not f.exists():
        return None
    res = pickle.load(open(f, "rb"))
    fr = sorted((t, rows) for t, rows in cj_frames.values())
    ts = [t for t, _ in fr]
    cand = []
    for t, ds in sorted(res.items()):
        rows = fr[max(0, bisect.bisect_right(ts, t) - 1)][1] if fr else []
        for sid, cf, b in ds:
            if cf < PHONE_CONF:
                continue
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            ok = False
            for s, pid, pb, kp, kc in rows:
                if s == sid:
                    h = pb[3] - pb[1]
                    ok = any(kc[w] >= 0.3 and ((kp[w][0] - cx) ** 2 + (kp[w][1] - cy) ** 2) ** 0.5 < PHONE_HAND * h for w in (9, 10))
            if ok:
                cand.append((t, sid, cx, cy, max(b[2] - b[0], b[3] - b[1])))
    out = []
    win, n = PHONE_STATIC
    for t, sid, x, y, sz in cand:
        same = sum(1 for t2, s2, x2, y2, _ in cand if t - win <= t2 < t and abs(x2 - x) < sz / 2 and abs(y2 - y) < sz / 2)
        if same < n:
            out.append((sid, t))
    return out


def phone_confirm(events, seen):
    """sj 휴대폰 경고는 확인 신호가 있을 때만: ① 같은 자리 앞뒤 2초 안에 손에 든 휴대폰 검출 ② 손 책상 아래(jh) + 깊게 숙임(cj).
    실시간 경고 시각 = sj 경고와 확인 신호 중 늦은 쪽. 반환: (남길 경고, 뺀 휴대폰 수)"""
    f = lambda e, k: float(e[k]) if e.get(k) not in (None, "") else float(e["start_sec"])
    near = lambda e, x: x["seat_id"] == e["seat_id"] and float(x["start_sec"]) <= float(e["end_sec"]) + PHONE_NEAR \
        and float(x["end_sec"]) >= float(e["start_sec"]) - PHONE_NEAR
    keep, drop = [], 0
    for e in events:
        if e["behavior"] != "phone_use" or seen is None:
            keep.append(e)
            continue
        s0, s1 = float(e["start_sec"]) - PHONE_NEAR, float(e["end_sec"]) + PHONE_NEAR
        obj = [t for sid, t in seen if sid == e["seat_id"] and s0 <= t <= s1]
        wr = [x for x in events if x["behavior"] == "wrist_under_desk" and near(e, x)]
        bw = [x for x in events if x["behavior"] == "tilt" and "bow_deep" in x.get("detail", "") and near(e, x)]
        why, at = [], []
        if obj:
            why.append(f"휴대폰 검출 {len(obj)}번")
            at.append(min(obj))
        if wr and bw:
            why.append("손 책상 아래 + 깊게 숙임")
            at.append(max(min(f(x, "alert_sec") for x in wr), min(f(x, "alert_sec") for x in bw)))
        if not why:
            drop += 1
            continue
        keep.append(dict(e, alert_sec=max(f(e, "alert_sec"), min(at)), detail=e.get("detail", "") + " / 확인: " + ", ".join(why)))
    return keep, drop


STAND_ALERT = 1.5    # 일어서서 사라진 자리비움은 사라지고 이 시간 뒤 경고
STAND_RATIO = 1.5    # 사라지기 직전 3초 안에 사람 박스 높이가 평소(그 전 3~10초 중앙값)의 이 배 이상 = 일어남


def absent_needs_standing(events, cj_frames):
    """자리비움은 '일어나서 나간' 경우만 (12/17 사용자 요청: 숙여서 사라진 것은 자리비움 아님).
    일어서면 사람 박스가 갑자기 커짐 (test3 D04 2.5배, 5인 D02 3배), 숙이면 작아짐 (test3 D02 0.65배).
    사라지기 전 기록이 없으면 그대로 둠. 반환: (남길 경고, 뺀 자리비움 수)"""
    import statistics
    fr = sorted((t, rows) for t, rows in cj_frames.values())
    keep, drop = [], 0
    for e in events:
        if e["behavior"] != "absent" or not e.get("seat_id"):
            keep.append(e)
            continue
        t0 = float(e["start_sec"])
        hs = [(t, b[3] - b[1]) for t, rows in fr if t0 - 10 <= t <= t0 for s, pid, b, kp, cf in rows if s == e["seat_id"]]
        base = [h for t, h in hs if t < t0 - 3]
        last = [h for t, h in hs if t >= t0 - 3]
        if len(base) < 5 or not last:
            keep.append(e)
        elif max(last) >= STAND_RATIO * statistics.median(base):
            # 일어서서 사라짐 = 자리 이탈 → jh 5초 확정을 기다리지 않고 사라지고 STAND_ALERT 초 뒤 바로 경고 (12/17 요청)
            al = float(e["alert_sec"]) if e.get("alert_sec") not in (None, "") else t0 + 5
            keep.append(dict(e, alert_sec=min(al, t0 + STAND_ALERT), detail=e.get("detail", "") + " / 일어나서 나감"))
        else:
            drop += 1
    return keep, drop


def standing_suppress(events, cj_frames):
    """일어서 있는 동안(사람 박스가 평소의 STAND_RATIO 배 이상) 뜨는 같은 자리 경고는 안 띄움 (12/17 사용자 요청:
    자리비움인데 물건 건네기가 뜸 — 자리비움은 5초 비어야 확정되는데 그 전 일어나 걸어가는 동안 sj 가 먼저 경고).
    앉은 자세 기준 행동(쪽지·건네기·두리번·휴대폰·기울기·귀)은 서 있는 동안 뜻이 없음. 실시간으로도 바로 알 수 있는 신호.
    자리비움·종료 후 작성은 그대로. 반환: (남길 경고, 뺀 수)"""
    import bisect
    import statistics
    by = {}
    for t, rows in sorted(cj_frames.values()):
        for s, pid, b, kp, cf in rows:
            if s:
                by.setdefault(s, ([], []))
                by[s][0].append(t)
                by[s][1].append(b[3] - b[1])
    f = lambda e, k: float(e[k]) if e.get(k) not in (None, "") else float(e["start_sec"])

    def standing(seat, t):
        if seat not in by:
            return False
        ts, hs = by[seat]
        base = hs[bisect.bisect_left(ts, t - 10):bisect.bisect_left(ts, t - 3)]
        now = hs[bisect.bisect_left(ts, t - 1):bisect.bisect_right(ts, t)]
        return len(base) >= 5 and bool(now) and max(now) >= STAND_RATIO * statistics.median(base)

    keep, drop = [], 0
    for e in events:
        if e["behavior"] in ("absent", "writing_after_end", "looking_around") or not e.get("seat_id"):   # 뒤돌아보기도 박스가 커짐
            keep.append(e)
        elif standing(e["seat_id"], f(e, "alert_sec")) or standing(e["seat_id"], float(e["start_sec"])):
            drop += 1
        else:
            keep.append(e)
    return keep, drop


ARM_STRAIGHT = 150.0   # 팔꿈치 각도(도) 이상 = 팔을 폄
ARM_REACH = 0.35       # 손목-어깨 거리 > 키 × 이 값 = 뻗음
ARM_SIDE = 0.20        # 손목이 어깨보다 기운 쪽으로 키 × 이 값 이상
LEAN_SHIFT = 0.08      # 어깨 중심이 평소(직전 10초 중앙값)보다 키 × 이 값 이상 옆으로
REACH_MIN = 0.5        # 이 시간 이상 이어져야


def passing_suspect(events, cj_frames):
    """물건 건네기 의심 (12/17 사용자 기준): cj 몸 기울기(옆으로 기울임·이동) 경고 중에
    몸이 옆으로 많이 기울고(어깨 중심 이동) 그 방향으로 팔을 쭉 뻗은 장면이 REACH_MIN 초 이상.
    기준값은 결과 보기 전에 고정. 반환: 새 경고 목록"""
    import math
    import statistics
    tilts = [e for e in events if e["behavior"] == "tilt" and e.get("seat_id")
             and any(k in e.get("detail", "") for k in ("lean_", "shift_"))]
    if not tilts:
        return []
    fr = sorted(cj_frames.values())
    track = {}
    for t, rows in fr:
        for s, pid, b, kp, cf in rows:
            if s and cf[5] >= 0.3 and cf[6] >= 0.3:
                track.setdefault(s, []).append((t, b, kp, cf))
    out = []
    for e in tilts:
        s0, s1, seat = float(e["start_sec"]), float(e["end_sec"]), e["seat_id"]
        pts = track.get(seat, [])
        base = [(p[2][5][0] + p[2][6][0]) / 2 for p in pts if s0 - 10 <= p[0] < s0 - 1]
        if len(base) < 5:
            continue
        bx = statistics.median(base)
        run, first = None, None
        for t, b, kp, cf in pts:
            if not (s0 <= t <= s1):
                continue
            h = b[3] - b[1]
            shift = (kp[5][0] + kp[6][0]) / 2 - bx
            ok = False
            if abs(shift) >= LEAN_SHIFT * h:
                for sh, el, wr in ((5, 7, 9), (6, 8, 10)):
                    if min(cf[sh], cf[el], cf[wr]) < 0.3:
                        continue
                    v1 = (kp[sh][0] - kp[el][0], kp[sh][1] - kp[el][1])
                    v2 = (kp[wr][0] - kp[el][0], kp[wr][1] - kp[el][1])
                    n1, n2 = math.hypot(*v1), math.hypot(*v2)
                    if n1 * n2 == 0:
                        continue
                    ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))))
                    side = kp[wr][0] - kp[sh][0]
                    if ang >= ARM_STRAIGHT and math.hypot(side, kp[wr][1] - kp[sh][1]) > ARM_REACH * h \
                            and side * shift > 0 and abs(side) >= ARM_SIDE * h:
                        ok = True
            if ok:
                run = run or t
                if first is None and t - run >= REACH_MIN:
                    first = (run, t)
            else:
                run = None
        if first:
            out.append(dict(seat_id=seat, behavior="passing_suspect", start_sec=first[0], end_sec=s1, alert_sec=first[1],
                            module="cj", detail=f"옆으로 기울며 팔 뻗음 ({e.get('detail', '')[:30]})"))
    return out

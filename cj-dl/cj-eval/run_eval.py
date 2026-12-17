"""
답지가 있는 영상 여러 개로 귀 만지기·몸 기울기를 한 번에 채점 (개발용 세트)

실행:  python cj-eval/run_eval.py               # 학습(개발)용 영상 전체
       python cj-eval/run_eval.py --only 110021 # 이름에 110021 이 들어간 영상만
       python cj-eval/run_eval.py --show        # 틀린 기록·놓친 행동 목록까지 출력
       python cj-eval/run_eval.py --test        # 시험용 영상 채점 (변경을 다 끝낸 뒤 한 번만)
       python cj-eval/run_eval.py --normal      # 정상 영상(대본 없음)에서 분당 기록 수

영상 등록: answers/ 에 답지 파일을 넣고 맨 위에 머리말을 쓰면 자동으로 포함 (코드 수정 필요 없음)
    # 영상: 촬영/0115_1.mp4          ← 프로젝트 폴더 기준 경로 또는 절대 경로
    # 이름: 4인_1                    ← 결과표에 보일 이름 (없으면 파일 이름)
    # 기능: ear,tilt                 ← 채점할 기능
    # 간격: 3                        ← 몇 프레임마다 볼지 (30fps 영상은 3 = 실시간 처리 속도 흉내)
    # 용도: 학습                     ← 학습 / 시험 / 정상 (시험은 --test 로만 채점, 학습 스크립트에서 자동 제외)
                                        정상 = 대본 없는 평소 수업 영상: --normal 로 '분당 오탐 수'만 봄 (학습 제외)
    # 사람: D01=가, D02=나           ← 같은 사람이 여러 영상에 나오면 꼭 (사람 단위로 빼고 검증)
    # 시작: 9.5                      ← 박수(시험 시작) 시각(초). 이전은 버리고 이 시각부터 자리 인식·기준 자세를 새로 잡음
                                        (자리 번호도 이 기준으로 다시 매김 → 사진 cache/seats/<이름>_start.jpg)

- 한 기능을 고칠 때마다 이 세트 전체로 다시 채점해서, 한 영상만 좋아지고 다른 영상이 나빠지는 변경은 넣지 않는다
- 시험용 영상(새로 찍은 영상)은 이 목록에 넣지 말고 마지막에 한 번만 채점
- 처음 실행 때 자세 인식(YOLO-pose)과 손가락 검색(MediaPipe) 결과를 cache/ 에 저장 → 이후엔 판정 규칙만 다시 돌림
  (포즈 모델·입력 크기를 바꾸면 캐시 이름이 달라져서 자동으로 다시 계산)

채점 기준:
  - 답지 시각은 동작 시작. 끝이 없으면 3초 동안으로 보고, 앞뒤 1.5초 여유
  - 귀: 재현율 = 답지의 ear 중 잡은 비율 / 정밀도 = 기록 중 ear 와 겹친 비율
  - 기울기: 재현율 = 답지의 tilt 중 잡은 비율 / 정밀도 = 기록 중 tilt 또는 cheat(다른 팀원 담당 부정행위)와 겹친 비율
           (폰 보며 숙이기처럼 자세로는 구분할 수 없는 건 같이 세도 됨 — 12/11 결정)
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "cj-seat"))
sys.path.insert(0, str(ROOT / "cj-inclination" / "cj-model"))
sys.path.insert(0, str(ROOT / "cj-ear" / "cj-model"))
from seats import SeatMap                     # noqa: E402
from tilt import TiltConfig, TiltDetector     # noqa: E402
from ear_detector import EarDetector          # noqa: E402

def read_header(path):
    """답지 머리말 '# 키: 값' → dict"""
    h = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#") and ":" in line:
            k, v = line[1:].split(":", 1)
            h.setdefault(k.strip(), v.strip())
    return h


def discover():
    """answers/*.txt 머리말로 영상 목록 → (학습용, 시험용, 정상). 항목 = (이름, 영상, 답지, 기능, 프레임 간격)"""
    train, test, normal = [], [], []
    for f in sorted((EVAL / "answers").glob("*.txt")):
        h = read_header(f)
        if "영상" not in h:
            continue
        v = Path(h["영상"])
        v = v if v.is_absolute() else ROOT / v
        item = (h.get("이름", f.stem), v, f.name, tuple(x.strip() for x in h.get("기능", "ear,tilt").split(",")),
                int(h.get("간격", 3)))
        use = h.get("용도", "학습")
        (test if use.startswith("시험") else normal if use.startswith("정상") else train).append(item)
    return train, test, normal


VIDEOS, TEST_VIDEOS, NORMAL_VIDEOS = discover()


def person_map(ans):
    """답지 머리말 '# 사람: D01=가, D02=나' → {자리: 사람}. 없으면 빈 dict"""
    import re
    v = read_header(EVAL / "answers" / ans).get("사람", "")
    return {sid: who.strip() for sid, who in re.findall(r"(D\d+)\s*=\s*([^,]+)", v)}


def group_of(name, ans, sid):
    """학습·검증에서 같이 빼야 하는 단위: 사람 이름 (없으면 영상|자리)"""
    return person_map(ans).get(sid, f"{name}|{sid}")
POSE = ROOT / "cj-inclination" / "cj-model" / "models" / "yolo11n-pose.pt"
TRACKER = ROOT / "cj-inclination" / "cj-model" / "tracker.yaml"
IMGSZ = 960
TOL, DEFAULT_LEN = 1.5, 3.0
FINGER_CONF = 0.2          # 손가락 모델 확신도 (ear_detector 기본값과 같게. 값마다 손가락 캐시를 따로 저장, 0.3만 접미사 없음)


def tilt_detector():
    """cj-inclination/cj-model/predict.py 기본값과 같게 유지할 것"""
    cfg = TiltConfig(calib_sec=3.0, enabled=("shoulder_roll", "bow", "lateral"))
    cfg.min_dev["shoulder_roll"], cfg.min_dur["shoulder_roll"] = 8.0, 1.5   # 12/14: 6도·0.7초 → 어깨만 기운 오탐(팔 뻗기·기지개)이 오탐의 절반
    cfg.min_dev["bow"], cfg.min_dur["bow"] = 0.2, 0.4
    return TiltDetector(cfg)


# ---------------------------------------------------------------- 답지
def parse_time(s):
    s = s.strip()
    if ":" in s:
        m, q = s.split(":")
        return int(m) * 60 + float(q)
    return float(s)


KIND_WORDS = [   # 종류 칸이 없을 때 설명으로 종류 추정 (앞에서부터 먼저 맞는 것)
    ("leave", ("이탈", "자리 비", "나가")),
    ("cheat", ("폰", "쪽지", "두리번", "훔쳐", "건네", "받기", "커닝", "컨닝", "옆자리", "옆 사람")),
    ("ear", ("귀",)),
    ("tilt", ("기울", "기대", "기댐", "숙", "엎드", "무릎", "아래 보", "웅크")),
]


def guess_kind(desc):
    for kind, words in KIND_WORDS:
        if any(w in desc for w in words):
            return kind
    return "other"


def load_answers(path):
    """답지 → {자리: [(시작, 끝, 종류, 설명)]}
    한 줄: '자리 | 시작-끝 | 종류 | 설명' 또는 종류를 빼고 '자리 | 시작~끝 | 설명' (설명으로 종류 추정)"""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = [x.strip() for x in line.split("|", 3)]
        if len(parts) == 3:
            sid, span, desc = parts
            kind = guess_kind(desc)
        else:
            sid, span, kind, desc = parts
        span = span.replace("~", "-").replace("–", "-")
        a, b = (span.split("-", 1) + [None])[:2] if "-" in span else (span, None)
        a = parse_time(a)
        b = parse_time(b) if b else a
        out.setdefault(sid, []).append((a, max(b, a + DEFAULT_LEN) if b == a else b, kind, desc))
    return out


# ---------------------------------------------------------------- 영상 → 포즈·자리 (캐시)
def pose_cache(name, video, stride):
    cache = EVAL / "cache" / f"{name}_{POSE.stem}_{IMGSZ}_s{stride}.pkl"
    size = Path(video).stat().st_size if Path(video).exists() else None   # 영상 없이 캐시만 쓸 때(main --cache-only) None
    if cache.exists():
        data = pickle.load(open(cache, "rb"))
        if size is None or data.get("video_size", size) == size:           # 같은 이름의 다른 영상(편집본 등)이면 다시 계산
            return data
        print(f"  [{name}] 영상 파일이 바뀌어 자세·손가락 캐시를 다시 만듭니다")
        cache.unlink()
        fc = cache.with_name(cache.stem + "_fingers.pkl")
        if fc.exists():
            fc.unlink()
    from ultralytics import YOLO
    pose = YOLO(str(POSE))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    seats = SeatMap(scan_sec=5.0, match=1.0, out_dir=EVAL / "cache", prefix=name)   # 자리 번호 사진: cache/seats/
    frames, i = [], -1
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % stride:
            continue
        t = i / fps
        res = pose.track(frame, imgsz=IMGSZ, persist=True, verbose=False, tracker=str(TRACKER))[0]
        people = []
        if res.boxes is not None and res.keypoints is not None and res.boxes.id is not None:
            people = list(zip(res.boxes.id.int().cpu().tolist(), res.boxes.xyxy.cpu().numpy(),
                              res.keypoints.xy.cpu().numpy(), res.keypoints.conf.cpu().numpy()))
        m = seats.update(frame, t, people)
        frames.append((i, t, [] if m is None else [(m.get(pid), pid, box, kp, cf) for pid, box, kp, cf in people]))
    data = {"fps": fps, "stride": stride, "frames": frames, "video_size": size}
    cache.parent.mkdir(exist_ok=True)
    pickle.dump(data, open(cache, "wb"))
    print(f"  [{name}] 포즈 캐시 저장 ({len(frames)}프레임, {time.time() - t0:.0f}초)")
    return data


_SEAT_CACHE = {}


def load_data(name, video, stride, ans=None):
    """pose_cache + 답지 머리말 '# 시작:' 이 있으면 그 시각부터 자리를 다시 매긴 데이터 (자세 인식은 다시 안 함)"""
    data = pose_cache(name, video, stride)
    start = float(read_header(EVAL / "answers" / ans).get("시작", 0) or 0) if ans else 0.0
    if start <= 0:
        return data
    key = (name, stride, start)
    if key not in _SEAT_CACHE:
        seats = SeatMap(scan_sec=5.0, match=1.0)
        frames = []
        for i, t, rows in data["frames"]:
            if t < start:
                continue
            people = [(pid, box, kp, cf) for sid, pid, box, kp, cf in rows]
            m = seats.update(None, t, people)
            frames.append((i, t, [] if m is None else [(m.get(pid), pid, box, kp, cf) for pid, box, kp, cf in people]))
        photo = EVAL / "cache" / "seats" / f"{name}_start.jpg"
        if not photo.exists() and seats.seats:
            cap = cv2.VideoCapture(str(video))
            cap.set(cv2.CAP_PROP_POS_MSEC, (start + 6) * 1000)
            ok, fr = cap.read()
            if ok:
                for sid, (sx, sy, ss) in seats.seats.items():
                    cv2.circle(fr, (int(sx), int(sy)), int(ss / 2), (0, 255, 255), 2)
                    cv2.putText(fr, sid, (int(sx - ss / 2), int(sy - ss / 2) - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                                (0, 255, 255), 2, cv2.LINE_AA)
                photo.parent.mkdir(parents=True, exist_ok=True)
                cv2.imencode(".jpg", fr)[1].tofile(str(photo))
        _SEAT_CACHE[key] = {**data, "frames": frames, "start": start}
    return _SEAT_CACHE[key]


# ---------------------------------------------------------------- 실행
def run_tilt(data):
    dets, events = {}, []
    for i, t, rows in data["frames"]:
        for sid, pid, box, kp, cf in rows:
            if sid is None:
                continue
            d = dets.setdefault(sid, tilt_detector())
            for e in d.update(kp, cf, t)["ended"]:
                events.append((sid, e["start_t"], e["end_t"], e["label"]))
    for sid, d in dets.items():
        for e in d.close_open():
            events.append((sid, e["start_t"], e["end_t"], e["label"]))
    return events


class CachedFinder:
    """MediaPipe 손가락 검색 결과를 (프레임, 검색 위치) 기준으로 저장 → 규칙만 바꿔 다시 채점할 때 빠르게"""

    def __init__(self, finder, path):
        self.finder, self.path = finder, path
        self.available = finder.available
        self.memo = pickle.load(open(path, "rb")) if path.exists() else {}
        self.frame_idx, self.dirty = None, False

    def find(self, frame, ear, face_w, reach=2.4):
        key = (self.frame_idx, int(ear[0]), int(ear[1]), round(float(face_w), 1), round(float(reach), 2))
        if key not in self.memo:
            self.memo[key] = self.finder.find(frame, ear, face_w, reach)
            self.dirty = True
        return self.memo[key]

    def save(self):
        if self.dirty:
            pickle.dump(self.memo, open(self.path, "wb"))


def run_ear(name, video, data):
    ear = EarDetector(verify=False, finger_conf=FINGER_CONF)   # 1단계(규칙)만 채점. 2단계는 train_ear_verifier.py 가 학생별로 빼고 채점
    cf = None
    if ear.finder is not None:
        suf = "" if FINGER_CONF == 0.3 else "_c" + str(FINGER_CONF).replace(".", "")
        cf = CachedFinder(ear.finder, EVAL / "cache" / f"{name}_{POSE.stem}_{IMGSZ}_s{data['stride']}_fingers{suf}.pkl")
        ear.finder = cf
    want = {i: (t, rows) for i, t, rows in data["frames"]}
    cap = cv2.VideoCapture(str(video))
    events, i = [], -1
    while True:
        ok = cap.grab()
        if not ok:
            break
        i += 1
        if i not in want:
            continue
        t, rows = want[i]
        people = [(sid, kp, c) for sid, pid, box, kp, c in rows if sid is not None]
        if not people:
            continue
        _, frame = cap.retrieve()
        if cf:
            cf.frame_idx = i
        out = ear.update(frame, t, people)
        events += [(sid, e["start_t"], e["end_t"], e["label"]) for sid, e in out["ended"]]
    events += [(sid, e["start_t"], e["end_t"], e["label"]) for sid, e in ear.close()]
    if cf:
        cf.save()
    return events


# ---------------------------------------------------------------- 채점
def overlap(s, e, a, b):
    return s <= b + TOL and e >= a - TOL


def ear_side(desc):
    """답지 설명에서 귀 좌우 (학생 본인 기준) → 'left_ear' / 'right_ear' / None(양쪽·모름)"""
    left = any(w in desc for w in ("왼쪽 귀", "왼귀", "왼쪽 안경다리", "왼 귀"))
    right = any(w in desc for w in ("오른쪽 귀", "오른귀", "오른쪽 안경다리", "오른 귀"))
    return "left_ear" if left and not right else "right_ear" if right and not left else None


def score(events, answers, feature, show=False, title=""):
    """반환 dict: gt·hit(재현율), ev·tp(정밀도), other(다른 움직임과 겹친 기록 수)
      귀: side_gt·side_hit = 좌우가 적힌 답 중 '같은 쪽' 기록으로 잡은 수
      기울기: tp_strict = 답지 tilt 와만 겹친 기록 수 (다른 팀원 부정행위와 겹친 건 빼고 본 엄격 정밀도)"""
    ok_kinds = {"ear": ("ear",), "tilt": ("tilt", "cheat")}[feature]
    n_gt = n_hit = n_ev = n_tp = n_other = side_gt = side_hit = tp_strict = 0
    lines = []
    for sid in sorted(set(answers) | {e[0] for e in events}):
        gts = answers.get(sid, [])
        ev = sorted(e for e in events if e[0] == sid)
        targets = [g for g in gts if g[2] == feature]
        hit = [g for g in targets if any(overlap(s, e, g[0], g[1]) for _, s, e, _ in ev)]
        n_gt += len(targets)
        n_hit += len(hit)
        if feature == "ear":
            for g in targets:
                want = ear_side(g[3])
                if want:
                    side_gt += 1
                    side_hit += any(lab == want and overlap(s, e, g[0], g[1]) for _, s, e, lab in ev)
        for _, s, e, lab in ev:
            m = [g for g in gts if overlap(s, e, g[0], g[1])]
            n_ev += 1
            tp_strict += any(g[2] == feature for g in m)
            if any(g[2] in ok_kinds for g in m):
                n_tp += 1
                continue
            kind = "다른 움직임" if m else "오탐"
            n_other += bool(m)
            if show:
                lines.append(f"      {kind:6s} {sid} {s:6.1f}-{e:6.1f}s {lab}  ← {'/'.join(g[3] for g in m)}")
        if show:
            for g in targets:
                if g not in hit:
                    lines.append(f"      놓침   {sid} {g[0]:6.1f}s {g[3]}")
    return dict(gt=n_gt, hit=n_hit, ev=n_ev, tp=n_tp, other=n_other, side_gt=side_gt, side_hit=side_hit,
                tp_strict=tp_strict), lines


def extra(f, r):
    if f == "ear":
        return f"좌우 맞춤 {r['side_hit']}/{r['side_gt']} {pct(r['side_hit'], r['side_gt'])}" if r["side_gt"] else ""
    return f"tilt만 {r['tp_strict']}/{r['ev']} {pct(r['tp_strict'], r['ev'])}"


def pct(a, b):
    return f"{a / b:4.0%}" if b else "  - "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="이름에 이 글자가 들어간 영상만")
    ap.add_argument("--show", action="store_true", help="틀린 기록·놓친 행동 목록 출력")
    ap.add_argument("--test", action="store_true", help="시험용 영상 채점 (변경을 다 끝낸 뒤 한 번만. 횟수가 cache/test_log.txt 에 남음)")
    ap.add_argument("--normal", action="store_true", help="정상 영상(대본 없음)에서 기능별 분당 기록 수")
    ap.add_argument("--pose", default="", help="포즈 모델 파일 이름 (cj-ear/cj-model/models 안, 예: yolo11s-pose.pt). 비교용")
    args = ap.parse_args()
    if args.pose:
        global POSE
        POSE = ROOT / "cj-ear" / "cj-model" / "models" / args.pose
    total = {f: dict(gt=0, hit=0, ev=0, tp=0, other=0, side_gt=0, side_hit=0, tp_strict=0) for f in ("ear", "tilt")}
    print(f"{'영상':18s} {'기능':4s} {'재현율':>14s} {'정밀도':>14s}  다른움직임 오탐   추가 (귀: 좌우까지 맞춤 / 기울기: tilt 만 정답일 때 정밀도)")
    videos = VIDEOS
    if args.normal:
        for name, video, ans, feats, stride in NORMAL_VIDEOS:
            if args.only not in name or not Path(video).exists():
                continue
            data = load_data(name, video, stride, ans)
            minutes = (data["frames"][-1][1] - data.get("start", 0)) / 60 if data["frames"] else 1
            for f in feats:
                ev = run_tilt(data) if f == "tilt" else run_ear(name, video, data)
                people = {e[0] for e in ev}
                print(f"{name:18s} {f:4s} 기록 {len(ev):3d}건 / {minutes:.1f}분 = 분당 {len(ev) / minutes:.2f}건"
                      f"  (자리 {len(people)}곳)")
                if args.show:
                    for sid, s0, e0, lab in sorted(ev):
                        print(f"      {sid} {s0:6.1f}-{e0:6.1f}s {lab}")
        return
    if args.test:
        log = EVAL / "cache" / "test_log.txt"
        n = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
        print(f"[시험] 시험용 영상 채점 — 지금까지 {n}회. 이 점수를 보고 규칙을 고치면 시험 세트가 아니게 됨")
        log.parent.mkdir(exist_ok=True)
        with open(log, "a", encoding="utf-8") as fp:
            fp.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        videos = TEST_VIDEOS
    for name, video, ans, feats, stride in videos:
        if args.only not in name:
            continue
        if not Path(video).exists():
            print(f"{name}: 영상 없음 ({video})")
            continue
        answers = load_answers(EVAL / "answers" / ans)
        data = load_data(name, video, stride, ans)
        for f in feats:
            events = run_tilt(data) if f == "tilt" else run_ear(name, video, data)
            r, lines = score(events, answers, f, args.show)
            for k in r:
                total[f][k] += r[k]
            print(f"{name:18s} {f:4s} {r['hit']:3d}/{r['gt']:<3d} {pct(r['hit'], r['gt'])}   "
                  f"{r['tp']:3d}/{r['ev']:<3d} {pct(r['tp'], r['ev'])}   {r['other']:6d} {r['ev'] - r['tp'] - r['other']:5d}   {extra(f, r)}")
            for ln in lines:
                print(ln)
    print("-" * 70)
    for f, r in total.items():
        print(f"{'합계':18s} {f:4s} {r['hit']:3d}/{r['gt']:<3d} {pct(r['hit'], r['gt'])}   "
              f"{r['tp']:3d}/{r['ev']:<3d} {pct(r['tp'], r['ev'])}   {r['other']:6d} {r['ev'] - r['tp'] - r['other']:5d}   {extra(f, r)}")


if __name__ == "__main__":
    main()

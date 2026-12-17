"""
자리(책상 번호) 인식 — 모든 행동 감지 기능이 같이 쓰는 공통 모듈

위치: <프로젝트 폴더>/cj-seat/seats.py
  각 기능의 predict.py 에서 불러 쓰는 법 (cj-xxx/cj-model/predict.py 기준, 두 단계 위가 프로젝트 폴더):
      import sys
      from pathlib import Path
      sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cj-seat"))
      from seats import SeatMap

  팀 통합 프로그램(main.py)에서는 이 파일을 한 번만 불러 SeatMap 1개를 만들고,
  그 결과(추적ID → 책상 번호)를 모든 기능에 똑같이 넘겨주면 됨 → 모든 기능이 같은 책상에 같은 번호

하는 일:
  1) 시작할 때 scan_sec 초 동안 교실을 훑어, 같은 곳에 반복해서 보인 사람 위치를 자리로 확정
     (지나가는 사람은 잠깐만 보여서 자리가 되지 않음)
  2) 번호: 화면 아래(카메라에 가까운 앞줄)부터 한 줄씩, 줄 안에서는 화면 왼쪽부터 D01, D02 ...
     → 카메라 위치와 좌석 배치가 같으면 실행할 때마다, 어느 기능에서든 같은 책상에 같은 번호
  3) 실행 중: 매 프레임 사람마다 가장 가까운 자리(자리 크기의 match 배 이내, 한 자리에 한 명)를 배정
     어느 자리에도 안 맞는 사람(감독관 등)은 None → 기록하지 않음
     추적 ID가 바뀌어도(고개 숙임·가림) 같은 자리면 같은 번호 → 기록이 책상별로 이어서 쌓임
  4) rescan(): 기존 번호는 그대로 두고 새로 생긴 자리만 다음 번호로 추가 (늦게 온 학생)

사람 위치 기준 = 어깨 가운데 (고개를 숙이거나 기울여도 머리보다 덜 움직임), 크기 = 어깨너비 × 1.5
  어깨가 안 보이면 두 귀로 대체. 어깨·귀가 모두 안 보이는 검출은 자리 후보에서 제외
  (화면 끝에 다리만 걸친 사람, 책상 다리를 사람으로 잘못 본 것 등이 가짜 자리가 되던 문제)

입력 people 형식 (YOLO-pose 추적 결과): [(추적ID, 박스 xyxy, 키포인트 (17,2), 신뢰도 (17,))]
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

# COCO 17 키포인트 (YOLO-pose 기본)
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH = 0, 1, 2, 3, 4, 5, 6
HEAD_KPS = (NOSE, LEYE, REYE, LEAR, REAR)


def imwrite(path, img) -> bool:
    """한글 경로에서도 저장되는 imwrite (cv2.imwrite는 Windows 한글 경로에서 조용히 실패)"""
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        buf.tofile(str(path))
    return ok


def seat_point(box, kp, conf, th=0.4):
    """사람 1명의 자리 판단용 (x, y, 크기) / 어깨·귀가 안 보이면 None
    모든 기능이 이 함수로 위치를 정해야 책상 번호가 같아짐"""
    if conf[LSH] >= th and conf[RSH] >= th:                       # 1) 어깨 가운데, 크기 = 어깨너비 × 1.5
        c = (kp[LSH] + kp[RSH]) / 2
        return float(c[0]), float(c[1]), 1.5 * float(np.linalg.norm(kp[LSH] - kp[RSH]))
    head = [i for i in HEAD_KPS if conf[i] >= th]
    if conf[LEAR] >= th and conf[REAR] >= th:                     # 2) 머리 (어깨는 머리 아래쪽)
        w = float(np.linalg.norm(kp[LEAR] - kp[REAR]))
        cx, cy = np.mean([kp[i] for i in head], axis=0)
        return float(cx), float(cy + 1.2 * w), 3.3 * w            # 어깨너비 ≈ 두 귀 거리 × 2.2
    return None                                                   # 3) 사람인지 불확실 → 자리 후보 아님


class SeatMap:
    """
    scan_sec : 시작할 때 교실을 훑는 시간(초)
    match    : 자리 크기의 이 배수 안에 있는 사람을 그 책상 학생으로 봄
    min_ratio: 훑는 동안 전체 프레임의 이 비율 이상 보인 위치만 자리로 확정
    out_dir, prefix: 자리 확정 시 배치 사진·좌표를 <out_dir>/seats/<prefix>_<시각>.jpg/.json 으로 저장 (None이면 저장 안 함)

    가장 간단한 사용 (매 프레임):
        sids = seats.update(frame, t, people)     # 훑는 중이면 None, 끝나면 {추적ID: 'D01' 또는 None}
        if sids is None:
            seats.draw_scanning(show, t, people)  # 'Scanning seats...' 화면
            continue
    """

    def __init__(self, scan_sec=5.0, match=1.0, min_ratio=0.4, out_dir=None, prefix="seats"):
        self.scan_sec, self.match, self.min_ratio = scan_sec, match, min_ratio
        self.out_dir, self.prefix = out_dir, prefix
        self.seats = {}                 # 번호 → (cx, cy, size)
        self.last_saved = None          # 마지막으로 저장한 배치 사진 경로
        self._start_scan()

    # ------------------------------------------------------------------ 한 번에 쓰는 함수
    def update(self, frame, t, people):
        """
        매 프레임 호출. people = [(추적ID, 박스, kp, conf)]
        반환: 훑는 중이면 None / 끝났으면 {추적ID: 책상번호 또는 None}
        훑기가 끝나는 순간 자리 목록을 출력하고 out_dir 가 있으면 배치 사진 저장
        """
        pts = [seat_point(box, kp, conf) for _, box, kp, conf in people]
        if self.scanning:
            if self.add_scan([p for p in pts if p is not None], t):
                if self.out_dir is not None:
                    self.last_saved = self.save(frame, self.prefix, self.out_dir)
                    print(f"[자리] 배치 사진: {self.last_saved}")
                for sid, (sx, sy, ss) in self.seats.items():
                    print(f"   {sid}: 화면 ({sx:.0f}, {sy:.0f})")
            return None
        sids = self.assign([(tid, p) for (tid, _, _, _), p in zip(people, pts) if p is not None])
        return {tid: sids.get(tid) for tid, _, _, _ in people}       # 위치를 못 정한 사람은 None

    def draw_scanning(self, show, t, people):
        """훑는 중 화면: 사람 위치 원 + 이미 있는 자리 + 남은 시간"""
        for _, box, kp, conf in people:
            p = seat_point(box, kp, conf)
            if p is not None:
                cv2.circle(show, (int(p[0]), int(p[1])), int(p[2] / 2), (0, 255, 255), 2)
        self.draw(show)
        msg = f"Scanning seats... {self.remaining(t):.1f}s  (people {len(people)})"
        cv2.rectangle(show, (8, 8), (520, 44), (0, 0, 0), -1)
        cv2.putText(show, msg, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    def draw_unseated(self, show, box):
        """자리에 배정 안 된 사람(감독관 등) 표시: 회색 박스 + 'no seat'"""
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(show, (x1, y1), (x2, y2), (150, 150, 150), 1)
        cv2.putText(show, "no seat", (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ 훑기
    def _start_scan(self):
        self.scanning, self.t0, self.samples = True, None, []

    def rescan(self):
        """다시 훑기 (기존 번호 유지, 새 자리만 추가)"""
        print("[자리] 다시 훑는 중 (기존 번호 유지, 새 자리만 추가)")
        self._start_scan()

    def remaining(self, t):
        return self.scan_sec if self.t0 is None else max(0.0, self.scan_sec - (t - self.t0))

    def add_scan(self, pts, t):
        """훑는 중 한 프레임의 사람 위치들 [(cx, cy, size)]. 확정되면 True"""
        if self.t0 is None:
            self.t0 = t
        self.samples.append(pts)
        if t - self.t0 < self.scan_sec:
            return False
        added = self._finalize()
        if not self.seats:
            print("[자리] 사람이 안 보여 다시 훑습니다")
            self._start_scan()
            return False
        self.scanning = False
        print(f"[자리] {len(self.seats)}개 인식" + (f" (새로 추가: {', '.join(added)})" if added else ""))
        return True

    def _finalize(self):
        clusters = []                   # [합x, 합y, 합size, 개수, 보인 프레임 집합]
        for fi, pts in enumerate(self.samples):
            for cx, cy, sz in pts:
                best = None
                for c in clusters:
                    mx, my, ms = c[0] / c[3], c[1] / c[3], c[2] / c[3]
                    dd = float(np.hypot(cx - mx, cy - my))
                    if dd <= 0.6 * max(sz, ms) and (best is None or dd < best[0]):
                        best = (dd, c)
                if best is None:
                    clusters.append([cx, cy, sz, 1, {fi}])
                else:
                    c = best[1]
                    c[0] += cx; c[1] += cy; c[2] += sz; c[3] += 1; c[4].add(fi)
        n_frames = max(1, len(self.samples))
        found = [(c[0] / c[3], c[1] / c[3], c[2] / c[3]) for c in clusters if len(c[4]) >= self.min_ratio * n_frames]
        # 이미 있는 자리와 겹치는 것은 버림 (rescan 시 기존 번호 유지)
        new = [f for f in found
               if all(np.hypot(f[0] - s[0], f[1] - s[1]) > 0.6 * max(f[2], s[2]) for s in self.seats.values())]
        # 앞줄(화면 아래)부터 줄 나누기 → 줄 안에서 왼쪽부터
        new.sort(key=lambda f: -f[1])
        rows = []
        for f in new:
            if rows and abs(f[1] - np.mean([r[1] for r in rows[-1]])) <= 0.5 * f[2]:
                rows[-1].append(f)
            else:
                rows.append([f])
        added = []
        for row in rows:
            for f in sorted(row, key=lambda f: f[0]):
                sid = f"D{len(self.seats) + 1:02d}"
                self.seats[sid] = f
                added.append(sid)
        return added

    # ------------------------------------------------------------------ 배정·표시·저장
    def assign(self, tracks):
        """tracks: [(추적ID, (cx, cy, size))] → {추적ID: 책상번호 또는 None}. 가까운 쌍부터 한 자리에 한 명"""
        pairs = []
        for tid, (cx, cy, sz) in tracks:
            for sid, (sx, sy, ss) in self.seats.items():
                dd = float(np.hypot(cx - sx, cy - sy))
                if dd <= self.match * max(sz, ss):
                    pairs.append((dd / ss, tid, sid))
        out, used = {tid: None for tid, _ in tracks}, set()
        for _, tid, sid in sorted(pairs, key=lambda x: x[0]):
            if out[tid] is None and sid not in used:
                out[tid] = sid
                used.add(sid)
        return out

    def draw(self, show, occupied=()):
        """자리 표시: 점 + 번호 (사람이 배정된 자리는 흰색, 빈 자리는 회색)"""
        for sid, (sx, sy, ss) in self.seats.items():
            col = (255, 255, 255) if sid in occupied else (150, 150, 150)
            cv2.circle(show, (int(sx), int(sy)), 4, col, -1)
            cv2.putText(show, sid, (int(sx) + 6, int(sy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

    def save(self, frame, prefix, out_dir):
        """자리 배치 기록: <out_dir>/seats/<prefix>_<시각>.json + .jpg (번호가 어느 책상인지 확인용)"""
        d = Path(out_dir) / "seats"
        d.mkdir(parents=True, exist_ok=True)
        name = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
        with open(d / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump({k: [round(float(x), 1) for x in v] for k, v in self.seats.items()}, f, ensure_ascii=False, indent=1)
        img = frame.copy()
        for sid, (sx, sy, ss) in self.seats.items():
            cv2.circle(img, (int(sx), int(sy)), int(ss / 2), (0, 255, 255), 2)
            cv2.putText(img, sid, (int(sx - ss / 2), int(sy - ss / 2) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)
        imwrite(d / f"{name}.jpg", img)
        return d / f"{name}.jpg"

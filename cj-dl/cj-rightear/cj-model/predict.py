"""
오른쪽 귀(안경) 만지기 실시간 감지 (교실 시계 위치 카메라, 여러 학생 동시)

흐름: 영상 → YOLO-pose 추적(학생별 ID) → 머리 영역 crop → 점수(0~1) → 학생별 횟수 집계
점수 방식 (--mode):
  cls  : 학습한 분류 모델(models/rightear_cls.pt)의 right_ear 확률
  rule : 손목이 오른쪽 귀 근처인지 (학습 전에도 동작, 비교·디버깅용)
  auto : 모델 파일이 있으면 cls, 없으면 rule (기본)

사용 예)
  python predict.py --source tcp://10.239.48.62:8888
  python predict.py --source tcp://10.239.48.62:8888 --mode rule
  python predict.py --source test.mp4 --dur 0.1 --release 1.0

키: q 종료 / s 현재 프레임 저장 / r 자리 다시 훑기(새로 온 학생 추가, 기존 번호 유지)
시작하면 --scan 초 동안 교실을 훑어 책상 번호(D01..)를 자동으로 매김 → 기록은 책상 번호별로 쌓임
저장: outputs/<이름>_YYYYMMDD.csv (같은 날은 이어서 기록) + outputs/snapshots/YYYYMMDD/
"""
import argparse
import csv
import shutil
import tempfile
import time
from collections import deque

from pathlib import Path

import cv2
import numpy as np

from common import (BASE, LOG_PREFIX, MODEL_DIR, OUT_DIR, TARGET_CLASS, EventRecorder, FingerFinder, FrameSource, SeatMap,
                    TouchCounter,
                    crop, finger_search_area, get_people, head_crop_box, imwrite, load_yolo,
                    rule_score)

CLS_MODEL = MODEL_DIR / "rightear_cls.pt"


def draw(show, pid, hb, p, counter, mode_tag):
    alert = counter.state == "ALERT"
    color = (0, 0, 255) if alert else (0, 200, 0)
    x1, y1, x2, y2 = hb
    cv2.rectangle(show, (x1, y1), (x2, y2), color, 3 if alert else 2)
    ptxt = "--" if p is None else f"{p:.2f}"
    label = f"{pid} {mode_tag} p={ptxt} n={counter.count}" + ("  !RIGHT EAR" if alert else "")
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(show, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(show, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    # 점수 게이지 (빨간 선 = on 임계값)
    gh, gx = y2 - y1, x2 + 4
    r = 0.0 if p is None else float(np.clip(p, 0, 1))
    cv2.rectangle(show, (gx, y1), (gx + 8, y2), (80, 80, 80), 1)
    cv2.rectangle(show, (gx, y2 - int(gh * r)), (gx + 8, y2), color, -1)
    ty = y2 - int(gh * counter.on_th)
    cv2.line(show, (gx - 2, ty), (gx + 10, ty), (0, 0, 255), 2)


def draw_rule_debug(show, dbg, d):
    """규칙 판단 근거: 노란 원 = 대상(오른쪽) 귀, 하늘색 = 손목, 분홍 = 추정 손끝, 선 = 가장 가까운 손-귀"""
    ear = dbg["ear"]
    if ear is not None:
        cv2.circle(show, tuple(map(int, ear)), 7, (0, 255, 255), 2)
    if dbg.get("mouth") is not None:   # 빨간 x = 추정 입 위치 (손이 여기 더 가까우면 제외)
        mx, my = map(int, dbg["mouth"])
        cv2.drawMarker(show, (mx, my), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
    for hl in dbg.get("fingers") or []:          # 손가락 모델 결과: 초록 = 손 21점, 분홍 = 손끝
        for i, (x, y) in enumerate(hl):
            cv2.circle(show, (int(x), int(y)), 3 if i in (4, 8, 12, 16, 20) else 2,
                       (255, 0, 255) if i in (4, 8, 12, 16, 20) else (0, 220, 0), -1)
    for wrist, tip in dbg["hands"]:
        cv2.circle(show, tuple(map(int, wrist)), 5, (255, 200, 0), -1)
        if tip is not None:
            cv2.line(show, tuple(map(int, wrist)), tuple(map(int, tip)), (255, 0, 255), 1)
            cv2.circle(show, tuple(map(int, tip)), 5, (255, 0, 255), -1)
    if ear is not None and dbg["best"] is not None:
        cv2.line(show, tuple(map(int, ear)), tuple(map(int, dbg["best"])), (0, 255, 255), 1)
    txt = f"d={d:.2f}" if d is not None else dbg["reason"]
    if ear is not None:
        cv2.putText(show, txt, (int(ear[0]) + 8, int(ear[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--pose", default=str(MODEL_DIR / "yolo11n-pose.pt"))
    ap.add_argument("--cls", default=str(CLS_MODEL))
    ap.add_argument("--mode", choices=("auto", "cls", "rule"), default="auto")
    ap.add_argument("--imgsz", type=int, default=960, help="포즈 입력 크기. 20명 교실 기준 960 권장 (640은 뒷줄 놓침)")
    ap.add_argument("--on", type=float, default=0.6, help="이 점수 이상이면 '만지는 중'")
    ap.add_argument("--off", type=float, default=0.4, help="이 점수 아래로 내려오면 종료")
    ap.add_argument("--dur", type=float, default=0.2, help="몇 초 이상 지속돼야 1회로 셀지 (짧을수록 빨리 잡음, 0이면 1프레임)")
    ap.add_argument("--release", type=float, default=0.8,
                    help="손을 뗀 상태가 이 시간(초) 이어져야 종료 (짧게 떨어졌다 다시 만지면 같은 1회)")
    ap.add_argument("--forget", type=float, default=10.0, help="이 시간(초) 이상 안 보인 학생 정리")
    ap.add_argument("--no-save", action="store_true", help="스냅샷·이벤트 기록 끄기")
    ap.add_argument("--debug", action="store_true", help="cls 모드에서도 규칙 판단 근거(귀·손 위치, 거리) 표시")
    ap.add_argument("--no-fingers", action="store_true", help="MediaPipe 손가락 모델 끄기 (팔 방향 추정만 사용)")
    ap.add_argument("--finger-max", type=int, default=8,
                    help="프레임당 손가락 검색 최대 인원 (1명 약 20ms). 손이 머리 근처인 학생 먼저, 나머지는 돌아가며")
    ap.add_argument("--scan", type=float, default=5.0, help="시작할 때 교실을 훑어 자리를 인식하는 시간(초)")
    ap.add_argument("--seat-match", type=float, default=1.0,
                    help="자리 머리 크기의 이 배수 안에 있는 사람을 그 책상 학생으로 봄 (고개 숙임 허용)")
    ap.add_argument("--record", action="store_true", help="입력 영상을 outputs/recordings/ 에 그대로 녹화 (나중에 --source로 재생해 재현)")
    ap.add_argument("--diag", action="store_true", help="프레임·학생별 점수와 판단 이유를 outputs/diag/ CSV로 기록 (원인 분석용)")
    args = ap.parse_args()

    mode = args.mode
    if mode == "auto":
        mode = "cls" if CLS_MODEL.exists() or args.cls != str(CLS_MODEL) else "rule"
    pose = load_yolo(args.pose)
    cls_model, target_idx = None, None
    if mode == "cls":
        from ultralytics import YOLO
        cls_model = YOLO(args.cls)
        names = {v: k for k, v in cls_model.names.items()}
        if TARGET_CLASS not in names:
            raise SystemExit(f"분류 모델에 '{TARGET_CLASS}' 클래스가 없습니다: {cls_model.names}")
        target_idx = names[TARGET_CLASS]
    print(f"모드: {mode}" + ("  (학습된 모델이 없어 규칙 기반으로 동작. train.py로 학습하면 cls 모드)"
                            if args.mode == "auto" and mode == "rule" else ""))

    finder = None if args.no_fingers else FingerFinder()
    if finder is not None and not finder.available:
        finder = None
    finger_cache, finger_last = {}, {}     # 추적ID → (시각, 손가락 결과) / 마지막 검색 시각
    src = FrameSource(args.source)
    rec = None if args.no_save else EventRecorder(src.clock, LOG_PREFIX)
    counters, last_seen, recent = {}, {}, deque(maxlen=6)     # 모두 책상 번호(D01..) 기준
    seats = SeatMap(scan_sec=args.scan, match=args.seat_match)
    print(f"[자리] 처음 {args.scan:.0f}초 동안 교실을 훑어 책상 번호를 매깁니다. 학생들은 자리에 앉아 있어 주세요")
    tracker_cfg = str(BASE / "tracker.yaml")
    stamp = time.strftime("%Y%m%d_%H%M%S")

    # 녹화: 한글 경로에서 VideoWriter가 실패할 수 있어 임시 폴더에 쓰고 종료 시 outputs/recordings/ 로 이동
    rec_tmp, rec_writer, rec_buf, rec_t0 = None, None, [], time.time()
    if args.record:
        rec_tmp = Path(tempfile.gettempdir()) / f"{LOG_PREFIX}_{stamp}.mp4"
    diag_f = diag_w = None
    if args.diag:
        (OUT_DIR / "diag").mkdir(parents=True, exist_ok=True)
        diag_f = open(OUT_DIR / "diag" / f"{LOG_PREFIX}_{stamp}.csv", "w", newline="", encoding="utf-8-sig")
        diag_w = csv.writer(diag_f)
        diag_w.writerow(["frame", "time", "seat_id", "track_id", "score", "p_smooth", "state", "count", "dist", "reason",
                         "c_nose", "c_leye", "c_reye", "c_lear", "c_rear", "c_lsh", "c_rsh",
                         "c_lelb", "c_relb", "c_lwr", "c_rwr", "x1", "y1", "x2", "y2"])
    frame_no = -1

    def finish(pid, ended):
        for e in ended:
            if rec:
                rec.on_end(pid, e)
            else:
                print(f"  └ {pid} {e['label']} 종료 ({e['duration']:.1f}초)")

    win = "right ear  (q: quit, s: save, r: rescan seats)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    prev = time.time()
    try:
        while True:
            ok, frame, t = src.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            frame_no += 1
            if args.record:   # 처음 15프레임으로 실제 처리 속도를 재서 그 FPS로 저장 (재생 시 시간 일치)
                if rec_writer is None:
                    rec_buf.append(frame.copy())
                    if len(rec_buf) == 2:      # 첫 프레임은 모델 준비 시간이 섞여 있어 2번째부터 잼
                        rec_t0 = time.time()
                    if len(rec_buf) >= 15:
                        rec_fps = max(1.0, min(30.0, (len(rec_buf) - 2) / max(time.time() - rec_t0, 1e-3)))
                        rec_writer = cv2.VideoWriter(str(rec_tmp), cv2.VideoWriter_fourcc(*"mp4v"), rec_fps, (w, h))
                        for f in rec_buf:
                            rec_writer.write(f)
                        rec_buf = []
                        print(f"녹화 중 ({rec_fps:.1f} FPS)")
                else:
                    rec_writer.write(frame)
            res = pose.track(frame, imgsz=args.imgsz, persist=True, verbose=False, tracker=tracker_cfg)[0]

            # 1) 학생별 머리 영역
            items = []   # (pid, head_box, kp, conf)
            for pid, box, kp, conf in get_people(res):
                hb = head_crop_box(kp, conf, w, h)
                if hb is not None:
                    items.append((pid, hb, kp, conf))
            centers = [((hb[0] + hb[2]) / 2, (hb[1] + hb[3]) / 2, float(hb[2] - hb[0])) for _, hb, _, _ in items]

            # 0) 자리 훑기 단계: 감지는 하지 않고 머리 위치만 모음
            if seats.scanning:
                if seats.add_scan(centers, t):
                    print(f"[자리] 배치 사진: {seats.save(frame, LOG_PREFIX)}")
                    for sid, (sx, sy, ss) in seats.seats.items():
                        print(f"   {sid}: 화면 ({sx:.0f}, {sy:.0f})")
                show = frame.copy()
                for cx, cy, sz in centers:
                    cv2.circle(show, (int(cx), int(cy)), int(sz / 2), (0, 255, 255), 2)
                seats.draw(show)
                msg = f"Scanning seats... {seats.remaining(t):.1f}s  (people {len(items)})"
                cv2.rectangle(show, (8, 8), (520, 44), (0, 0, 0), -1)
                cv2.putText(show, msg, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(win, show)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                continue

            # 2) 점수: 분류 모델은 한 번에 묶어서(batch) 추론. 규칙 결과는 화면 디버그용으로 항상 계산
            # 손가락 검색: 두 손이 확실히 책상 위인 학생은 건너뜀. 프레임당 --finger-max 명까지
            #   (손이 머리 근처로 보이는 학생 먼저, 나머지는 오래 안 본 순서로 돌아가며. 못 본 학생은 0.5초 안의 이전 결과 사용)
            fingers_of = {}
            if finder is not None and (mode == "rule" or args.debug):
                cand = []
                for tid, _, kp, conf in items:
                    area = finger_search_area(kp, conf)
                    if area is not None:
                        cand.append((not area[2], finger_last.get(tid, -1e9), tid, area))
                for k, (_, _, tid, area) in enumerate(sorted(cand, key=lambda c: (c[0], c[1]))):
                    if k < args.finger_max:
                        fingers_of[tid] = finder.find(frame, area[0], area[1])
                        finger_cache[tid], finger_last[tid] = (t, fingers_of[tid]), t
                    elif tid in finger_cache and t - finger_cache[tid][0] <= 0.5:
                        fingers_of[tid] = finger_cache[tid][1]
            rules = [rule_score(kp, conf, fingers=fingers_of.get(tid)) for tid, _, kp, conf in items]
            if mode == "cls" and items:
                crops = [crop(frame, hb) for _, hb, _, _ in items]
                outs = cls_model.predict(crops, imgsz=224, verbose=False)
                scores = [float(o.probs.data[target_idx]) for o in outs]
            else:
                scores = [r[0] for r in rules]

            # 3) 횟수 집계 + 그리기
            show, started, seen = frame.copy(), [], set()
            if mode == "rule" or args.debug:
                for _, d, dbg in rules:
                    draw_rule_debug(show, dbg, d)
            # 사람 → 책상 번호 (추적 ID가 바뀌어도 같은 책상이면 같은 번호). 자리 밖 사람(감독관 등)은 기록 안 함
            sids = seats.assign([(it[0], c) for it, c in zip(items, centers)])
            seats.draw(show, occupied=set(v for v in sids.values() if v))
            for (tid, hb, kp_, conf_), s, (_, dist, dbg) in zip(items, scores, rules):
                pid = sids[tid]
                if pid is None:
                    cv2.rectangle(show, (hb[0], hb[1]), (hb[2], hb[3]), (150, 150, 150), 1)
                    cv2.putText(show, "no seat", (hb[0] + 3, hb[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (150, 150, 150), 1, cv2.LINE_AA)
                    if diag_w:
                        diag_w.writerow([frame_no, f"{t:.2f}", "", tid, "", "", "", "", "", "no seat"])
                    continue
                seen.add(pid)
                last_seen[pid] = t
                c = counters.setdefault(pid, TouchCounter(on_th=args.on, off_th=args.off, min_dur=args.dur, release=args.release))
                out = c.update(s, t)
                if diag_w:
                    diag_w.writerow([frame_no, f"{t:.2f}", pid, tid, "" if s is None else f"{s:.3f}",
                                     "" if out["p"] is None else f"{out['p']:.3f}", c.state, c.count,
                                     "" if dist is None else f"{dist:.3f}", dbg["reason"]]
                                    + [f"{conf_[i]:.2f}" for i in range(11)] + list(map(int, hb)))
                for ev in out["events"]:
                    msg = f"{src.clock(ev['start_t'])} {pid} {ev['label']}"
                    print(f"[EVENT] {msg} 시작 (확정 {src.clock(ev['t'])}, {pid} 누적 {c.count}회)")
                    recent.appendleft(msg)
                    started.append((pid, ev, hb))
                finish(pid, out["ended"])
                draw(show, pid, hb, out["p"], c, mode)

            for pid, c in counters.items():
                if pid not in seen and pid in last_seen:
                    c.update(None, t)
            if diag_w and not items:
                diag_w.writerow([frame_no, f"{t:.2f}", "", "", "", "", "", "", "", "no person"])
            for pid in [p for p, ts in last_seen.items() if t - ts > args.forget]:
                last_seen.pop(pid)
                finish(pid, counters[pid].close_open())

            now = time.time()
            fps, prev = 1.0 / max(now - prev, 1e-6), now
            lines = [f"{src.clock(t)}  FPS {fps:.1f}  mode {mode}  seats {len(seats.seats)}  people {len(items)}  "
                     f"events {sum(c.count for c in counters.values())}"] + [f"  {m}" for m in recent]
            ov = show.copy()
            cv2.rectangle(ov, (8, 8), (560, 16 + 22 * len(lines)), (0, 0, 0), -1)
            cv2.addWeighted(ov, 0.55, show, 0.45, 0, show)
            for i, s in enumerate(lines):
                cv2.putText(show, s, (16, 28 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255) if i == 0 else (120, 180, 255), 1, cv2.LINE_AA)
            if rec:
                for pid, ev, hb in started:
                    rec.on_start(pid, ev, show, hb)
            cv2.imshow(win, show)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                print("[자리] 다시 훑는 중 (기존 번호 유지, 새 자리만 추가)")
                seats.rescan()
            if key == ord("s"):
                OUT_DIR.mkdir(exist_ok=True)
                name = OUT_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_frame.jpg"
                imwrite(name, show)
                print("saved", name)
    except KeyboardInterrupt:
        print("\n중단됨 (Ctrl+C)")
    finally:
        src.release()
        cv2.destroyAllWindows()
        if diag_f:
            diag_f.close()
            print(f"진단 기록: {OUT_DIR / 'diag' / f'{LOG_PREFIX}_{stamp}.csv'}")
        if args.record:
            if rec_writer is None and rec_buf:     # 15프레임 전에 끝난 경우
                rec_writer = cv2.VideoWriter(str(rec_tmp), cv2.VideoWriter_fourcc(*"mp4v"), 8.0,
                                             (rec_buf[0].shape[1], rec_buf[0].shape[0]))
                for f in rec_buf:
                    rec_writer.write(f)
            if rec_writer is not None:
                rec_writer.release()
                dst = OUT_DIR / "recordings" / rec_tmp.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(rec_tmp), str(dst))
                print(f"녹화 파일: {dst}")
        for pid, c in counters.items():
            finish(pid, c.close_open())
        if rec:
            rec.close()
        print("\n=== 책상별 오른쪽 귀 만지기 횟수 ===")
        for pid, c in sorted(counters.items()):
            if c.count:
                print(f"{pid}: {c.count}회")


if __name__ == "__main__":
    main()

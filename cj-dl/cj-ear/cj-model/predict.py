"""
귀 만지기 실시간 감지 (왼쪽·오른쪽 한 번에) — ear_detector.py 단독 테스트용 실행 파일

흐름: 영상 → YOLO-pose 추적 → 자리(책상 번호) 배정 → EarDetector.update() → 화면·기록
  ※ 판단은 전부 ear_detector.py (팀 통합 프로그램도 같은 부품을 불러 씀)
     이 파일은 카메라 열기, 자리 인식, 화면 표시, 기록만 담당

사용 예)
  python predict.py --source 0                          # 웹캠 (번호는 --list-cams 없이 0, 1 ... 시도)
  python predict.py --source 0 --record --diag          # 녹화 + 프레임별 판단 기록 (튜닝·원인 분석용)
  python predict.py --source outputs/recordings/xxx.mp4 # 녹화 영상 다시 돌리기

키: q 종료 / s 현재 프레임 저장 / r 자리 다시 훑기(새로 온 학생 추가, 기존 번호 유지)
저장: outputs/ear_YYYYMMDD.csv (behavior = left_ear / right_ear) + outputs/snapshots/YYYYMMDD/
"""
import argparse
import csv
import shutil
import tempfile
import time
from collections import deque
from pathlib import Path

import cv2

from common import (BASE, LOG_PREFIX, MODEL_DIR, OUT_DIR, EventRecorder, FrameSource,
                    get_people, head_crop_box, imwrite, load_yolo)
from ear_detector import EAR_SIDES, EarDetector

# 자리(책상 번호) 인식은 공통 모듈 <프로젝트 폴더>/cj-seat/seats.py 를 불러 씀 (모든 기능이 같은 번호)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cj-seat"))
from seats import SeatMap  # noqa: E402

SIDE_TAG = {"left_ear": "L", "right_ear": "R"}
SIDE_COLOR = {"left_ear": (255, 255, 0), "right_ear": (0, 255, 255)}   # 하늘색 = 왼쪽 귀, 노랑 = 오른쪽 귀


def draw_person(show, pid, hb, infos):
    """머리 박스 + 좌우 점수. 둘 중 하나라도 만지는 중이면 빨간 박스"""
    alert = [i["side"] for i in infos if i["state"] == "ALERT"]
    color = (0, 0, 255) if alert else (0, 200, 0)
    x1, y1, x2, y2 = hb
    cv2.rectangle(show, (x1, y1), (x2, y2), color, 3 if alert else 2)
    parts = [f"{SIDE_TAG[i['side']]}={'--' if i['p'] is None else format(i['p'], '.2f')}({i['count']})" for i in infos]
    label = f"{pid} " + " ".join(parts) + "".join(f"  !{s.replace('_', ' ').upper()}" for s in alert)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(show, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(show, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_debug(show, infos):
    """판단 근거: 원 = 귀(하늘색 왼쪽 / 노랑 오른쪽), 초록·분홍 = 손가락, 하늘색 점 = 손목, 빨간 x = 입"""
    drawn_hands = False
    for i in infos:
        dbg, col = i["dbg"], SIDE_COLOR[i["side"]]
        ear = dbg["ear"]
        if ear is None:
            continue
        cv2.circle(show, tuple(map(int, ear)), 7, col, 2)
        txt = f"{i['dist']:.2f}" if i["dist"] is not None else dbg["reason"]
        cv2.putText(show, txt, (int(ear[0]) + 8, int(ear[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        if dbg["best"] is not None:
            cv2.line(show, tuple(map(int, ear)), tuple(map(int, dbg["best"])), col, 1)
        if not drawn_hands:                     # 손·입은 좌우 공통이라 한 번만
            drawn_hands = True
            if dbg.get("mouth") is not None:
                cv2.drawMarker(show, tuple(map(int, dbg["mouth"])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
            for hl in dbg.get("fingers") or []:
                for k, (x, y) in enumerate(hl):
                    tip = k in (4, 8, 12, 16, 20)
                    cv2.circle(show, (int(x), int(y)), 3 if tip else 2, (255, 0, 255) if tip else (0, 220, 0), -1)
            for wrist, tip in dbg["hands"]:
                cv2.circle(show, tuple(map(int, wrist)), 5, (255, 200, 0), -1)
                if tip is not None:
                    cv2.line(show, tuple(map(int, wrist)), tuple(map(int, tip)), (255, 0, 255), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="웹캠 번호 / 영상 경로 / tcp·http 스트림 주소")
    ap.add_argument("--cam-res", default="1920x1080",
                    help="웹캠 해상도 (예: 1280x720). 웹캠이 켜지자마자 USB에서 끊기면 낮춰 볼 것")
    ap.add_argument("--pose", default=str(MODEL_DIR / "yolo11n-pose.pt"))
    ap.add_argument("--imgsz", type=int, default=960, help="포즈 입력 크기. 20명 교실 기준 960 권장 (640은 뒷줄 놓침)")
    ap.add_argument("--on", type=float, default=0.6, help="이 점수 이상이면 '만지는 중'")
    ap.add_argument("--off", type=float, default=0.4, help="이 점수 아래로 내려오면 종료")
    ap.add_argument("--dur", type=float, default=0.2, help="몇 초 이상 지속돼야 1회로 셀지")
    ap.add_argument("--release", type=float, default=0.5, help="손을 뗀 상태가 이 시간(초) 이어져야 종료")
    ap.add_argument("--forget", type=float, default=10.0, help="이 시간(초) 이상 안 보인 학생 정리")
    ap.add_argument("--no-save", action="store_true", help="스냅샷·이벤트 기록 끄기")
    ap.add_argument("--no-debug", action="store_true", help="귀·손가락 위치 표시 끄기")
    ap.add_argument("--no-fingers", action="store_true", help="MediaPipe 손가락 모델 끄기 (팔 방향 추정만 사용)")
    ap.add_argument("--no-verify", action="store_true", help="2단계 검증 모델 끄기 (규칙만 사용)")
    ap.add_argument("--verify-th", type=float, default=None, help="검증 기준 (기본: 모델에 저장된 값). 높이면 오탐↓ 놓침↑")
    ap.add_argument("--finger-max", type=int, default=8, help="프레임당 손가락 검색 최대 인원 (1명 약 20ms)")
    ap.add_argument("--scan", type=float, default=5.0, help="시작할 때 교실을 훑어 자리를 인식하는 시간(초)")
    ap.add_argument("--seat-match", type=float, default=1.0, help="자리 머리 크기의 이 배수 안에 있는 사람을 그 책상 학생으로 봄")
    ap.add_argument("--record", action="store_true", help="입력 영상을 outputs/recordings/ 에 녹화")
    ap.add_argument("--diag", action="store_true", help="프레임·학생·좌우별 점수와 판단 이유를 outputs/diag/ CSV로 기록")
    args = ap.parse_args()

    pose = load_yolo(args.pose)
    ear = EarDetector(on=args.on, off=args.off, dur=args.dur, release=args.release, forget=args.forget,
                      fingers=not args.no_fingers, finger_max=args.finger_max,
                      verify=not args.no_verify, verify_th=args.verify_th)
    src = FrameSource(args.source, tuple(int(v) for v in args.cam_res.lower().split("x")))
    rec = None if args.no_save else EventRecorder(src.clock, LOG_PREFIX)
    seats = SeatMap(scan_sec=args.scan, match=args.seat_match, out_dir=OUT_DIR, prefix=LOG_PREFIX)
    print(f"[자리] 처음 {args.scan:.0f}초 동안 교실을 훑어 책상 번호를 매깁니다. 학생들은 자리에 앉아 있어 주세요")
    tracker_cfg = str(BASE / "tracker.yaml")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    recent = deque(maxlen=6)

    rec_tmp, rec_writer, rec_buf, rec_t0 = None, None, [], time.time()
    if args.record:   # 한글 경로에서 VideoWriter가 실패할 수 있어 임시 폴더에 쓰고 종료 시 이동
        rec_tmp = Path(tempfile.gettempdir()) / f"{LOG_PREFIX}_{stamp}.mp4"
    diag_f = diag_w = None
    if args.diag:
        (OUT_DIR / "diag").mkdir(parents=True, exist_ok=True)
        diag_f = open(OUT_DIR / "diag" / f"{LOG_PREFIX}_{stamp}.csv", "w", newline="", encoding="utf-8-sig")
        diag_w = csv.writer(diag_f)
        diag_w.writerow(["frame", "time", "seat_id", "track_id", "side", "score", "p_smooth", "state", "count", "dist",
                         "reason", "c_nose", "c_leye", "c_reye", "c_lear", "c_rear", "c_lsh", "c_rsh",
                         "c_lelb", "c_relb", "c_lwr", "c_rwr", "x1", "y1", "x2", "y2"])
    frame_no = -1

    def finish(ended):
        for pid, e in ended:
            if rec:
                rec.on_end(pid, e)
            else:
                print(f"  └ {pid} {e['label']} 종료 ({e['duration']:.1f}초)")

    win = "ear L/R  (q: quit, s: save, r: rescan seats)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    prev = time.time()
    try:
        while True:
            ok, frame, t = src.read()
            if not ok:
                if src.is_live:
                    print("[카메라] 화면이 끊겼습니다 → 웹캠 USB 연결을 확인하세요 (장치 관리자에서 사라졌다면 다시 꽂기, 다른 포트·허브 없이 직접 연결)")
                break
            h, w = frame.shape[:2]
            frame_no += 1
            if args.record:   # 실제 처리 속도로 저장 (첫 프레임은 모델 준비 시간이 섞여 2번째부터 잼)
                if rec_writer is None:
                    rec_buf.append(frame.copy())
                    if len(rec_buf) == 2:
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

            people = get_people(res)

            # 자리(책상 번호): 처음 --scan 초는 교실을 훑기만 하고 감지하지 않음 (cj-seat/seats.py)
            sids = seats.update(frame, t, people)
            if sids is None:
                show = frame.copy()
                seats.draw_scanning(show, t, people)
                cv2.imshow(win, show)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                continue

            items = []   # (추적ID, 머리 박스, kp, conf) — 머리 박스는 화면 표시·스냅샷용
            for tid, box, kp, conf in people:
                hb = head_crop_box(kp, conf, w, h)
                if hb is not None:
                    items.append((tid, hb, kp, conf))
            # 자리 밖 사람(감독관 등)은 판단·기록 안 함
            seated = [(sids[tid], hb, kp, conf, tid) for tid, hb, kp, conf in items if sids[tid] is not None]
            out = ear.update(frame, t, [(pid, kp, conf) for pid, _, kp, conf, _ in seated])

            show, started = frame.copy(), []
            seats.draw(show, occupied={s[0] for s in seated})
            info_of = {}
            for i in out["info"]:
                info_of.setdefault(i["pid"], []).append(i)
            for tid, hb, kp, conf in items:
                if sids[tid] is None:
                    seats.draw_unseated(show, hb)
                    if diag_w:
                        diag_w.writerow([frame_no, f"{t:.2f}", "", tid, "", "", "", "", "", "", "no seat"])
            for pid, hb, kp, conf, tid in seated:
                infos = info_of.get(pid, [])
                if not args.no_debug:
                    draw_debug(show, infos)
                draw_person(show, pid, hb, infos)
                if diag_w:
                    for i in infos:
                        diag_w.writerow([frame_no, f"{t:.2f}", pid, tid, i["side"],
                                         "" if i["score"] is None else f"{i['score']:.3f}",
                                         "" if i["p"] is None else f"{i['p']:.3f}", i["state"], i["count"],
                                         "" if i["dist"] is None else f"{i['dist']:.3f}", i["reason"]]
                                        + [f"{conf[k]:.2f}" for k in range(11)] + list(map(int, hb)))
            hb_of = {pid: hb for pid, hb, _, _, _ in seated}
            for pid, ev in out["events"]:
                msg = f"{src.clock(ev['start_t'])} {pid} {ev['label']}"
                print(f"[EVENT] {msg} 시작 (확정 {src.clock(ev['t'])})")
                recent.appendleft(msg)
                started.append((pid, ev, hb_of[pid]))
            finish(out["ended"])
            for pid, e in out["rejected"]:
                if rec:
                    rec.on_reject(pid, e)
                else:
                    print(f"  └ {pid} {e['label']} 검증 탈락 (확률 {e.get('verify', 0):.2f})")
            if diag_w and not items:
                diag_w.writerow([frame_no, f"{t:.2f}", "", "", "", "", "", "", "", "", "no person"])

            now = time.time()
            fps, prev = 1.0 / max(now - prev, 1e-6), now
            n_ev = sum(sum(v.values()) for v in ear.counts().values())
            lines = [f"{src.clock(t)}  FPS {fps:.1f}  seats {len(seats.seats)}  people {len(items)}  events {n_ev}"] \
                + [f"  {m}" for m in recent]
            ov = show.copy()
            cv2.rectangle(ov, (8, 8), (560, 16 + 22 * len(lines)), (0, 0, 0), -1)
            cv2.addWeighted(ov, 0.55, show, 0.45, 0, show)
            for k, s in enumerate(lines):
                cv2.putText(show, s, (16, 28 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255) if k == 0 else (120, 180, 255), 1, cv2.LINE_AA)
            if rec:
                for pid, ev, hb in started:
                    rec.on_start(pid, ev, show, hb)
            cv2.imshow(win, show)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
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
        finish(ear.close())
        if rec:
            rec.close()
        print("\n=== 책상별 귀 만지기 횟수 ===")
        for pid, c in sorted(ear.counts().items()):
            if any(c.values()):
                print(f"{pid}: 왼쪽 {c['left_ear']}회, 오른쪽 {c['right_ear']}회")


if __name__ == "__main__":
    main()

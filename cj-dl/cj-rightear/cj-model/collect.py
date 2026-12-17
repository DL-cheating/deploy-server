"""
오른쪽 귀(안경) 만지기 - 학습 데이터 수집

카메라 영상에서 학생의 머리 영역을 잘라 cj-data/images/<클래스>/ 에 저장
(predict.py와 똑같은 방식으로 자르므로 학습·예측 조건이 일치)

사용 예)
  python collect.py --source tcp://10.239.48.62:8888
  python collect.py --source tcp://10.239.48.62:8888 --all     # 화면 속 모든 학생 저장

키:
  1  normal   녹화 시작/정지  (평소 자세 + 헷갈리는 동작: 턱 괴기, 왼쪽 귀·머리 만지기, 필기 등)
  2  right_ear 녹화 시작/정지  (오른쪽 귀·안경다리 만지기)
  0 / space  녹화 정지
  q  종료

녹화 중에는 --interval 초마다 저장. 녹화를 켤 때마다 '세션'이 새로 생기고,
train.py는 세션 단위로 train/val을 나눔 (연속 프레임이 양쪽에 섞여 점수가 부풀려지는 것 방지)
"""
import argparse
import time

import cv2
import numpy as np

from common import (IMG_DIR, MODEL_DIR, TARGET_CLASS, FrameSource, crop, get_people,
                    head_crop_box, imwrite, load_yolo)

CLASSES = {ord("1"): "normal", ord("2"): TARGET_CLASS}


def count_images():
    return {c: len(list((IMG_DIR / c).glob("*.jpg"))) if (IMG_DIR / c).exists() else 0
            for c in CLASSES.values()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--pose", default=str(MODEL_DIR / "yolo11n-pose.pt"))
    ap.add_argument("--imgsz", type=int, default=960, help="포즈 입력 크기. 20명 교실 기준 960 권장 (640은 뒷줄 놓침)")
    ap.add_argument("--interval", type=float, default=0.25, help="녹화 중 저장 간격(초)")
    ap.add_argument("--all", action="store_true", help="화면 속 모든 학생 저장 (기본: 가장 큰 1명)")
    args = ap.parse_args()

    pose = load_yolo(args.pose)
    src = FrameSource(args.source)
    for c in CLASSES.values():
        (IMG_DIR / c).mkdir(parents=True, exist_ok=True)

    rec_cls, session, saved_in_session, last_save = None, None, 0, 0.0
    counts = count_images()
    win = "collect  (1: normal, 2: right_ear, 0: stop, q: quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("저장 위치:", IMG_DIR)
    print("현재 장수:", counts)

    try:
        while True:
            ok, frame, t = src.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            res = pose.track(frame, imgsz=args.imgsz, persist=True, verbose=False, tracker="bytetrack.yaml")[0]
            people = get_people(res)

            # 대상 학생: 기본은 박스가 가장 큰 1명
            targets = []
            for pid, box, kp, conf in people:
                hb = head_crop_box(kp, conf, w, h)
                if hb is not None:
                    targets.append((pid, box, hb))
            if targets and not args.all:
                targets = [max(targets, key=lambda x: (x[1][2] - x[1][0]) * (x[1][3] - x[1][1]))]

            # 저장
            now = time.time()
            if rec_cls and targets and now - last_save >= args.interval:
                for pid, _, hb in targets:
                    name = f"{session}_ID{pid}_{saved_in_session:04d}.jpg"
                    imwrite(IMG_DIR / rec_cls / name, crop(frame, hb))
                    saved_in_session += 1
                    counts[rec_cls] += 1
                last_save = now

            # 화면
            show = frame.copy()
            for pid, box, hb in targets:
                color = (0, 0, 255) if rec_cls == TARGET_CLASS else (0, 200, 0) if rec_cls else (200, 200, 200)
                cv2.rectangle(show, hb[:2], hb[2:], color, 2)
                cv2.putText(show, f"ID{pid}", (hb[0], hb[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            if targets:   # 실제로 저장되는 모습 미리보기 (오른쪽 위)
                pv = crop(frame, targets[0][2], 180)
                show[10:190, w - 190:w - 10] = pv
            status = f"REC {rec_cls}  (+{saved_in_session})" if rec_cls else "idle"
            lines = [status] + [f"{c}: {n}" for c, n in counts.items()]
            for i, s in enumerate(lines):
                cv2.putText(show, s, (15, 35 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 0, 255) if (i == 0 and rec_cls) else (255, 255, 255), 2, cv2.LINE_AA)
            if not targets:
                cv2.putText(show, "no head found", (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.imshow(win, show)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in CLASSES:
                new = CLASSES[key]
                if rec_cls == new:                       # 같은 키 다시 누르면 정지
                    print(f"[정지] {rec_cls} 세션 {session}: {saved_in_session}장")
                    rec_cls = None
                else:
                    if rec_cls:
                        print(f"[정지] {rec_cls} 세션 {session}: {saved_in_session}장")
                    rec_cls, session, saved_in_session = new, time.strftime("%Y%m%d_%H%M%S"), 0
                    print(f"[녹화] {rec_cls} 세션 {session}")
            if key in (ord("0"), ord(" ")) and rec_cls:
                print(f"[정지] {rec_cls} 세션 {session}: {saved_in_session}장")
                rec_cls = None
    except KeyboardInterrupt:
        pass
    finally:
        src.release()
        cv2.destroyAllWindows()
        print("최종 장수:", count_images())


if __name__ == "__main__":
    main()

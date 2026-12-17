"""
웹캠 실시간 테스트 (webcam_check)

학습한 모델을 웹캠에 연결해 실시간으로 판정을 확인하고,
잘못 판정한 장면은 saved_frames/ 에 저장해 재학습에 씁니다.

사용법
- 이미지 DL 모델은 MODEL_TYPE = "torch", YOLO는 "yolo"로 바꾸면 됩니다.
- MODEL_PATH와 CLASS_NAMES는 본인 모델에 맞게 수정하세요.
  클래스 순서는 학습 때 폴더 순서와 같아야 합니다.
- 모델 구조가 ResNet18이 아니면 models.resnet18 부분을 본인이 학습에 쓴 구조로 바꿔야 합니다.
  모델 전체를 저장했다면 그대로 불러옵니다.
- 로컬 Jupyter나 일반 .py로 실행하세요.
  창에서 q로 종료하고, s로 현재 프레임을 saved_frames/ 에 저장합니다.
- MODEL_PATH와 SAVE_DIR은 실행하는 위치(현재 폴더) 기준 경로입니다.
"""

import os
import time
import cv2
import numpy as np
from collections import deque

MODEL_TYPE = "yolo"
MODEL_PATH = "yolo11n-pose.pt"
CLASS_NAMES = ["normal", "note", "pass", "look_around", "phone"]
IMG_SIZE = 224
CAM_INDEX = 0
PREDICT_EVERY = 2
SMOOTH_N = 7
SAVE_DIR = "saved_frames"

# ===== 3번 담당 판정 규칙 (YOLO pose 모드에서만 동작) =====
PERSON_CONF = 0.5     # 이 확률 이상인 사람만 '있음'으로 봄
KP_CONF = 0.5         # 이 확률 이상인 관절만 '보임'으로 봄

# 1) 자리비움
ABSENT_SEC = 3.0      # 사람이 이 시간(초) 이상 안 보이면 자리비움

# 2) 옷(얼굴 밑) 만지기
TOUCH_SEC = 1.0       # 임의값. 손목이 '턱~가슴' 영역에 이 시간(초) 이상 있으면 1회

# 3) 손목 책상 위에 없음
WRIST_SEC = 2.0       # 양손이 책상 기준선 아래(또는 안 보임)로 이 시간(초) 이상이면 1회
DESK_MARGIN = 40      # 기준선보다 이 픽셀 이상 내려가야 '책상 아래'로 봄
# 기준선은 실행 중 양손을 책상 위에 올리고 d 키를 눌러 정함

RESULT_DIR = "results"  # 종료 후 결과 저장 폴더

# COCO 관절 번호
NOSE, L_SH, R_SH, L_WR, R_WR = 0, 5, 6, 9, 10


class Episode:
    """조건이 min_sec 이상 이어지면 1회로 세는 도우미"""

    def __init__(self, name, min_sec):
        self.name, self.min_sec = name, min_sec
        self.since = None      # 조건이 처음 참이 된 시각
        self.active = False    # 지금 1회로 세어진 상태인지
        self.count = 0
        self.total = 0.0
        self.events = []       # (시작, 끝) 기록

    def update(self, cond, t):
        if cond:
            if self.since is None:
                self.since = t
            if not self.active and t - self.since >= self.min_sec:
                self.active = True
                self.count += 1
                print(f"[{self.name}] {time.strftime('%H:%M:%S')}  {self.count}회째")
        else:
            self.close(t)

    def close(self, t):
        if self.active:
            self.total += t - self.since
            self.events.append((self.since, t))
            print(f"[{self.name} 끝] {time.strftime('%H:%M:%S')}  {t - self.since:.1f}초")
        self.since, self.active = None, False

    def current(self, t):
        return t - self.since if self.active else 0.0

os.makedirs(SAVE_DIR, exist_ok=True)

if MODEL_TYPE == "torch":
    import torch
    import torchvision.models as models

    device = "cuda" if torch.cuda.is_available() else "cpu"
    obj = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    if isinstance(obj, dict):
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        model.load_state_dict(obj)
    else:
        model = obj
    model.to(device).eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
else:
    from ultralytics import YOLO
    model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

history = deque(maxlen=SMOOTH_N)
label_text = ""
annotated = None
frame_idx = 0
prev_time = time.time()

# 판정 상태
start_time = time.time()
ep_absent = Episode("자리비움", ABSENT_SEC)
ep_touch = Episode("옷 만지기", TOUCH_SEC)
ep_wrist = Episode("손목 책상 밖", WRIST_SEC)
desk_y = None             # 책상 기준선 (d 키로 설정)
touch_zone = None         # 화면에 그릴 '턱~가슴' 영역
last_wrists = []          # d 키를 눌렀을 때 쓸 현재 손목 높이

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % PREDICT_EVERY == 0:
        if MODEL_TYPE == "torch":
            rgb = cv2.cvtColor(cv2.resize(frame, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
            x = (rgb.astype(np.float32) / 255.0 - mean) / std
            x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
            history.append(probs)
            avg = np.mean(history, axis=0)
            idx = int(avg.argmax())
            label_text = f"{CLASS_NAMES[idx]} {avg[idx]:.2f}"
        else:
            result = model(frame, verbose=False)[0]
            annotated = result.plot()

            t = time.time()
            boxes = result.boxes
            confs = boxes.conf.cpu().numpy() if boxes is not None else np.array([])
            people = [i for i, c in enumerate(confs) if c >= PERSON_CONF]

            # 1) 자리비움: 사람이 없으면 조건 참
            ep_absent.update(len(people) == 0, t)

            touching = False
            wrist_off = False
            touch_zone = None
            last_wrists = []
            if people and result.keypoints is not None:
                # 가장 크게 보이는 사람 1명을 대상으로 (노트북 웹캠 = 나)
                xyxy = boxes.xyxy.cpu().numpy()
                areas = [(xyxy[i][2] - xyxy[i][0]) * (xyxy[i][3] - xyxy[i][1]) for i in people]
                p = people[int(np.argmax(areas))]
                kxy = result.keypoints.xy[p].cpu().numpy()
                kc = result.keypoints.conf[p].cpu().numpy() if result.keypoints.conf is not None else np.ones(17)
                seen = lambda k: kc[k] >= KP_CONF

                wrists = [kxy[k] for k in (L_WR, R_WR) if seen(k)]
                last_wrists = [w[1] for w in wrists]

                # 2) 옷 만지기: 손목이 양 어깨 사이 & 턱~가슴 높이에 있음
                if seen(NOSE) and seen(L_SH) and seen(R_SH):
                    sx1, sx2 = sorted([kxy[L_SH][0], kxy[R_SH][0]])
                    sw = sx2 - sx1
                    sh_y = (kxy[L_SH][1] + kxy[R_SH][1]) / 2
                    nose_y = kxy[NOSE][1]
                    zx1, zx2 = sx1 - 0.1 * sw, sx2 + 0.1 * sw
                    zy1 = nose_y + 0.5 * (sh_y - nose_y)   # 대략 턱
                    zy2 = sh_y + 0.7 * sw                 # 대략 가슴
                    touch_zone = (int(zx1), int(zy1), int(zx2), int(zy2))
                    touching = any(zx1 <= x <= zx2 and zy1 <= y <= zy2 for x, y in wrists)

                # 3) 손목 책상 위에 없음: 양손 모두 기준선 아래거나 안 보임
                if desk_y is not None:
                    def off(k):
                        return (not seen(k)) or kxy[k][1] > desk_y + DESK_MARGIN
                    wrist_off = off(L_WR) and off(R_WR)

            ep_touch.update(touching, t)
            ep_wrist.update(wrist_off, t)

    show = annotated.copy() if (MODEL_TYPE == "yolo" and annotated is not None) else frame.copy()

    if MODEL_TYPE == "torch":
        cv2.putText(show, label_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    else:
        # 화면 표시 (OpenCV는 한글을 못 써서 영어로 표시)
        t = time.time()
        h, w = show.shape[:2]
        if touch_zone is not None:
            cv2.rectangle(show, touch_zone[:2], touch_zone[2:], (0, 255, 255), 2)
        if desk_y is not None:
            cv2.line(show, (0, int(desk_y)), (w, int(desk_y)), (255, 0, 255), 2)
            cv2.putText(show, "desk line", (w - 150, int(desk_y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        else:
            cv2.putText(show, "Put both hands on desk and press d", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

        rows = [
            ("Away", ep_absent, (0, 0, 255)),
            ("Touch clothes", ep_touch, (0, 255, 255)),
            ("Hands off desk", ep_wrist, (255, 0, 255)),
        ]
        alerts = []
        for i, (label, ep, color) in enumerate(rows):
            total = ep.total + ep.current(t)
            cv2.putText(show, f"{label}: {ep.count}  ({total:.0f}s)", (20, 130 + 35 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            if ep.active:
                alerts.append((f"{label.upper()} {ep.current(t):.0f}s", color))
        for i, (msg, color) in enumerate(alerts):
            cv2.putText(show, msg, (w // 2 - 50, 50 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 4)
        if alerts:
            cv2.rectangle(show, (0, 0), (w - 1, h - 1), alerts[0][1], 12)

    now = time.time()
    fps = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now
    cv2.putText(show, f"FPS {fps:.1f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("webcam_check  (q: quit, s: save frame, d: set desk line)", show)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("d") and MODEL_TYPE == "yolo":
        if last_wrists:
            desk_y = float(np.mean(last_wrists))
            print(f"[기준선] 책상 기준선 설정: y = {desk_y:.0f}")
        else:
            print("[기준선] 손목이 안 보여요. 양손을 책상 위에 보이게 두고 다시 d")
    if key == ord("s"):
        name = f"{SAVE_DIR}/{int(time.time())}_{label_text.split(' ')[0]}.jpg"
        cv2.imwrite(name, frame)

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()

if MODEL_TYPE == "yolo":
    import json

    end_time = time.time()
    for ep in (ep_absent, ep_touch, ep_wrist):
        ep.close(end_time)

    hhmmss = lambda s: time.strftime("%H:%M:%S", time.localtime(s))
    result = {
        "start": hhmmss(start_time),
        "end": hhmmss(end_time),
        "duration_sec": round(end_time - start_time, 1),
        "absent": {"value": 1 if ep_absent.count > 0 else 0, "count": ep_absent.count,
                   "total_sec": round(ep_absent.total, 1),
                   "events": [[hhmmss(a), hhmmss(b)] for a, b in ep_absent.events]},
        "touch_clothes": {"count": ep_touch.count, "total_sec": round(ep_touch.total, 1),
                          "events": [[hhmmss(a), hhmmss(b)] for a, b in ep_touch.events]},
        "hands_off_desk": {"count": ep_wrist.count, "total_sec": round(ep_wrist.total, 1),
                           "desk_line_set": desk_y is not None,
                           "events": [[hhmmss(a), hhmmss(b)] for a, b in ep_wrist.events]},
    }

    os.makedirs(RESULT_DIR, exist_ok=True)
    out = os.path.join(RESULT_DIR, f"result_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 콘솔 결과
    print("\n========== 결과 ==========")
    print(f"시험 시간      : {result['start']} ~ {result['end']} ({result['duration_sec']}초)")
    print(f"자리비움       : 판정 {result['absent']['value']}, {ep_absent.count}회, 총 {ep_absent.total:.1f}초")
    print(f"옷 만지기      : {ep_touch.count}회, 총 {ep_touch.total:.1f}초")
    if desk_y is None:
        print("손목 책상 밖   : 기준선을 안 정해서 측정 안 함 (d 키)")
    else:
        print(f"손목 책상 밖   : {ep_wrist.count}회, 총 {ep_wrist.total:.1f}초")
    print(f"저장 파일      : {out}")

    # 결과 화면 (아무 키나 누르면 닫힘)
    board = np.full((360, 760, 3), 30, dtype=np.uint8)
    lines = [
        ("RESULT", (255, 255, 255), 1.2),
        (f"Time  {result['start']} - {result['end']}  ({result['duration_sec']:.0f}s)", (200, 200, 200), 0.7),
        (f"Away from seat : {result['absent']['value']}  ({ep_absent.count} times, {ep_absent.total:.0f}s)", (80, 80, 255), 0.8),
        (f"Touch clothes  : {ep_touch.count} times  ({ep_touch.total:.0f}s)", (0, 255, 255), 0.8),
        (f"Hands off desk : {ep_wrist.count} times  ({ep_wrist.total:.0f}s)" if desk_y is not None
         else "Hands off desk : not measured (press d)", (255, 0, 255), 0.8),
        ("Press any key to close", (150, 150, 150), 0.6),
    ]
    for i, (txt, color, scale) in enumerate(lines):
        cv2.putText(board, txt, (30, 50 + 55 * i), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
    cv2.imshow("result", board)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

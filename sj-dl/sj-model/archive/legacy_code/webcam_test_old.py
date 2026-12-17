import os
import time
import cv2
import numpy as np
from collections import deque

MODEL_TYPE = “torch”
MODEL_PATH = “dl_model/models/pose_best.pt”
CLASS_NAMES = [“normal”, “note”, “pass”, “look_around”, “phone”]
IMG_SIZE = 224
CAM_INDEX = 0
PREDICT_EVERY = 2
SMOOTH_N = 7
SAVE_DIR = “saved_frames”

os.makedirs(SAVE_DIR, exist_ok=True)

if MODEL_TYPE == “torch”:
    import torch
    import torchvision.models as models

    device = “cuda” if torch.cuda.is_available() else “cpu”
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
label_text = “”
annotated = None
frame_idx = 0
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % PREDICT_EVERY == 0:
        if MODEL_TYPE == “torch”:
            rgb = cv2.cvtColor(cv2.resize(frame, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
            x = (rgb.astype(np.float32) / 255.0 - mean) / std
            x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
            history.append(probs)
            avg = np.mean(history, axis=0)
            idx = int(avg.argmax())
            label_text = f”{CLASS_NAMES[idx]} {avg[idx]:.2f}”
        else:
            result = model(frame, verbose=False)[0]
            annotated = result.plot()

    show = annotated.copy() if (MODEL_TYPE == “yolo” and annotated is not None) else frame.copy()

    if MODEL_TYPE == “torch”:
        cv2.putText(show, label_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    now = time.time()
    fps = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now
    cv2.putText(show, f”FPS {fps:.1f}“, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow(“webcam_check  (q: quit, s: save frame)“, show)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(“q”):
        break
    if key == ord(“s”):
        name = f”{SAVE_DIR}/{int(time.time())}_{label_text.split(' ’)[0]}.jpg”
        cv2.imwrite(name, frame)

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()
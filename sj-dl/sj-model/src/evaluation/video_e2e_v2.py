"""배포 파이프라인 종단(end-to-end) 검사: 원본 영상의 전체 프레임(1920x1080, 2명) -> 사람 검출 -> 크롭 -> 분류.

미리 잘라 둔 new_images 크롭이 아니라, 실제 카메라 화면처럼 전체 프레임에서 시작한다.
test 짝(P56: s5, s6)의 영상만 사용하며, new_images 에 프레임 라벨이 있는 (프레임, 좌/우) 만 채점한다.
최종 평가 단계에서만 실행 (모델 선정에 사용하지 않음).

    python src/evaluation/video_e2e_v2.py --model models/v2/final_model_v2.pt --out models/v2/final_eval/e2e
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R  # noqa: E402
from predict_v2 import PredictorV2  # noqa: E402
from train_v2 import ALL_CLASSES, metrics_v2  # noqa: E402

VIDEO_DIR = os.path.join(ROOT, "sj-data", "sj-image", "Dataset_cheating")


def main():
    import cv2
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    os.makedirs(R(a.out), exist_ok=True)
    rows = [r for r in csv.DictReader(open(R(os.path.join(ROOT, "sj-data", "new_splits.csv")))) if r["split"] == a.split]
    want = collections.defaultdict(dict)  # video -> frame -> {side: label}
    for r in rows:
        want[r["video"]].setdefault(int(r["frame"]), {})[r["side"]] = r["label"]
    pred = PredictorV2(a.model)
    ys, ps, recs = [], [], []
    miss = 0
    for v, frames in sorted(want.items()):
        cap = cv2.VideoCapture(R(os.path.join(VIDEO_DIR, v + ".MOV")))
        for f in sorted(frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, fr = cap.read()
            if not ok:
                miss += len(frames[f])
                continue
            im = Image.fromarray(fr[..., ::-1].copy())
            W = im.size[0]
            boxes = pred.person_boxes(im)
            # 가장 큰 2명을 좌/우로 배정 (영상은 두 응시자가 나란히 앉은 구도)
            boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)[:2]
            boxes = sorted(boxes, key=lambda b: (b[0] + b[2]) / 2)
            side_box = {}
            if len(boxes) == 2:
                side_box = {"L": boxes[0], "R": boxes[1]}
            elif len(boxes) == 1:
                side_box = {"L" if (boxes[0][0] + boxes[0][2]) / 2 < W / 2 else "R": boxes[0]}
            for side, lab in frames[f].items():
                if side not in side_box:
                    miss += 1
                    recs.append(dict(video=v, frame=f, side=side, label=lab, pred="(no person)"))
                    continue
                p = pred._probs_from(im, side_box[side])
                ys.append(ALL_CLASSES.index(lab))
                ps.append(p)
                recs.append(dict(video=v, frame=f, side=side, label=lab, pred=ALL_CLASSES[int(np.argmax(p))],
                                 conf=round(float(np.max(p)), 3)))
        cap.release()
    m = metrics_v2(np.array(ys), np.array(ps))
    m["not_detected"] = miss
    m["n_labeled"] = len(recs)
    with open(R(os.path.join(a.out, "e2e_metrics.json")), "w") as fp:
        json.dump(m, fp, ensure_ascii=False, indent=1)
    with open(R(os.path.join(a.out, "e2e_predictions.csv")), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["video", "frame", "side", "label", "pred", "conf"], restval="")
        w.writeheader()
        w.writerows(recs)
    print(f"e2e {a.split}: n={len(ys)} not_detected={miss} acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
          f"FPR={m['fpr_normal_as_warning']:.3f} FNR={m['fnr_warning_as_normal']:.3f}")


if __name__ == "__main__":
    main()

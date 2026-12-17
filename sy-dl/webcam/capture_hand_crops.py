"""녹화 영상의 보이는 손을 프레임별로 저장하고 라벨용 목록을 만든다."""

import argparse
import csv
from math import atan2, degrees, isfinite
from pathlib import Path
import sys
from tempfile import mkdtemp

import cv2
import numpy as np

from camera_recorder import OUTPUTS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sy-model"))

from wrist_motion import BodyPose, PeopleTracker
from writing_hands import HAND_POINTS, HAND_STARTS, KEYPOINT_CONFIDENCE, hand_crop
from writing_live_fusion import POSE_FILES


DEFAULT_OUTPUT = ROOT / "sy-model" / "sy-data" / "images" / "hand_crops"
FIELDS = ("image", "label", "source_video", "frame_index", "time_sec",
          "person_id", "hand", "visible_keypoints", "palm_angle_deg")


def capture_hands(video, output_root, pose):
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not isfinite(fps) or fps <= 0:
            raise ValueError(f"프레임을 읽을 수 없는 영상입니다: {video}")
        output_root.mkdir(parents=True, exist_ok=True)
        output_dir = output_root / video.stem
        try:
            output_dir.mkdir()
        except FileExistsError:
            output_dir = Path(mkdtemp(prefix=f"{video.stem}_", dir=output_root))
        images = output_dir / "images"
        images.mkdir()
        print(f"저장 폴더: {output_dir.resolve()}", flush=True)
        tracker = PeopleTracker()
        frame_index = crop_count = 0

        with (output_dir / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                at = frame_index / fps
                boxes = pose.boxes(frame)
                ids = tracker.track_boxes(boxes, at)
                if len(boxes):
                    people, scores = pose.joints(frame, boxes)
                    for ident, points, confidence in zip(ids, people, scores):
                        for name, start in zip(("left", "right"), HAND_STARTS):
                            hand = points[start:start + HAND_POINTS]
                            visible = confidence[start:start + HAND_POINTS]
                            crop = hand_crop(frame, hand, visible)
                            if crop is None:
                                continue
                            file = f"{frame_index:06d}_{ident:02d}_{name}.jpg"
                            encoded, contents = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                            if not encoded:
                                raise OSError(f"손 이미지로 저장할 수 없습니다: {file}")
                            contents.tofile(images / file)
                            valid = (visible >= KEYPOINT_CONFIDENCE) & np.isfinite(hand).all(axis=1)
                            angle = ""
                            if valid[[0, 9]].all():
                                dx, dy = hand[9] - hand[0]
                                angle = f"{degrees(atan2(float(dy), float(dx))):.2f}"
                            writer.writerow((f"images/{file}", "", video.name, frame_index, f"{at:.6f}",
                                             ident, name, int(valid.sum()), angle))
                            crop_count += 1
                frame_index += 1
                if frame_index % 300 == 0:
                    stream.flush()
                    print(f"{frame_index}프레임 처리, 손 이미지 {crop_count}장", flush=True)

        print(f"완료: 영상 {frame_index}프레임, 손 이미지 {crop_count}장", flush=True)
        return output_dir
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="입력 영상 (기본: webcam/outputs의 최신 완료 MP4)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="영상별 손 이미지 폴더의 상위 경로")
    args = parser.parse_args()
    latest = max((path for path in OUTPUTS.glob("*.mp4") if not path.name.endswith(".partial.mp4")),
                 key=lambda path: path.stat().st_mtime_ns, default=None)
    video = args.video or latest
    if video is None or not video.is_file():
        parser.error("저장된 녹화 영상을 찾을 수 없습니다.")
    try:
        cv2.setNumThreads(1)
        capture_hands(video, args.output_dir, BodyPose(pose_filename=POSE_FILES[1]))
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f"손 이미지 추출 실패: {exc}\n")


if __name__ == "__main__":
    main()

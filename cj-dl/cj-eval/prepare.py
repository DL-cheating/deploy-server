"""
새 영상 전처리를 한 번에 (오래 걸리는 계산을 미리 해 두기)

  answers/ 에 머리말(# 영상: ...)을 쓴 답지만 넣어 두면 (답지 내용은 비어 있어도 됨):
    1) 자세 인식(YOLO-pose) + 자리 번호 → cache/<이름>_*.pkl, 자리 번호 사진 cache/seats/<이름>_*.jpg
    2) 손가락 검색(MediaPipe) → cache/<이름>_*_fingers.pkl
  사진을 보고 누가 몇 번 자리(D01..)인지 확인해서 답지의 자리 칸·'# 사람:' 줄을 채우면 됨

    python cj-eval/prepare.py              # 캐시 없는 영상만 (학습·시험 모두)
    python cj-eval/prepare.py --only 4인    # 이름에 '4인'이 들어간 영상만

  5분·30fps 영상 1개 ≈ 자세 10분 + 손가락 5~10분 (CPU). 녹화 중에는 돌리지 말 것 (녹화 프레임이 떨어짐)
  다 끝나면: run_eval.py (채점) → train_ear_verifier.py / train_tilt_cnn.py (학습·비교)
"""
import argparse
import sys
import time
from pathlib import Path

import run_eval as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="이름에 이 글자가 들어간 영상만")
    args = ap.parse_args()
    items = [(v, "학습") for v in R.VIDEOS] + [(v, "시험") for v in R.TEST_VIDEOS] + [(v, "정상") for v in R.NORMAL_VIDEOS]
    for (name, video, ans, feats, stride), use in items:
        if args.only not in name:
            continue
        if not Path(video).exists():
            print(f"[건너뜀] {name}: 영상 없음 ({video})")
            continue
        t0 = time.time()
        print(f"\n=== {name} ({use}, {', '.join(feats)}, {stride}프레임마다) ===", flush=True)
        R.pose_cache(name, video, stride)
        data = R.load_data(name, video, stride, ans)       # 머리말에 '# 시작:' 이 있으면 그 이후로 자리 다시 매김
        seated = {r[0] for _, _, rows in data["frames"] for r in rows if r[0] is not None}
        print(f"  자리 {len(seated)}개: {', '.join(sorted(seated))}")
        photos = sorted((R.EVAL / "cache" / "seats").glob(f"{name}_*.jpg"))
        if photos:
            print(f"  자리 번호 사진: {photos[-1]}")
        if "ear" in feats:
            R.run_ear(name, video, data)          # 손가락 검색 결과를 캐시에 저장
        print(f"  완료 ({time.time() - t0:.0f}초)", flush=True)
    print("\n다음: 답지 확인 → python cj-eval/run_eval.py")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

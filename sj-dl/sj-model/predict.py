"""최종 모델(final_v4) 추론 실행 진입점. 사진 속 사람을 모두 찾아 한 명씩 행동을 분류한다.

    ../.venv/bin/python predict.py 사진.jpg [폴더 ...]
    ../.venv/bin/python predict.py 크롭.jpg --no-detect      # 이미 한 사람만 잘라 둔 이미지

출력은 '관찰된 행동' 이며 부정행위 확정이 아니다. 성능 한계는 README.md 참고.
"""
import argparse
import contextlib
import json
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import project_paths  # noqa: E402,F401  (src/ 아래 모듈을 불러올 수 있게 한다)
from common_v3 import ALL_CLASSES, Engine, PersonDetector, decide  # noqa: E402

CONFIG = os.path.join(HERE, "weights", "final", "final_model.json")


class FinalPredictor:
    def __init__(self, config=CONFIG, detect=True):
        with open(config, encoding="utf-8") as fp:
            self.spec = json.load(fp)
        self.engine = Engine(self.spec)
        with contextlib.redirect_stdout(sys.stderr):     # 첫 실행의 검출기 다운로드 문구가 JSON 출력에 섞이지 않게 한다
            self.detector = PersonDetector() if detect else None

    def predict(self, image):
        im = (Image.open(image) if isinstance(image, (str, os.PathLike)) else image).convert("RGB")
        boxes = self.detector.boxes(im) if self.detector else [None]
        if not boxes:
            return []
        out = []
        for b, p in zip(boxes, self.engine.probs_batch([(im, b) for b in boxes])):
            k = int(decide(p, self.spec["mode"], self.spec["normal_bias"]))
            out.append(dict(box=list(b[:4]) if b else None, label=ALL_CLASSES[k], is_warning=int(k != 0), confidence=round(float(p[k]), 4),
                            probabilities={c: round(float(x), 4) for c, x in zip(ALL_CLASSES, p)}))
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--no-detect", action="store_true")
    a = ap.parse_args()
    files = []
    for x in a.inputs:
        files += [os.path.join(x, f) for f in sorted(os.listdir(x)) if f.lower().endswith((".jpg", ".jpeg", ".png"))] if os.path.isdir(x) else [x]
    model = FinalPredictor(detect=not a.no_detect)
    print(json.dumps({f: model.predict(f) for f in files}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

"""모델 학습 실행 진입점. 실제 학습 코드는 src/training/ 에 있다.

    ../.venv/bin/python train.py --exp <새 실험 이름> --model <timm 이름> --init-from <체크포인트> ...    # train_v3 (기본)
    ../.venv/bin/python train.py --version v1 --help      # v1 = Stage 1~5, v2 = N 실험, v3 = E 실험

최종 모델(final_v4)의 전체 학습 순서는 scripts/reproduce/train_final.sh 에 있다.
이미 있는 실험 이름은 덮어쓰지 않도록 막는다.
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from project_paths import ROOT, R  # noqa: E402

LOGICAL = dict(v1="models/{}", v2="models/v2/{}", v3="models/v3/{}")


def main():
    argv, version = sys.argv[1:], "v3"
    if "--version" in argv:
        i = argv.index("--version")
        version = argv[i + 1]
        del argv[i:i + 2]
    if version not in LOGICAL:
        sys.exit("--version 은 v1, v2, v3 중 하나")
    if "--exp" in argv and "--evaluate" not in argv:
        exp = argv[argv.index("--exp") + 1]
        if os.path.exists(R(LOGICAL[version].format(exp) + "/best.pt")):
            sys.exit(f"이미 있는 실험입니다: {exp} (다른 --exp 이름을 쓰세요)")
    os.chdir(ROOT)
    script = os.path.join(ROOT, "src", "training", f"train_{version}.py")
    sys.argv = [script] + argv
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":      # DataLoader 작업 프로세스가 이 파일을 다시 불러와도 학습이 중복 실행되지 않는다
    main()

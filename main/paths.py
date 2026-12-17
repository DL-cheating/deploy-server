"""팀원별 원본 폴더 위치. 코드를 복사하지 않고 경로만 연결한다 (원본을 고치면 통합에도 바로 반영).

새 팀원을 합칠 때: 아래에 폴더를 추가하고 adapters/ 에 어댑터 하나를 만든다.
"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]      # 03. 딥러닝프로젝트(...) 폴더
MAIN = PROJECT / "main"
OUTPUTS = MAIN / "outputs"

CJ = PROJECT / "cj-dl"
CJ_EVAL = CJ / "cj-eval"          # run_eval.py 가 cj-seat·cj-inclination·cj-ear 경로를 스스로 추가함

SY = PROJECT / "sy-dl"
SY_MODEL = SY / "sy-model"
SY_WEBCAM = SY / "webcam"

JH = PROJECT / "jh-dl"
JH_MODEL = JH / "jh-model"     # jh_exam_monitor.py 가 자기 폴더를 sys.path 에 추가함 (jh_rules 패키지)

SJ = PROJECT / "sj-dl"
SJ_SRC = SJ / "sj-model" / "src"   # project_paths.py 가 src/ 아래 폴더를 sys.path 에 추가함


def add_paths():
    """모듈 이름이 겹치는 것은 predict.py 하나뿐 (통합에서는 안 씀)"""
    for p in (SY_WEBCAM, SY_MODEL, CJ_EVAL):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

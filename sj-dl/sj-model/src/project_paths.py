"""프로젝트 경로 관리.

실험 기록(metrics.json, 분할 · 인덱스 CSV, models.json 등)에는 폴더 정리(2026-12-16) 이전의 경로가 적혀 있다.
기록은 고치지 않고, 파일을 읽고 쓰는 순간에 R() 로 현재 위치를 찾는다. 코드 안의 경로 문자열도 옛 이름(논리 경로)을 그대로 쓴다.

    from project_paths import ROOT, R, rglob, rlistdir
    open(R("models/v3/E02b_c_384/metrics.json"))     # → experiments/v3/E02b_c_384/metrics.json
    R("sj-data/new_images/note/x.png")               # → sj-data/images/note/x.png

이 모듈을 불러오면 src/ 아래 폴더가 모두 import 경로에 들어간다.
파일 하나하나의 옛 위치 · 새 위치 · SHA-256 은 docs/PATH_MAP.csv 에 있다.
"""
import csv
import fnmatch
import functools
import os
import re
import sys
import unicodedata

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)            # sj-model/
PROJECT = os.path.dirname(ROOT)        # sj-dl_v0/
PATH_MAP = os.path.join(ROOT, "docs", "PATH_MAP.csv")
for _d in ("inference", "evaluation", "training", "preprocessing", "common"):
    _p = os.path.join(SRC, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

V4 = r"E(?:0[89]|1\d)b?_"              # E08 ~ E12: 학습 데이터 확장 실험 → v4
T1 = r"(?:t1(?:v\d+)?|ext2_raw|ext)"
EVR = r"evr\w+"
UNUSED_CACHE = r"(?:evr34h1|evr2v4)"   # 인덱스가 없는 중간 크롭
D, L, P, I = "sj-data", "sj-data/labels", "sj-data/processed", "sj-data/independent_eval"
OLD_EVAL = r"\.\./sj-data/독립평가셋"

# (옛 경로 정규식, 새 경로). 위에서부터 처음 맞는 규칙 하나만 적용한다. sj-model/ 기준.
RULES = [(re.compile(a + r"$"), b) for a, b in [
    # ---- 프로젝트 밖에 있던 추출 결과 (~/Desktop/sj-data/output)
    (r".*/sj-data/output/crops(/.*)?", P + r"/person_crops/seq\1"),
    (r".*/sj-data/output/labels(/.*)?", L + r"/annotations/frame_labeling\1"),
    # ---- 평가 영상 폴더
    (OLD_EVAL + r"/(\d라운드\.mp4)", I + r"/videos/\1"),
    (OLD_EVAL + r"/(부정행위 영상.*\.mov)", D + r"/raw/self_recorded/\1"),
    (OLD_EVAL + r"/(segments_v\d.*\.csv)", L + r"/segments/independent_eval/\1"),
    (OLD_EVAL + r"/(Independent Evaluation Set\.py)", r"src/preprocessing/independent_eval/\1"),
    (OLD_EVAL + r"(/.*)?", r"archive/unused/독립평가셋\1"),
    # ---- 이미지
    (r"sj-data/new_images(/.*)?", D + r"/images\1"),
    (r"sj-data/images/reach_out(/.*)?", r"archive/unused/reach_out\1"),
    # ---- 원본
    (r"sj-data/sj-image/Dataset_cheating(/.*)?", D + r"/raw/classroom\1"),
    (r"sj-data/sj-image(/.*)?", D + r"/raw/internet\1"),
    (r"sj-data/추가 촬영본(/.*)?", D + r"/raw/self_recorded/추가 촬영본\1"),
    (r"sj-data/((?:CheatingDetection|Exam Normal Behavior|student cheating)\.v\di\.yolov8[^/]*(?:/.*)?)", D + r"/raw/external/\1"),
    # ---- 크롭 캐시
    (r"sj-data/v3_cache/(" + EVR + r"_index\.csv)", I + r"/annotations/\1"),
    (r"sj-data/v3_cache/(\w+_index\.csv)", D + r"/splits/stage3/\1"),
    (r"sj-data/v3_cache/(" + UNUSED_CACHE + r"(?:/.*)?)", r"archive/unused/v3_cache/\1"),
    (r"sj-data/v3_cache/(" + EVR + r"(?:/.*)?)", I + r"/images/\1"),
    (r"sj-data/v3_cache(/.*)?", P + r"/person_crops\1"),
    (r"sj-data/video_frames(/.*)?", P + r"/person_crops/video_frames\1"),
    (r"sj-data/person_boxes\.csv", P + r"/cache/person_boxes.csv"),
    (r"sj-data/t1_train/(det_.*\.json)", P + r"/cache/t1_train/\1"),
    # ---- 5인 교실 영상 (e01~e05)
    (r"sj-data/independent_eval/crops(/.*)?", P + r"/person_crops/independent_eval\1"),
    (r"sj-data/independent_eval/frames(/.*)?", P + r"/frames/independent_eval\1"),
    (r"sj-data/independent_eval/review(/.*)?", L + r"/reviews/independent_eval\1"),
    (r"sj-data/independent_eval/segments\.csv", L + r"/segments/independent_eval/segments.csv"),
    (r"sj-data/independent_eval/((?:labels|excluded|students)\.csv|summary\.json)", L + r"/annotations/independent_eval/\1"),
    # ---- 라벨 · 분할
    (r"sj-data/t1_train(/.*)?", L + r"/segments/t1_train\1"),
    (r"sj-data/(eval_r2|eval_r34)(/.*)?", I + r"/annotations/\1\2"),
    (r"sj-data/(ext2|new_review)(/.*)?", L + r"/reviews/\1\2"),
    (r"sj-data/(splits\.csv|video_manifest\.csv|data_report\.json)", D + r"/splits/stage1/\1"),
    (r"sj-data/(new_splits\.csv|new_data_report\.json)", D + r"/splits/stage2/\1"),
    (r"shoot_plan(/.*)?", L + r"/annotations/shoot_plan\1"),
    # ---- 가중치 (.pt)
    (r"models/final_model\.pt", r"weights/stages/s5_convnext_t/best.pt"),             # 바이트까지 같은 파일
    (r"models/v3/E09_v_384_t1/best_state\.pt", r"archive/unused/E09_v_384_t1/best_state.pt"),   # 미완성 학습
    (r"models/((?:s[1-5]_|REPRO_)[^/]+/[^/]+\.pt)", r"weights/stages/\1"),
    (r"models/v3/(" + V4 + r"[^/]+/[^/]+\.pt)", r"weights/v4/\1"),
    (r"models/(.*\.pt)", r"weights/\1"),
    (r"weights/((?:stages|v2|v3|v4)/[^/]+/.*(?<!\.pt))", r"experiments/\1"),   # 가중치 폴더에는 .pt 만 둔다
    # ---- 실험 기록
    (r"models/v3/PROTOCOL\.md", r"experiments/PROTOCOL.md"),
    (r"notes\.md", r"experiments/notes.md"),
    (r"models/v3/(SELECTION_v4\.json|" + V4 + r".*|(?:t1|evr)\w*_eval(?:/.*)?)", r"experiments/v4/\1"),
    (r"models/v3/(logs/" + V4 + r".*|runs/run_p[4-8].*)", r"experiments/v4/\1"),
    (r"models/(v2|v3|v4|stages)(/.*)?", r"experiments/\1\2"),
    (r"models/((?:s[1-5]_|REPRO_).*|experiments\.csv|classes\.json|stage5_comparison\.json)", r"experiments/stages/\1"),
    # ---- 보고서
    (r"reports/(data_specification\.html)", r"reports/data/\1"),
    (r"reports/(make_\w+\.py)", r"src/evaluation/\1"),
    (r"reports/([^/]+\.(?:html|json))", r"reports/performance/\1"),
    # ---- 웹캠 앱과 병합용 백엔드가 함께 쓰는 모델 목록
    (r"\.\./webcam/models\.json", r"src/inference/models.json"),
]]
TOPS = ("sj-data", "models", "weights", "notes.md", "reports", "shoot_plan", "experiments", "src", "archive", "docs")


def _logical(p):
    """문자열 경로 → sj-model/ 기준 경로. 프로젝트와 무관한 경로면 None."""
    p = unicodedata.normalize("NFC", os.fspath(p))
    if os.path.isabs(p):
        n = os.path.normpath(p)
        if n == ROOT or n.startswith(ROOT + os.sep):
            return os.path.relpath(n, ROOT)
        if n.startswith(PROJECT + os.sep):
            return "../" + os.path.relpath(n, PROJECT)
        return n if "/sj-data/output/" in n + "/" else None
    n = os.path.normpath(p)
    return n if n.split("/")[0] in TOPS or n.startswith(("../sj-data", "../webcam")) else None


def rule(n):
    """옛 경로(sj-model/ 기준) → 새 경로(sj-model/ 기준). 규칙이 없으면 그대로."""
    for a, b in RULES:
        m = a.match(n)
        if m:
            return m.expand(b)
    return n


def R(p):
    """옛 경로 또는 새 경로 → 실제 절대 경로. 프로젝트와 무관한 값(카메라 번호, 버퍼, 외부 파일)은 그대로 돌려준다."""
    if not isinstance(p, (str, os.PathLike)):
        return p
    n = _logical(p)
    if n is None:
        return p
    q = os.path.normpath(os.path.join(ROOT, rule(n)))
    if not os.path.exists(q):
        x = re.match(re.escape(os.path.join(ROOT, D, "images")) + r"/(\w+/[^/]+)$", q)
        if x:   # 분할에서 제외된 이미지
            e = os.path.join(ROOT, L, "reviews", "excluded_images", x.group(1))
            if os.path.exists(e):
                return e
    return q


@functools.lru_cache(1)
def _old_files():
    """정리 이전의 파일 목록 (sj-model/ 기준 옛 경로)."""
    with open(PATH_MAP, encoding="utf-8") as fp:
        return [unicodedata.normalize("NFC", r["old_path"])[len("sj-model/"):] for r in csv.DictReader(fp)
                if r["old_path"].startswith("sj-model/")]


def rglob(pattern):
    """옛 경로 기준 glob.glob. images/ 처럼 여러 출처를 합친 폴더도 정리 이전과 같은 목록을 돌려준다."""
    n = _logical(pattern)
    k = n.split("/")
    return [f for f in _old_files() if f.count("/") == len(k) - 1 and all(fnmatch.fnmatchcase(a, b.replace("[", "[[]")) for a, b in zip(f.split("/"), k))]


def rlistdir(d):
    """옛 경로 기준 os.listdir. 데이터 폴더는 정리 이전 목록, 실험 폴더는 이후에 추가한 실험까지 포함한다."""
    n = _logical(d)
    if n is None:
        return os.listdir(d)
    s = n.rstrip("/") + "/"
    out = {f[len(s):].split("/")[0] for f in _old_files() if f.startswith(s)}
    if not n.startswith(D + "/") or not out:
        more = [R(n)] + ([os.path.join(ROOT, "experiments", "v4")] if n == "models/v3" else [])
        for m in more:
            if os.path.isdir(m):
                out |= set(os.listdir(m))
    return sorted(out)

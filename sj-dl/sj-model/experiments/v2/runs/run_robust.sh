#!/bin/bash
# 견고성 (평가만): 최종 모델(N16 가중치)과 비교용 N13 에 합성 변형을 test_new/test_old 에 적용.
# 변형은 사람 크롭 이후의 이미지에 적용 (train_v2.DS2). far 는 크롭 안에서 사람이 작아지는 경우, lowres 는 먼 거리/저해상도 카메라 근사.
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
P=lowres0.5,lowres0.25,bright0.6,bright1.4,contrast0.6,far0.6,occl0.2,blur,jpeg30
$PY train_v2.py --evaluate models/v2/final_model_v2.pt --on test_new,test_old --perturb $P --out-dir models/v2/final_eval/robustness_final 2>&1 | grep --line-buffered -v -i warning
$PY train_v2.py --evaluate models/v2/N13_convnext_oldnew_crop224_r4/best.pt --on test_new,test_old --perturb $P --out-dir models/v2/final_eval/robustness_N13 2>&1 | grep --line-buffered -v -i warning
echo DONE

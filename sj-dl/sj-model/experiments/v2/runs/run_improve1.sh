#!/bin/bash
# 개선 1단계 (신규 데이터만, 빠른 선별): N01 오류 분석 결과 phone_use·note(작은 물체)가 전부 normal 로 예측됨
# → 가설: 넓은 구도 + 224px 에서 물체가 너무 작음. 사람 크롭(프레이밍) × 입력 해상도 효과를 분리해서 확인.
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
C=convnext_tiny.fb_in22k_ft_in1k
V=vit_small_patch16_224.augreg_in21k_ft_in1k
L=models/v2/logs
run() { exp=$1; shift; $PY train_v2.py --exp $exp "$@" 2>&1 | grep --line-buffered -v -i warning | tee $L/$exp.log; }
run N07_convnext_new_crop224 --model $C --lr 1e-4 --data new --crop person
run N08_convnext_new_384     --model $C --lr 1e-4 --data new --img 384
run N09_convnext_new_crop384 --model $C --lr 1e-4 --data new --crop person --img 384
run N10_vit_new_crop224      --model $V --lr 5e-5 --data new --crop person
run N11_vit_new_crop384      --model $V --lr 5e-5 --data new --crop person --img 384

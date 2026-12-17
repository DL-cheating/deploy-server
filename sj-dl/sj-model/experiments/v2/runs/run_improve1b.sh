#!/bin/bash
# 개선 1단계 재실행: 384px 는 bs32 에서 통합 메모리(16GB) 초과 -> 스왑으로 10배 느려져 중단.
# 384px 실험은 bs 16 x 기울기 누적 2 (실효 배치 32, 같은 스케줄)로 실행.
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
C=convnext_tiny.fb_in22k_ft_in1k
V=vit_small_patch16_224.augreg_in21k_ft_in1k
L=models/v2/logs
run() { exp=$1; shift; $PY train_v2.py --exp $exp "$@" 2>&1 | grep --line-buffered -v -i warning | tee $L/$exp.log; }
run N08_convnext_new_384     --model $C --lr 1e-4 --data new --img 384 --bs 16 --accum 2
run N09_convnext_new_crop384 --model $C --lr 1e-4 --data new --crop person --img 384 --bs 16 --accum 2
run N10_vit_new_crop224      --model $V --lr 5e-5 --data new --crop person
run N11_vit_new_crop384      --model $V --lr 5e-5 --data new --crop person --img 384 --bs 16 --accum 2

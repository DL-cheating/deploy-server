#!/bin/bash
# N09 이후: N10 만 실행. N11(ViT-S 384px)은 사용자와 협의해 모델 확정 후 성능 향상 단계로 연기 (2026-12-11 13:35).
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
V=vit_small_patch16_224.augreg_in21k_ft_in1k
L=models/v2/logs
run() { exp=$1; shift; $PY train_v2.py --exp $exp "$@" 2>&1 | grep --line-buffered -v -i warning | tee $L/$exp.log; }
run N10_vit_new_crop224 --model $V --lr 5e-5 --data new --crop person

#!/bin/bash
# 개선 3단계 (ConvNeXt-T, 기존+신규, 사람 크롭, 신규 x4 = N13 조건 기준)
# N13 분석: train loss 0.01 (학습 인물 과적합), val_new 정상 오탐률이 epoch 마다 0~64% 로 흔들림, 정상->note 오탐 11장.
# N15: 정규화 + 안정화 묶음 (label smoothing 0.1, stochastic depth 0.1, 가중치 EMA 0.998)
# N16: 기존 Stage 5 가중치(models/s5_convnext_t)에서 Fine-tuning — 명세상 별도 실험 (그 외 설정 N13 과 동일)
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
C=convnext_tiny.fb_in22k_ft_in1k
L=models/v2/logs
run() { exp=$1; shift; $PY train_v2.py --exp $exp "$@" 2>&1 | grep --line-buffered -v -i warning | tee $L/$exp.log; }
run N15_convnext_oldnew_crop224_r4_reg --model $C --lr 1e-4 --data old+new --crop person --new-repeat 4 --ls 0.1 --drop-path 0.1 --ema 0.998
run N16_convnext_ft_s5_crop224_r4      --model $C --lr 1e-4 --data old+new --crop person --new-repeat 4 --init-from models/s5_convnext_t/best.pt

#!/bin/bash
# 개선 4단계 (ViT-S): N14(크롭, 신규 x4)는 best epoch 2 이후 val_new 정상의 95% 를 경고로 판단하며 붕괴 (학습 인물 과적합).
# N17: N15 와 같은 정규화·안정화 묶음 (ls 0.1, stochastic depth 0.1, EMA 0.998) — c./v. 동일 조건 비교·앙상블용
# N18: 기존 Stage 5 가중치(models/s5_vit_s)에서 Fine-tuning (별도 실험, 그 외 N14 와 동일)
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
V=vit_small_patch16_224.augreg_in21k_ft_in1k
L=models/v2/logs
run() { exp=$1; shift; $PY train_v2.py --exp $exp "$@" 2>&1 | grep --line-buffered -v -i warning | tee $L/$exp.log; }
run N17_vit_oldnew_crop224_r4_reg --model $V --lr 5e-5 --data old+new --crop person --new-repeat 4 --ls 0.1 --drop-path 0.1 --ema 0.998
run N18_vit_ft_s5_crop224_r4      --model $V --lr 5e-5 --data old+new --crop person --new-repeat 4 --init-from models/s5_vit_s/best.pt

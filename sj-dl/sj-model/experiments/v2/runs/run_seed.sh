#!/bin/bash
# seed 반복 (분산 확인용, 선정에는 쓰지 않음): 최종 후보 N16(c.)·N18(v.)와 seed 만 다르고 나머지 설정 동일.
# val_new 가 2명·117장이라 epoch 간 흔들림이 커서, seed 42 결과가 우연인지 확인한다.
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
C=convnext_tiny.fb_in22k_ft_in1k
V=vit_small_patch16_224.augreg_in21k_ft_in1k
L=models/v2/logs
run() { exp=$1; shift; $PY train_v2.py --exp $exp "$@" 2>&1 | grep --line-buffered -v -i warning | tee $L/$exp.log; }
run N20_convnext_ft_s5_crop224_r4_seed7 --model $C --lr 1e-4 --data old+new --crop person --new-repeat 4 --init-from models/s5_convnext_t/best.pt --seed 7
run N21_vit_ft_s5_crop224_r4_seed7      --model $V --lr 5e-5 --data old+new --crop person --new-repeat 4 --init-from models/s5_vit_s/best.pt --seed 7

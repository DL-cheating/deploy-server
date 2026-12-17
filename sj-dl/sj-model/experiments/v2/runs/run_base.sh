#!/bin/bash
# EXP_01~05 기본 실험 (기존 학습 설정 유지: 224 letterbox, strong aug, CE, AdamW wd0.05, cosine+1ep warmup, 12 epoch, bs32,
# lr 1e-4 (ViT 5e-5), head lr x10, seed 42, ImageNet 사전학습 초기화 = 기존 모델과 동일한 초기화)
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
C=convnext_tiny.fb_in22k_ft_in1k
V=vit_small_patch16_224.augreg_in21k_ft_in1k
L=models/v2/logs
run() { exp=$1; shift; $PY train_v2.py --exp $exp "$@" 2>&1 | grep -v -i warning | tee $L/$exp.log; }
run N01_convnext_new    --model $C --lr 1e-4 --data new
run N02_vit_new         --model $V --lr 5e-5 --data new
run N04_convnext_oldnew --model $C --lr 1e-4 --data old+new
run N05_vit_oldnew      --model $V --lr 5e-5 --data old+new

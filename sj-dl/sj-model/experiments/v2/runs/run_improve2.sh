#!/bin/bash
# 개선 2단계 (기존+신규): 신규만 학습은 인물 4명·소수 클래스 20~30장이라 새 인물 일반화 한계(N01/N07).
# 기존 데이터의 행동 다양성 + 신규 도메인 결합에 프레이밍 표준화(사람 크롭, 기존·신규 모두 같은 규칙) 적용.
# N12: 크롭 단독 효과 / N13: + 신규 이미지 4배 반복(train 의 11.7% -> 34.6%) / N14: ViT 동일 조건
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
C=convnext_tiny.fb_in22k_ft_in1k
V=vit_small_patch16_224.augreg_in21k_ft_in1k
L=models/v2/logs
run() { exp=$1; shift; $PY train_v2.py --exp $exp "$@" 2>&1 | grep --line-buffered -v -i warning | tee $L/$exp.log; }
run N12_convnext_oldnew_crop224    --model $C --lr 1e-4 --data old+new --crop person
run N13_convnext_oldnew_crop224_r4 --model $C --lr 1e-4 --data old+new --crop person --new-repeat 4
run N14_vit_oldnew_crop224_r4      --model $V --lr 5e-5 --data old+new --crop person --new-repeat 4

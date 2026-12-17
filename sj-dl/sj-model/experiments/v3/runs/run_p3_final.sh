#!/bin/bash
# 3단계: 인정된 변형 조합 최종 학습 (EXP 04). 12 epoch.
source "$(dirname "$0")/_common.sh"
runc E04_c_384_e12      --img 384 --bs 16 --accum 2 --workers 3 --epochs 12
runv E04_v_dual384_e12  --view dual --img 384 --bs 8 --accum 4 --workers 3 --epochs 12

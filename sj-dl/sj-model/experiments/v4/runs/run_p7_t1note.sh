#!/bin/bash
# 7단계 (E11): 기존 쪽지 학습 데이터를 빼고 T1 r1(사용자 정답 라벨, t1v3)의 쪽지로 교체. r2 · r3 는 참고 평가.
source "$(dirname "$0")/_common.sh"
R="--img 384 --bs 16 --accum 2 --workers 3"
T="--t1-index t1v3 --t1-train r0b,r1,r6 --t1-val r2,r3 --drop-train-labels note"
runc E11_c_384_t1note $R $T
runv E11_v_384_t1note $R $T

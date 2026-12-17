#!/bin/bash
# 5단계 재실행 (E09b): T1 라벨을 사용자 정답으로 고친 t1v2 인덱스로 학습. r3 는 학습에서 빼고 참고 평가.
source "$(dirname "$0")/_common.sh"
R="--img 384 --bs 16 --accum 2 --workers 3"
T="--t1-index t1v2 --t1-train r0b,r1,r2,r6 --t1-val r3"
runc E09b_c_384_t1v2 $R $T
runv E09b_v_384_t1v2 $R $T

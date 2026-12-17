#!/bin/bash
# 5단계 (E09): T1 추가 촬영본을 학습에 추가. r3 는 학습에서 빼고 참고 평가.
source "$(dirname "$0")/_common.sh"
R="--img 384 --bs 16 --accum 2 --workers 3"
runc E09_c_384_t1 $R --t1-train r0b,r1,r2,r6 --t1-val r3
runv E09_v_384_t1 $R --t1-train r0b,r1,r2,r6 --t1-val r3

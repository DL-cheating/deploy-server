#!/bin/bash
# 6단계 (E10): 검수한 외부 데이터(ext2)를 E02b 조건에 추가. T1 은 학습에 넣지 않고 평가에만 사용.
source "$(dirname "$0")/_common.sh"
R="--img 384 --bs 16 --accum 2 --workers 3"
runc E10_c_384_ext2 $R --more-index ext2
runv E10_v_384_ext2 $R --more-index ext2

#!/bin/bash
# 4단계 (E08): 기존 독립 평가셋을 학습에 추가. lo4 = e04 제외(참고 측정), all = 5명 모두.
source "$(dirname "$0")/_common.sh"
R="--img 384 --bs 16 --accum 2 --workers 3"
runv E08_v_384_lo4 $R --indep-train e01,e02,e03,e05 --indep-val e04
runc E08_c_384_lo4 $R --indep-train e01,e02,e03,e05 --indep-val e04
runv E08_v_384_all $R --indep-train e01,e02,e03,e04,e05
runc E08_c_384_all $R --indep-train e01,e02,e03,e04,e05

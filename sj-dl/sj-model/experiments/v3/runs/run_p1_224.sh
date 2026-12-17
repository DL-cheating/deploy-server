#!/bin/bash
# 1단계: 224px 에서 한 번에 한 변수만 변경 (EXP 01 크롭, EXP 03 불균형). 기준선은 seed 2개로 흔들림 폭 확인.
source "$(dirname "$0")/_common.sh"
runc E00_c_base_s42
runc E01b_c_upper   --view upper
runc E01c_c_hands   --view hands
runc E03b_c_cw      --balance weight
runc E03c_c_sampler --balance sampler
runc E03d_c_focal   --loss focal
runc E00_c_base_s7  --seed 7
runc E01d_c_dual    --view dual --bs 16 --accum 2
runv E00_v_base_s42
runv E00_v_base_s7  --seed 7
runv E01b_v_upper   --view upper
runv E01c_v_hands   --view hands
runv E01d_v_dual    --view dual --bs 16 --accum 2
runv E03b_v_cw      --balance weight
runv E03c_v_sampler --balance sampler
runv E03d_v_focal   --loss focal

#!/bin/bash
# 2단계: 입력 해상도 (EXP 02). 384/448 = 원본 해상도를 살린 크롭, 384up = 224 수준으로 줄였다가 확대(단순 확대 대조).
source "$(dirname "$0")/_common.sh"
runv E02b_v_384    --img 384 --bs 16 --accum 2 --workers 3
runv E02x_v_384up  --img 384 --upscale-from 224 --bs 16 --accum 2 --workers 3
runc E02b_c_384    --img 384 --bs 16 --accum 2 --workers 3
runc E02x_c_384up  --img 384 --upscale-from 224 --bs 16 --accum 2 --workers 3
runv E02c_v_448    --img 448 --bs 16 --accum 2 --workers 3
runc E02c_c_448    --img 448 --bs 8 --accum 4 --workers 3

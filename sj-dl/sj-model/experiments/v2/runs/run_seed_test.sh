#!/bin/bash
# seed 반복(N20·N21) test 평가 — 정보 제공용 (선정은 notes 7.9 에서 이미 고정, seed 결과로 바꾸지 않음)
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
for e in N20_convnext_ft_s5_crop224_r4_seed7 N21_vit_ft_s5_crop224_r4_seed7; do
  echo "## $e"; $PY train_v2.py --evaluate models/v2/$e/best.pt --on test_new,test_old 2>&1 | grep --line-buffered -v -i warning
done
echo DONE

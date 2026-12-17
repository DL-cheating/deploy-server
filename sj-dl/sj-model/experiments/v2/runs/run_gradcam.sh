#!/bin/bash
# Grad-CAM (평가만): 예측 근거가 사람 영역 안에 있는지 (배경·위치 의존 확인). 최종(N16 가중치), 비교 N13, ViT N18.
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
O=models/v2/final_eval/gradcam
for s in test_new test_old; do
  $PY analyze_v2.py gradcam --ckpt models/v2/final_model_v2.pt --tag final_N16 --split $s --out $O/$s 2>&1 | grep -v -i warning
  $PY analyze_v2.py gradcam --ckpt models/v2/N13_convnext_oldnew_crop224_r4/best.pt --tag N13 --split $s --out $O/$s 2>&1 | grep -v -i warning
  $PY analyze_v2.py gradcam --ckpt models/v2/N18_vit_ft_s5_crop224_r4/best.pt --tag N18_vit --split $s --out $O/$s 2>&1 | grep -v -i warning
done
echo DONE

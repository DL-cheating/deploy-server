#!/bin/bash
# test 평가 (1회). 선정은 notes 7.9 에 test 전에 고정됨. 결과는 각 실험 폴더 eval.json / test_*_logits.npy 에 저장.
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
ev() { $PY train_v2.py --evaluate "$@" --on test_new,test_old --cost 2>&1 | grep --line-buffered -v -i warning; }
echo "## N00 기존 모델"
ev models/s5_convnext_t/best.pt --out-dir models/v2/N00_old_s5_convnext_t
ev models/s5_vit_s/best.pt      --out-dir models/v2/N00_old_s5_vit_s
for e in N01_convnext_new N02_vit_new N04_convnext_oldnew N05_vit_oldnew N13_convnext_oldnew_crop224_r4 N16_convnext_ft_s5_crop224_r4 N18_vit_ft_s5_crop224_r4; do
  echo "## $e"; ev models/v2/$e/best.pt
done
echo "## 앙상블 (고정 조합 적용)"
$PY ensemble_v2.py --c models/v2/N01_convnext_new --v models/v2/N02_vit_new --out models/v2/N03_ens_new --test 2>&1 | grep -v -i warning
$PY ensemble_v2.py --c models/v2/N04_convnext_oldnew --v models/v2/N05_vit_oldnew --out models/v2/N06_ens_oldnew --test 2>&1 | grep -v -i warning
$PY ensemble_v2.py --c models/v2/N16_convnext_ft_s5_crop224_r4 --v models/v2/N18_vit_ft_s5_crop224_r4 --out models/v2/N19_ens_ft_N16_N18 --test 2>&1 | grep -v -i warning
echo "## 판정 기준값 (고정 b 적용)"
for m in N13_convnext_oldnew_crop224_r4 N16_convnext_ft_s5_crop224_r4 N18_vit_ft_s5_crop224_r4; do
  echo "# $m"; $PY operating_point_v2.py --member models/v2/$m --out models/v2/$m/op --test 2>&1 | grep -v -i warning
done
echo "# N19"; $PY operating_point_v2.py --ens models/v2/N19_ens_ft_N16_N18 --out models/v2/N19_ens_ft_N16_N18 --test 2>&1 | grep -v -i warning
echo DONE

#!/bin/bash
# 최종 모델 final_v4 의 학습 순서 (Stage 1 → 5 → E08). 원본을 덮어쓰지 않도록 이름 앞에 REPRO_ 를 붙인다.
# 인자는 각 실험의 metrics.json 과 experiments/v4/runs/run_p4_indep.sh 에서 옮겼다. 한계는 docs/REPRODUCE.md 참고.
# 실행하면 experiments/stages/experiments.csv 와 experiments/v3/experiments_v3.csv 에 REPRO_ 행이 추가된다.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-../.venv/bin/python}
ALL=normal,note,passing,looking_around,phone_use
run() { v=$1; exp=$2; shift 2
  if [ "$v" = v1 ]; then d=weights/stages/$exp; else d=weights/v3/$exp; fi
  [ -f "$d/best.pt" ] && { echo "skip $exp"; return; }
  $PY train.py --version "$v" --exp "$exp" "$@"; }
chain() { tag=$1; model=$2; lr=$3
  S="--model $model --lr $lr --epochs 12 --bs 32 --seed 42"
  run v1 REPRO_s1_$tag $S --task binary --classes normal,note,looking_around,phone_use
  run v1 REPRO_s2_$tag $S --task multiclass --classes normal,note --init-from models/REPRO_s1_$tag/best.pt
  run v1 REPRO_s3_$tag $S --task multiclass --classes normal,note,passing --init-from models/REPRO_s2_$tag/best.pt
  run v1 REPRO_s4_$tag $S --task multiclass --classes normal,note,passing,looking_around --init-from models/REPRO_s3_$tag/best.pt
  run v1 REPRO_s5_$tag $S --task multiclass --classes $ALL --init-from models/REPRO_s4_$tag/best.pt
  run v3 REPRO_E08_$tag --model $model --lr $lr --init-from models/REPRO_s5_$tag/best.pt \
      --img 384 --bs 16 --accum 2 --workers 3 --indep-train e01,e02,e03,e04,e05; }
chain convnext_t convnext_tiny.fb_in22k_ft_in1k 1e-4
chain vit_s vit_small_patch16_224.augreg_in21k_ft_in1k 5e-5

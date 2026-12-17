# v3 실행 공통 (source 해서 사용). 기준 조건 = N16/N18 학습 조건에서 epoch 만 12 -> 6.
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
PY=../.venv/bin/python
C=convnext_tiny.fb_in22k_ft_in1k
V=vit_small_patch16_224.augreg_in21k_ft_in1k
L=models/v3/logs
runc() { exp=$1; shift; [ -f models/v3/$exp/metrics.json ] && { echo "skip $exp"; return; }
  $PY train_v3.py --exp $exp --model $C --lr 1e-4 --init-from models/s5_convnext_t/best.pt "$@" 2>&1 | grep --line-buffered -v -i warning | tee $L/$exp.log; }
runv() { exp=$1; shift; [ -f models/v3/$exp/metrics.json ] && { echo "skip $exp"; return; }
  $PY train_v3.py --exp $exp --model $V --lr 5e-5 --init-from models/s5_vit_s/best.pt "$@" 2>&1 | grep --line-buffered -v -i warning | tee $L/$exp.log; }

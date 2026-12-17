"""CPU 스레드 수 고정 — 다른 import 보다 먼저 불러야 함.

ultralytics 는 import 될 때 OMP_NUM_THREADS 가 비어 있으면 '1' 로 정해 버린다 (학습용 설정).
그 뒤에 torch 가 켜지면 sj·jh·cj 모델 계산이 코어 1개로만 돈다 (12/16 test3 sj 장당 15~22초의 원인).
torch 기본값(물리 코어 수)으로 먼저 정해 두면 ultralytics 가 건드리지 않는다. 판정 규칙·모델은 그대로.
"""
import os

if not os.environ.get("OMP_NUM_THREADS"):
    import torch
    os.environ["OMP_NUM_THREADS"] = str(torch.get_num_threads())

# 모델 개발 계보

초기 가중치와 인자는 각 실험의 `metrics.json` 에서 확인했다. 전체 실험 비교는 [experiments.csv](../experiments/experiments.csv), 상세 과정은 [notes.md](../experiments/notes.md).

## 최종 모델 final_v4 (2026-12-16 확정)

```text
ImageNet 사전학습
 ├ ConvNeXt-T: s1_A6 → s2 → s3 → s4 → s5_convnext_t → E08_c_384_all ┐
 └ ViT-S:      s1_A7 → s2 → s3 → s4 → s5_vit_s      → E08_v_384_all ┴→ 클래스별 가중 앙상블 = final_v4
```

| 단계 | 바뀐 것 | 데이터 | 선정 기준 | 기록 |
|---|---|---|---|---|
| s1~s5 | 행동을 하나씩 추가, 9개 구조 비교 | splits/stage1 | val macro-F1 | notes 2~6장 |
| v2 (N01~N21) | 교실 이미지, 사람 크롭, 신규 x4, 미세조정 → **final_v2** (N16) | + splits/stage2 | val_new | notes 7장 |
| v3 (E00~E04) | 크롭 방식 · 해상도 · 불균형 비교, 384 채택 → **final_v3** (E02b 앙상블) | 같음 | dev_new, PROTOCOL | SELECTION.json |
| v4 (E08) | 5인 교실 영상을 학습에 추가 → **final_v4** | + stage3/indep | 3 · 4라운드 | SELECTION_v4.json, notes 12.8 |
| v4 (E09~E12) | T1 · 외부 데이터 추가, 쪽지 교체 | + stage3/t1*, ext2 | 2 · 3 · 4라운드 | 불채택, notes 10~12장 |

E08 은 E02b 에서 이어 학습한 것이 아니다. 같은 s5 가중치에서 시작해 데이터만 늘렸다.

## 선정 근거 (3 · 4라운드, 새 인물 5명, 1,353장)

| 모델 | 부정행동에 경고 | 정상 오탐 | 행동별 재현율 평균 |
|---|---|---|---|
| final_v2 | 28% | 24% | 0.23 |
| final_v3 | 59% | 57% | 0.36 |
| **final_v4** | **21%** | **8%** | **0.29** |

final_v3 는 정상에도 부정행동과 비슷한 비율로 경고해 구분력이 거의 없다. final_v4 는 오탐이 낮지만 대부분의 부정행동을 놓친다.
**final_v4 를 최종 모델로 확정했다. 다만 어느 모델도 목표(행동별 재현율 평균 85% 이상)는 만족하지 못했다.**

## 파일
- 가중치: `weights/final/` (`weights/v4/E08_*_384_all/best.pt` 의 복사본, SHA-256 은 final_model.json)
- `src/inference/exam_api.py` 와 `webcam/webcam_test.py` 의 기본값도 final_v4 다. 확정 전에는 각각 final_v3 (notes 12.9), final_v2 였다.

## 추적의 한계
학습 당시의 코드 커밋이 없다. `train_v3.py` 는 E08 학습(12/14 오후) 뒤인 12/14 23:24 에 수정됐다. .git 에서 복구한 초기 코드 · 분할 · 일지는 `archive/legacy_*` 에 있다.

# 시험 응시자 행동 인식 (sj-model)

교실 카메라 화면에서 사람을 찾아 다섯 가지 행동(정상, 쪽지, 건네기, 두리번거리기, 휴대폰)으로 분류하는 이미지 분류 모델.

**최종 모델: final_v4 (2026-12-16 확정). 목표 성능은 미달.** 새 인물 5명 평가에서 부정행동의 21%에만 경고했고 정상 오탐은 8%였다(목표: 행동별 재현율 평균 85% 이상, 실제 29%). 실제 감독에 단독으로 쓸 수 없다. 출력은 관찰된 행동이며 부정행위 확정이 아니다.

## 실행

```bash
python3 -m venv ../.venv && ../.venv/bin/pip install -r requirements.txt
../.venv/bin/python predict.py 사진.jpg                       # 사진 속 모든 사람 분류
../.venv/bin/python src/inference/exam_api.py   # 병합용 백엔드 (HTTP)
../.venv/bin/python train.py --help                          # 학습
```

### 실행에 필요한 가중치

최종 모델(final_v4)의 가중치는 `weights/final/` 에 들어 있어 저장소를 내려받으면 바로 실행된다.

| 파일 | 크기 | SHA-256 |
|---|---|---|
| convnext_t_384.pt | 111MB | `e526b7a3913013379e2f8f17ddd588186cbd16325c49aef607ebe42642741698` |
| vit_s_384.pt | 87MB | `c107049a17775340143e586b32f5cb08a3e4692c45cd9322bc2f18a450a5b316` |

- `convnext_t_384.pt` 는 GitHub 의 파일당 100MB 제한 때문에 `.part_a`, `.part_b` 로 나눠 두었다. 코드가 자동으로 합쳐 읽으므로 따로 할 일은 없다.
- 한 파일로 쓰려면: `cat weights/final/convnext_t_384.pt.part_* > weights/final/convnext_t_384.pt`
- 사람 검출기(약 175MB)는 첫 실행 때 자동으로 내려받으므로 인터넷이 필요하다.
- 이미지 · 영상(`sj-data/`)은 실행과 병합에 필요 없다. 재학습과 평가에만 쓴다.
- 이전 모델(final_v3 등)을 고르려면 `weights/v2`, `weights/v3` 의 해당 가중치도 있어야 한다.

### 다른 모델과 병합

`exam_api.py` 가 HTTP(기본 127.0.0.1:8770)로 동작한다. 화면은 `POST /frame`, 다른 모델의 신호(손목, 몸 기울기, 자리 비움, 종료 후 작성)는 `POST /signals` 로 보내고, 결과는 `GET /state` 로 받는다. 형식은 [exam_api.py](src/inference/exam_api.py) 맨 위 설명에 있다.

## 구조

| 폴더 | 내용 |
|---|---|
| sj-data/ | 원본(raw), 학습 이미지, 전처리 결과, 라벨, 분할, 독립 평가 |
| weights/ | 단계별 가중치, `final/` = 최종 모델 |
| src/ | common, preprocessing, training, evaluation, inference |
| experiments/ | 실험별 지표 · 로그, 통합표, 평가 규칙, 개발 일지 |
| reports/ | 데이터 · 성능 보고서, 그래프, [최종 보고서](reports/final/FINAL_REPORT.md) |
| docs/ | [데이터 명세](docs/DATA_SPEC.md), [모델 계보](docs/MODEL_LINEAGE.md), [재현 가이드](docs/REPRODUCE.md), 경로 대응표 |
| archive/ | 이전 코드 · 분할 · 일지 |

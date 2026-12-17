# 안경 착용 여부 이미지 테스트

`test_glasses.py`를 `sy-model/`에 두고, 두 ONNX 파일과 라이선스 파일을 `sy-model/models/`에 둔다. 사전학습 모델을 사용하므로 사진을 준비한 뒤 바로 실행할 수 있다.

| 경로 (`sy-model/` 기준) | 역할 |
| --- | --- |
| `sy-data/images/glasses_off/` | 정답 0 · 안경 미착용 사진 |
| `sy-data/images/glasses_on/` | 정답 1 · 안경 착용 사진 |
| `models/face_detection_yunet_2023mar.onnx` | 사진에서 얼굴 위치 검출 |
| `models/face_attrib_net.onnx` | 검출한 얼굴의 안경 착용 여부 분류 |
| `models/glasses_head.npz` | 프로젝트 사진으로 학습한 안경 분류층 |
| `results/glasses_predictions.csv` | 사진 경로, 정답, 예측, 판정 상태, 정답 여부 |
| `results/glasses_validation.csv` | 각 사진을 학습에서 제외한 폴드의 예측과 기존 모델 점수 |

## 실행 순서

PowerShell에서 프로젝트 최상위 폴더로 이동한다.

```powershell
cd "$env:USERPROFILE\Desktop\sy-DL"
```

현재 PC에는 가상환경과 패키지가 준비되어 있다. 새 PC에서는 모델 파일을 같은 위치에 복사하고, Python 3.13이 설치된 상태에서 다음 두 명령을 한 번 실행한다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python==4.12.0.88
```

전체 사진을 테스트한다. 실행할 때마다 기본 결과 CSV를 갱신한다.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\sy-model\test_glasses.py
```

## 결과 읽기

얼굴이 하나이면 `glasses_score`에 착용 점수를 기록한다. 새 분류층은 FaceAttribNet의 일반 안경·선글라스 특징과 기존 모델 점수를 입력으로 사용한다. 기준값 0.5 이상이면 `predicted_glasses=1`, 미만이면 `0`이다. 폴더명은 예측이 끝난 뒤 정답 대조에만 사용한다. 첫 검출에서 얼굴을 찾지 못하면 긴 변을 최대 320픽셀로 줄여 한 번 더 찾는다.

CSV에서 `correct=0`으로 필터링하면 오분류 사진의 경로를 볼 수 있다. `status`가 `no_face`(얼굴 미검출), `multiple_faces`(여러 얼굴), `unreadable`(읽기 실패)이면 예측과 정답 여부는 빈칸이다. 출력의 정확도 분모는 정답이 있고 모델이 판정한 사진 수다. 보류 건수는 따로 출력한다.

## 등록값과 비교하기

한 응시자의 사진 한 장 또는 그 사람만 담긴 폴더를 `--input`으로 지정하고, 사전에 등록한 착용 여부를 `--registered`로 전달한다. 아래 예시는 착용 사진 한 장을 미착용 등록값 `0`과 비교해 별도 CSV에 저장한다.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\sy-model\test_glasses.py --input ".\sy-model\sy-data\images\glasses_on\11_face-100_png_jpg.jpg" --registered 0 --output ".\sy-model\results\registration_example.csv"
```

이 테스트에서는 표의 가중치 ×10을 `weighted_mismatch = 10 × registration_mismatch`로 해석했다. 예측과 등록값이 다르면 10, 같으면 0이다. 등록값을 생략하거나 판정을 보류한 사진은 두 칸을 비워 둔다. 이 값은 등록 상태를 다시 확인할 사진을 찾는 용도다.

얼굴 검출과 안경 분류에는 다음 사전학습 모델을 사용한다. [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [FaceAttribNet ONNX](https://github.com/yakhyo/face-attribute)

## 사진을 추가한 뒤 재학습하기

프로젝트 최상위 폴더에서 실행한다. 첫 줄은 학습 전용 패키지를 처음 설치할 때 쓴다.

```powershell
.\.venv\Scripts\python.exe -m pip install scikit-learn==1.10.0
.\.venv\Scripts\python.exe -X utf8 .\sy-model\train.py
```

학습에는 정답 폴더에서 얼굴이 하나 검출된 사진과 그 좌우 반전본을 쓴다. 파일명에 `무테`가 있는 사진은 학습에서 두 배의 가중치를 받는다. 예측할 때는 얼굴 픽셀만 사용한다.

원본 번호가 연결되거나 영상 해시가 비슷한 사진을 같은 그룹에 묶어 5개 폴드로 평가한다. 각 폴드 안에서 학습용 자료로만 설정을 선택한다. 인물 ID가 없어 동일 인물의 다른 촬영본까지 분리했는지는 확인할 수 없다. `glasses_validation.csv`의 `old_score`는 변경 전 모델, `base_on_new_crop`은 얼굴 검출만 개선한 모델, `trained_oof_score`는 해당 그룹을 빼고 학습한 새 분류층의 점수다. 미검출·복수 얼굴은 빈 점수로 남는다.

학습이 끝나면 전체 사용 가능 사진으로 다시 맞춘 가중치가 `results/glasses_head_candidate.npz`에 생긴다. 검증 CSV에서 착용 누락과 미착용 오탐을 확인한 뒤 채택할 후보를 복사하고 웹캠을 다시 실행한다.

```powershell
Copy-Item .\sy-model\results\glasses_head_candidate.npz .\sy-model\models\glasses_head.npz
.\.venv\Scripts\python.exe -X utf8 .\webcam\test.py
```

### 무테안경 20장 추가 후 검증 결과

2026-12-10 기준 전체 579장(착용 313장, 미착용 266장) 중 새 검출기로 얼굴 하나를 찾은 561장을 401개 그룹으로 나눠 평가했다. 최종 분류층 학습에는 561장을 모두 사용했다. 아래 수치는 각 사진을 학습에서 뺀 5개 폴드의 예측을 합산한 결과다.

| 지표 | 기존 모델 | 재학습 모델 |
| --- | ---: | ---: |
| 무테안경 20장 중 착용을 맞힌 사진 | 17장 | 19장 |
| 착용을 미착용으로 판정 | 16장 | 3장 |
| 미착용을 착용으로 판정 | 3장 | 2장 |
| 판정 보류 | 28장 | 18장 |
| 두 모델이 모두 판정한 같은 551장에서 정답 | 532장 (96.6%) | 546장 (99.1%) |

무테안경과 마스크를 함께 쓴 `무테 (4).png`는 검증에서 미착용으로 남았다. 전체 학습 후 같은 사진에 다시 실행한 `glasses_predictions.csv`의 값은 교차검증 성능과 구분해 읽는다.

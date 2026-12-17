# 웹캠 필기 후보 테스트

한 화면에서 최대 6명을 추적한다. 기본 모드에서는 왼팔과 오른팔의 자세와 손목 움직임을 각각 평가한다. 한쪽 팔이 필기 자세에 해당하는 동안 같은 손목이 움직이면 `writing: 1`을 표시한다. 반대 손을 들거나 화면 밖에 둬도 필기하는 손을 평가한다. `ID`는 화면 안에서 이어지는 추적 번호다. 화면에서 오래 사라지거나 사람이 겹치면 번호가 바뀔 수 있다.

| 경로 (프로젝트 루트 기준) | 역할 |
| --- | --- |
| `webcam/wrist_test.py` | 웹캠 실행, 사람별 번호·손목 위치·판정 표시 |
| `sy-model/wrist_motion.py` | 사람 검출, RTMPose-s 추론, 프레임 간 추적과 이동 판정 |
| `sy-model/writing_pose.py`, `sy-model/models/wrist/writing_pose.npz` | 어깨·팔꿈치·손목 배치로 필기 자세 후보 판정 |
| `sy-model/models/wrist/yolox-tiny-person.onnx` | YOLOX-tiny 사람 검출 모델 |
| `sy-model/models/wrist/rtmpose-s.onnx` | COCO 형식 17관절을 출력하는 RTMPose-s Body7 모델 |

## 실행

현재 PC에는 모델과 라이브러리가 준비되어 있다. 다른 프로그램이 카메라를 사용 중이면 해당 창을 닫는다. 양쪽 어깨와 필기하는 쪽의 팔꿈치·손목이 보이도록 웹캠을 맞춘 뒤 PowerShell에서 실행한다.

```powershell
cd "$env:USERPROFILE\Desktop\sy-DL"
.\.venv\Scripts\python.exe -X utf8 .\webcam\wrist_test.py
```

새 PC에서는 프로젝트 루트에서 다음 명령으로 환경을 한 번 준비한 뒤 위 명령을 실행한다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python==4.12.0.88 onnxruntime==1.32.0 scipy==1.18.1
```

다른 카메라는 `--camera 1`처럼 번호를 지정한다. `Q` 또는 `Esc`를 누르면 종료된다.

필기 웹캠을 열면 `webcam/outputs/`에 원본 카메라 영상을 자동으로 녹화한다. 이 폴더는 첫 실행 때도 자동으로 생성된다. `Q`, `Esc`, 창 닫기로 종료하면 실행마다 별도의 `webcam_날짜_시간_식별값.mp4`가 저장된다. 영상에는 판정 표시와 소리가 들어가지 않는다. 녹화한 파일은 아래 평가 명령의 `--video`에 바로 지정할 수 있다.

## 화면 읽기

| 화면 표시 | 의미 |
| --- | --- |
| `ID 2  writing: 1` | 2번의 한쪽 이상 팔에서 필기 자세와 같은 쪽 손목의 움직임이 모두 확인됐다. |
| `ID 2  writing: 0` | 두 팔을 모두 확인했고 필기 자세에서 기준을 넘긴 손목 움직임이 없었다. |
| `ID 2  writing: ?` | 필기 후보가 아직 확인되지 않았고, 관절 일부가 가려졌거나 관찰 시간이 짧다. |

각 손목 위치를 어깨 중심·방향·너비에 맞춰 보정한다. 최근 세 프레임의 중앙값으로 한 프레임만 튀는 좌표를 걸러낸 뒤, 최근 0.80초 안에 손목이 얼마나 이동했는지 본다. 처음 필기 자세를 잡거나 가려졌던 손이 다시 보이면 새로 관찰한다.

기본 이동 기준은 **어깨너비의 2.5%와 원본 영상의 1.5픽셀 중 큰 값**이다. 예를 들어 어깨너비가 100픽셀이면 보정한 손목 좌표가 2.5픽셀 이상 움직여야 한다. 더 민감하게 시험하려면 아래처럼 두 기준을 낮춘다. 가만히 있는 손에도 반응하면 수치를 다시 높인다.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\webcam\wrist_test.py --threshold 0.018 --min-pixels 1.0
```

일곱 명 이상이 검출되면 화면에서 사람 박스 면적이 큰 여섯 명을 처리한다. 기존 손목 이동 표시(`wrist: 0/1`)는 같은 실행 명령 끝에 `--motion-only`를 붙여 사용할 수 있다.

필기 사진만으로 학습한 실험 모델이다. 필기와 유사한 자세로 종이를 넘길 때도 `1`이 뜰 수 있고, 손가락 위주로 작게 쓰면 `0`이 뜰 수 있다. 실제 비필기 행동에 대한 웹캠 오탐률은 아직 측정 전이다.

## 녹화 영상에서 판정 수정

프로젝트 루트에서 검토 도구를 실행하면 `webcam/outputs/`의 가장 최근에 완료된 MP4를 연다. 예전 영상을 보려면 `--video` 뒤에 해당 파일 경로를 지정한다. 도구는 원본 영상에 현재 RTMPose-s 필기 모델을 다시 실행한 뒤 검토 창을 띄운다. 분석 진행 상황은 터미널에 표시한다.

```powershell
cd "$env:USERPROFILE\Desktop\sy-DL"
.\.venv\Scripts\python.exe -X utf8 .\webcam\review_writing.py
```

1. 영상에서 수정할 사람의 상체를 클릭한다. 사람 박스가 빠진 구간도 해당 자리의 상체 위치를 클릭해 선택할 수 있다.
2. 타임라인에서 구간 시작으로 이동하고 `I`를 누른다. `Space`로 재생·정지, `A/D`로 1초씩 이동, `,/.`로 한 프레임씩 이동할 수 있다.
3. 구간 마지막 프레임에서 실제 비필기이면 `0`, 실제 필기이면 `1`을 누른다. 선택한 마지막 프레임까지 바로 저장된다. `C`는 표시한 시작점 취소, `Q`는 종료다.

화면의 `model`은 재판정 결과이고 `truth`는 직접 저장한 정답이다. 같은 사람의 구간을 다시 지정해 저장하면 겹치는 범위의 정답이 갱신된다. `webcam/outputs/writing_feedback.csv`에는 영상 파일명, 시작·종료 시간(초), 정답, 정규화한 자리 좌표, 재판정 추적 번호가 들어간다. 여러 영상의 정답을 한 CSV에 모을 수 있다. 이 파일은 이후 재학습에 사용하는 자료다.

## 수정한 영상으로 재학습

프로젝트 루트에서 실행하면 `writing_feedback.csv`의 두 종류 정답을 읽는다. RTMPose-s의 최근 0.8초 관절 좌표에서 고개 위치, 손과 팔꿈치 배치, 같은 손목의 이동량을 추출해 영상 판정기를 학습한다. 긴 정답 구간이 짧은 구간보다 학습에 더 큰 영향을 주지 않도록 구간별 가중치를 균형 있게 준다. 첫 명령은 학습용 패키지를 처음 설치할 때 실행한다.

```powershell
.\.venv\Scripts\python.exe -m pip install scikit-learn==1.10.0
.\.venv\Scripts\python.exe -X utf8 .\webcam\train_writing_feedback.py
```

`sy-model/results/writing_feedback_validation.csv`에 같은 사람·시간의 기존 판정과 재학습 판정을 저장한다. 다른 영상에 필기와 비필기 정답이 모두 있으면 평가 영상을 통째로 학습에서 뺀다. 그 조건을 충족하지 못하면 평가할 정답 구간과 인접 프레임을 학습에서 빼고 비교한다. 같은 사람이 같은 장소에서 찍은 두 영상이라 새로운 사람과 환경의 성능은 별도 촬영으로 확인한다.

검증한 후보를 아래처럼 적용하면, 다시 연 웹캠과 영상 검토 화면에서 새 모델을 사용한다. `--original-writing`을 웹캠 명령에 덧붙이면 이전 필기 판정으로 실행한다.

```powershell
Copy-Item .\sy-model\results\writing_feedback_candidate.npz .\sy-model\models\wrist\writing_feedback.npz
.\.venv\Scripts\python.exe -X utf8 .\webcam\wrist_test.py
```

## 정확도 평가

`webcam/test_video.mp4`에 학습에 사용하지 않은 평가 영상을 저장한다. 처음에는 한 명이 쓰기, 반대 손을 들고 쓰기, 펜을 들고 멈추기, 종이 넘기기를 하는 짧은 영상이면 된다. 영상을 재생해 실제로 쓴 구간은 `1`, 쓰지 않은 구간은 `0`으로 표시한 `webcam/writing_labels.csv`를 만든다. 아래 시간은 CSV 형식 예시다. 실제 시작·종료 시간으로 바꾼다.

```csv
start_sec,end_sec,expected
1,5,0
6,10,1
11,15,1
16,20,0
```

PowerShell에서 프로젝트 루트로 이동해 실행한다.

```powershell
cd "$env:USERPROFILE\Desktop\sy-DL"
.\.venv\Scripts\python.exe -X utf8 .\webcam\evaluate_writing.py --video .\webcam\test_video.mp4 --labels .\webcam\writing_labels.csv
```

기본은 영상 시간 기준 초당 8프레임이다. `--sample-fps`로 바꿀 수 있고, 웹캠에서 이동 기준을 조절했다면 평가에도 같은 `--threshold`와 `--min-pixels`를 사용한다. 콘솔에 0/1 판정 건의 정확도, 판정 보류를 분모에 포함한 전체 정답률, 필기 검출률을 출력한다. 사진별 이력 대신 평가 영상의 시간·정답·예측·추적 번호를 `sy-model/results/writing_evaluation.csv`에 기록한다. 예측이 빈 행은 보류이며, `status`에서 사람 미검출, 대상 모호, 판정 미확정을 구분할 수 있다.

여러 명이 고정된 자리에 앉아 있는 영상은 헤더에 `x,y`를 덧붙인다. 각 사람의 상체 안에 계속 들어가는 위치를 정하고, 화면 왼쪽 위를 기준으로 가로·세로 비율을 `0` 이상 `1` 미만으로 쓴다. 예를 들어 왼쪽 사람 중심은 `x=0.25,y=0.55`로 표기할 수 있다. 사람마다 정답을 별도의 행으로 추가한다. 동일한 초에 여러 사람을 평가할 수 있다.

## 4~6인 영상에서 모델 4개 비교

평가 영상은 `webcam/test_video.mp4`, 정답 CSV는 `webcam/writing_labels.csv`로 저장한다. 같은 자리에 앉아 있는 사람은 구간이 바뀌어도 같은 `x,y`를 사용한다. 필기와 비필기 구간을 모두 넣고, 해당 구간에 보이는 4~6명을 각각 한 행으로 표시한다. 아래는 네 사람이 동시에 등장하는 한 구간의 예시다. 시간과 좌표는 실제 영상에 맞게 작성한다.

```csv
start_sec,end_sec,expected,x,y
2,8,1,0.15,0.50
2,8,0,0.38,0.50
2,8,1,0.62,0.50
2,8,0,0.85,0.50
```

PowerShell에서 아래 명령을 실행한다. 입력 파일이 다른 곳에 있으면 `--video`와 `--labels`로 지정한다.

```powershell
cd "$env:USERPROFILE\Desktop\sy-DL"
.\.venv\Scripts\python.exe -X utf8 .\webcam\compare_writing.py
```

콘솔과 `sy-model/results/writing_comparison/summary.csv`에서 네 모델의 결과를 본다. `predictions.csv`에는 모델·시간·정답 행별 예측과 보류 사유가 있다.

| 지표 | 계산 방법 |
| --- | --- |
| 필기 검출률 | 정답이 1인 전체 건 중 예측이 1인 비율 |
| 오탐률 | 정답이 0인 전체 건 중 예측이 1인 비율 |
| 보류율 | 정답이 있는 전체 건 중 미검출·대상 모호·판정 미확정 비율 |
| 처리 시간 중앙값·P95 | 모델별로 처음 세 샘플을 지난 뒤, 정답 구간에서 사람 검출부터 필기 판정까지 걸린 프레임당 시간. 영상 읽기와 CSV 저장 시간은 측정 범위 밖이다. |

기본 비교는 CPU에서 초당 8프레임을 평가한다. 두 RTMPose는 동일한 YOLOX-tiny 사람 검출기를 사용하고, 두 YOLO11-pose는 사람과 관절을 함께 검출한다. 네 모델에 동일한 추적 방식, 손목 이동 기준, 필기 자세 가중치를 적용한다. 이 필기 자세 가중치는 RTMPose-s가 뽑은 좌표로 학습했다. 관절 신뢰도는 공통 숫자 기준 0.45를 쓰며, 모델에 따라 점수 분포가 다를 수 있다. 따라서 이 결과는 **현재 공통 설정으로 연결한 필기 파이프라인**의 비교 결과다. 보류율이 높은 모델의 오탐률은 필기 검출률 및 비필기 보류율과 함께 읽는다.

현재 PC에는 추가 가중치까지 준비돼 있다. 다른 PC에서는 아래 파일을 `sy-model/models/wrist/`에 둔다. RTMPose-m은 배포 ZIP에서 `end2end.onnx`를 꺼낸 뒤 지정된 이름으로 저장한다. [RTMPose-m Body7 384×288 공식 ONNX](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504.zip) · [YOLO11 ONNX 파일 목록](https://huggingface.co/unileon-robotics/YOLO11-ONNX/tree/main)

| 파일명 | 평가 모델 |
| --- | --- |
| `rtmpose-m-384x288.onnx` | RTMPose-m Body7 COCO 17관절 |
| `yolo11s-pose.onnx` | YOLO11s-pose 640×480 ONNX |
| `yolo11m-pose.onnx` | YOLO11m-pose 640×480 ONNX |

## 가중치 출처

두 가중치는 OpenMMLab의 ONNX 배포본에서 각각 `end2end.onnx`를 꺼내 위 파일명으로 저장한 것이다. 사람을 먼저 검출한 뒤 최대 여섯 사람의 영역을 한 번에 RTMPose-s에 입력한다. [RTMPose 공식 프로젝트](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) · [RTMPose-s Body7 ONNX 배포본](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip) · [YOLOX-tiny HumanArt ONNX 배포본](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip)

## EfficientNet-B0 결합 웹캠 테스트

`webcam/test_writing_efficientnet.py`는 최대 6명을 검출한다. RTMW-m으로 손 위치를 찾고 EfficientNet-B0로 손 주변 이미지를 판정한다. 쓰기 위치에 있는 손이 쥐는 모양으로 판정되면 사람 박스에 `1`을 표시한다. 미리보기는 최신 카메라 프레임을 표시하고, 사람 박스는 새 판정이 나올 때까지 추적한다.

프로젝트 루트에서 실행한다. 새 환경에서는 위의 OpenCV, ONNX Runtime, SciPy 설치에 더해 PyTorch, TorchVision, Pillow, scikit-learn을 설치한다.

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install Pillow scikit-learn
.\.venv\Scripts\python.exe -X utf8 .\webcam\test_writing_efficientnet.py
```

웹캠을 열면 `webcam/outputs/`에 원본 영상을 녹화한다. `Q`, `Esc` 또는 창 닫기로 종료하면 MP4로 저장된다. 다른 카메라는 `--camera 1`로 지정한다.

기본 실행은 `sy-model/models/writing_images/`에서 `efficientnet_b0.pt`와 `writing_grip.npz`가 함께 있는 최신 폴더를 선택한다. 같은 폴더에 재학습 가중치 `writing_grip_dataset.npz`가 있으면 그 가중치를 우선 사용한다. 손 관절에는 [OpenMMLab RTMW-m](https://github.com/open-mmlab/mmpose/blob/main/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.md)을 사용한다. [Apache 2.0 라이선스](models/wrist/LICENSE-Apache-2.0.txt).

### 손 학습 이미지 추출

프로젝트 루트에서 아래 명령을 실행하면 `webcam/outputs/`의 최신 완료 MP4를 검사한다. 보이는 양손을 각각 `sy-model/sy-data/images/hand_crops/<영상 이름>/images/`에 저장한다. `manifest.csv`에 이미지 이름, 프레임, 시간, 사람 번호, 손 방향과 정답을 기록할 수 있다. 빈 `label` 값은 미검토 이미지다. 재학습을 위해 라벨을 채운 목록에서는 `label_source`로 직접 확인한 라벨과 자동 추정 라벨을 구분한다.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\webcam\capture_hand_crops.py
```

웹캠에서 쥐기 판정이 잠깐 불확실하면 같은 손의 직전 판정을 최대 0.4초 유지한다. 빈손 판정이 0.15초 이상 이어지거나 손이 쓰기 위치를 벗어나면 0으로 표시한다.

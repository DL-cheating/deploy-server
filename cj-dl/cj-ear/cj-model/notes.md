# cj-ear 노트 — 귀 만지기 (왼쪽·오른쪽 한 번에)

cj-leftear · cj-rightear 를 하나로 합친 폴더 (12/11 생성). 판단 규칙은 두 폴더와 같고, 좌우를 인자(side)로 받음.
설계 이유·실측값·튜닝 기록(초안 시기)은 같은 폴더의 `design_history.md` 참고 (12/15에 cj-leftear·cj-rightear 노트를 옮김).

## 왜 합쳤나
- 카메라는 한 번에 한 프로그램만 사용 가능 → 왼쪽·오른쪽 프로그램을 동시에 못 돌림
- 자세 인식·손가락 검색·자리 인식을 한 번만 → 두 프로그램 따로 돌리는 것보다 약 40% 빠름
- 손가락이 어느 귀에 더 가까운지로 왼쪽/오른쪽을 바로 나눔 (따로 돌리면 반대쪽 귀는 그냥 버려짐)
- 고칠 때 한 곳만 고치면 됨 (좌우 복사 불필요)

## 파일
| 파일 | 역할 |
|---|---|
| ear_detector.py | **팀 통합 프로그램에서 import 할 부품** `EarDetector` |
| common.py | 판단 규칙(rule_score, finger_score), 손가락 모델, 횟수 집계, 자리 번호, 기록기 |
| predict.py | 부품 단독 테스트용 실행 파일 (카메라·자리 인식·화면·기록만 담당) |
| tracker.yaml | ByteTrack 설정 (track_buffer 60) |

## 통합 프로그램에서 쓰는 법
```python
from ear_detector import EarDetector
ear = EarDetector()                                  # 기본값 = predict.py 기본값
# 매 프레임 (카메라·YOLO-pose·자리 번호는 통합 쪽에서 한 번만)
out = ear.update(frame, t, [(seat_id, kp, conf), ...])   # 자리에 배정된 학생만, kp (17,2), conf (17,)
out["events"]  # [(seat_id, {feature, label, start_t, t})]          행동 확정 (label = left_ear / right_ear)
out["ended"]   # [(seat_id, {feature, label, start_t, end_t, duration, peak})]  행동 종료
out["info"]    # 화면 표시·진단용 (학생·좌우별 점수, 판단 이유)
# 종료 시
ear.close()    # 진행 중이던 행동 마감 → [(seat_id, e)]
```
- 이벤트 형식은 cj-inclination(tilt.py)과 같음 → 같은 기록기로 모아서 저장 가능
- 손가락 모델: `pip install --no-deps mediapipe==1.3.0 absl-py flatbuffers sounddevice`, models/hand_landmarker.task (없으면 자동 다운로드, 설치 안 돼 있으면 팔 방향 추정만 사용)

## 실행
```
python predict.py --source 0 --record --diag
```
- 화면: 학생 박스에 `L=왼쪽 점수(횟수) R=오른쪽 점수(횟수)`, 만지는 중이면 빨간 박스 + `!LEFT EAR` / `!RIGHT EAR`
- 귀 표시: 하늘색 원 = 왼쪽 귀, 노란 원 = 오른쪽 귀 (학생 본인 기준. 카메라를 마주 보면 왼쪽 귀는 화면 오른쪽)
- 기록: `outputs/ear_YYYYMMDD.csv` (behavior 열 = left_ear / right_ear)
- 진단 CSV: 학생마다 프레임당 2줄 (side 열 = left_ear / right_ear)

## 검증 (12/11)
| 영상 | cj-leftear | cj-rightear | cj-ear |
|---|---|---|---|
| rightear 10:58 (2명) | D02 왼쪽 4 | D01 오른쪽 4, D02 오른쪽 3 | 모두 같음 (시작 시각까지 동일) |
| leftear 09:28 (1명) | 왼쪽 5 | 오른쪽 1 | 왼쪽 5, 오른쪽 1 (시작 시각 0.2~1.3초 차이 2건) |
- 차이 원인: 손가락 검색을 양쪽 귀가 다 들어가게 넓게 1번 하므로(귀 하나씩 2번 대신) 손이 약간 작게 보임
- 처리 시간(1명 영상): 왼쪽만 134초, 오른쪽만 131초 → 합친 것 153초 (따로 둘 다 돌리면 265초)

## 아직 없는 것
- 분류 모델(cls) 모드: 학습 데이터가 없어 규칙 기반만. 학습한다면 normal / left_ear / right_ear 3클래스 1개 모델 권장
- collect.py / train.py (분류 모델용 데이터 수집·학습)는 cj-leftear · cj-rightear 초안 폴더에만 있음. 사용법은 design_history.md

## 자리 인식 공통 모듈로 분리 (12/11 오후)
- 자리(책상 번호) 인식은 `<프로젝트 폴더>/cj-seat/seats.py` 를 불러 씀. common.py 의 SeatMap 은 삭제
- 자리 위치 기준이 머리 → 어깨 가운데로 바뀜 (몸 기울기와 같은 번호가 나오도록)
- 사용법·규칙은 `cj-seat/notes.md`

## release 기본값 0.8 → 0.5초 (12/11)
- 13:44 갤탭 테스트에서 약 7번 만졌는데 4번만 잡힘. 0.8초 안에 다시 만진 터치가 1번으로 묶였기 때문
- 기존 진단 CSV로 다시 계산: 0.5초는 이 테스트 4→5번이고 다른 영상은 그대로. 0.4초는 09:28 영상에서 1번 중복이 생김
- 바꾼 곳: common.py TouchCounter, ear_detector.py EarDetector, predict.py --release

## 2단계 검증 모델 (12/13)
- 규칙이 잡은 후보를 손 모양 좌표 + 귀 주변 이미지로 학습 모델이 한 번 더 판정 → 행동이 끝날 때 평균 확률이 기준(0.5) 미만이면 버림
- 파일: verifier.py (특징·모델), models/ear_verifier.pkl (학습 결과), models/yolo11s-pose.pt (이미지 특징용, 없으면 자동 다운로드)
- 학습: `python cj-eval/train_ear_verifier.py` (프로젝트 폴더에서)
- 실행 옵션: `--no-verify` (규칙만), `--verify-th 0.6` (오탐↓ 놓침↑)
- 탈락한 행동은 CSV에 안 남고 스냅샷만 outputs/snapshots/날짜/rejected/ 로 이동 (맞게 버렸는지 검토용)
- 시작 알림([EVENT])은 검증 전에 뜸 → 최종 판정은 종료 시점 기준
- 점수 (학생 하나씩 빼고 검증): 재현율 85% → 70%, 정밀도 50% → 69%

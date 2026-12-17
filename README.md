# main

체포하겠어

부정행위 행동 실시간 감지 시스템 — 팀원 기능 통합본 (백엔드 + 프론트 연결)

영상·사진·실명이 든 파일은 올리지 않았다. 대신 **모델 계산 결과(캐시)** 를 올려서, 영상 없이도 같은 결과를 다시 만들 수 있다.

## 폴더

```
main/       통합 (팀원 모듈 연결·결과 합치기·채점·프론트 재생 서버)  ← 자세한 설명: main/README.md
cj-dl/      cj: 귀 만지기, 몸 기울기, 자리 번호(D01…)
sy-dl/      sy: 안경 쓰기·벗기, 시험 종료 후 필기
jh-dl/      jh: 자리 비움, 손 책상 아래
sj-dl/      sj: 쪽지·건네기·두리번·휴대폰
yh-front/   감독관 웹 화면
```

팀원 폴더는 12/16 기준 각자 작업본 그대로다 (통합에 맞춰 바꾼 곳: `yh-front/script.js` 재생 모드 연결, `cj-dl/cj-eval/run_eval.py` 영상 없이 캐시 읽기).

## 설치 (Windows, Python 3.13)

```
py -3.13 -m venv .venv313
.venv313\Scripts\python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv313\Scripts\python -m pip install -r main\requirements.txt
.venv313\Scripts\python -m pip install --no-deps mediapipe==1.3.0 absl-py "flatbuffers~=25.9" sounddevice cffi
```

## 1. 영상 없이 실행 (캐시만)

test3·test4·부정행위5인 세 영상은 캐시가 들어 있어 영상 없이 돌아간다. 모델도 불러오지 않는다.

```
cd main
..\.venv313\Scripts\python run_video.py --name T1_test4 --modules cj,glasses,jh,sj --glasses-init D01,D02,D03,D04,D05 --cache-only --out-suffix _check
```

- 결과: `main/outputs/T1_test4_combined_check.csv` → 올려 둔 `T1_test4_combined_alert.csv` 와 같아야 한다
- `--name` 은 `T1_test3`, `T1_test4`, `부정행위5인`
- 캐시에 없는 장면이 나오면 멈춘다 (영상이 있어야 새로 계산 가능)

## 2. 채점·보고서 지표

```
python main\eval\score_all.py . _sj                 # 행동별 재현율·정밀도 → main/outputs/_score_report.csv
python main\eval\make_report_xlsx.py .              # main/outputs/백엔드_성능지표.xlsx (_score_report_sj단독.csv 등 사용)
```

정답지: `cj-dl/cj-eval/answers/*.txt` (사람은 D01·A 같은 기호로만 적음). 최종 성능은 test3+test4, 부정행위5인은 개발 영상이라 참고용.

## 3. 프론트 연결 (녹화 영상 재생) — 영상 필요

```
cd main
..\.venv313\Scripts\python server.py --replay T1_test4      # http://127.0.0.1:8780/
```

영상 화면, 시험 종료 후 필기 판정, 결과 영상 그리기(`render_video.py`)는 실제 영상이 있어야 한다. 영상은 저장소에 없으니 팀 안에서 따로 받아 아래 위치에 둔다.

| 이름 | 파일 위치 (저장소 기준) |
|---|---|
| T1_test3 | `cj-dl/test3라운드.mp4` |
| T1_test4 | `cj-dl/test4라운드.mp4` |
| 부정행위5인 | `cj-dl/부정행위 영상.mov` |

영상을 두고 `--cache-only` 없이 실행하면 캐시에 없는 장면만 새로 계산한다 (이때는 모델 파일이 필요: cj YOLO·MediaPipe 는 처음 실행 때 자동으로 받음, sy 얼굴 검출(SCRFD)은 `sy-dl/setup.ps1`).

## 4. 웹캠 실시간 (영상 없이) — 12/17

```
cd main
..\.venv313\Scripts\python server.py --live          # http://127.0.0.1:8780/  (손가락 모델이 안 돌면 --no-fingers)
```

- 브라우저 웹캠 화면을 서버로 보내 **카메라가 책상을 스스로 찾는다**: 처음 5초 동안 같은 곳에 반복해 보이는 사람을 자리(D01…)로 확정 (cj-seat 규칙 그대로). 사람이 그린 좌석 영역(seat-map.json)은 안 씀
- 카메라 점검의 '좌석 인식'을 누르면 책상 찾기를 처음부터 다시 함. 찾은 책상은 입실 좌석에 줄·열 순서로 붙임 (줄 수·인원이 안 맞으면 찾은 책상으로 좌석 영역을 계산해 가까운 쪽에 붙임)
- 찾은 책상 확인: 서버 주소의 `/api/live/snapshot.jpg` (책상 번호와 사람 박스를 그린 마지막 화면)
- 실시간으로 도는 것: cj (귀 만지기·몸 기울기). **아직 안 되는 것**: jh(자리비움·손목), sy(안경·종료 후 필기), sj(쪽지·휴대폰 등)
- 처음 실행하면 자세 모델(yolo11n-pose)을 자동으로 내려받음

## 올리지 않은 것

- 영상·사진(스냅샷, 학습 이미지), 실행 기록 `main/logs/`(실명), 결과 영상 `*_view.mp4`
- 실명이 든 정답 메모, 대본 PDF, 개인 실행 메모
- 팀원 각자 `.gitignore` 로 뺀 파일 (jh 학습 모델 등)

# main — 팀원 기능 통합

팀원 폴더(`cj-dl`, `sy-dl`, …)는 그대로 두고, 여기서 경로로 불러와 한 번에 돌린 뒤 결과를 파일 하나로 모은다.

```
03. 딥러닝프로젝트(...)/
├─ cj-dl/      cj: 귀 만지기, 몸 기울기, 자리 번호(D01…)
├─ sy-dl/      sy: 안경 쓰기·벗기, 필기
├─ jh-dl/      jh: 자리비움, 손목 책상 밑
├─ sj-dl/      sj: 쪽지·건네기·두리번·휴대폰 (사람별 이미지 분류)
├─ main/       ← 통합
│  ├─ paths.py            팀원 폴더 위치
│  ├─ adapters/           팀원별 연결 코드 (cj_adapter.py, sy_adapter.py, jh_adapter.py, sj_adapter.py, frame_cache.py)
│  ├─ run_video.py        녹화 영상 → outputs/<이름>_combined.csv
│  ├─ render_video.py     결과를 영상 위에 그림 → outputs/<이름>_view.mp4
│  ├─ cache/              모듈별 모델 계산 캐시 (아래 '캐시')
│  └─ outputs/            결과 (영상·사진은 저장하지 않음)
└─ .venv313/   공통 파이썬 3.13 환경 (requirements.txt 참고)
```

## 실행

```
cd main
..\.venv313\Scripts\python run_video.py --name 부정행위5인
..\.venv313\Scripts\python run_video.py --video 영상.mp4 --modules cj,glasses
```

## 결과 파일

| 열 | 뜻 |
|---|---|
| video | 영상 이름 |
| seat_id | 자리 번호 (cj가 앞줄부터 D01…). 다른 모듈은 사람 박스(필기)·얼굴 박스(안경)를 cj 학생과 맞춰 붙임. 못 맞추면 빈칸 |
| behavior | ear_touch, tilt (cj) / glasses_on, glasses_off, writing_after_end (sy) / absent, wrist_under_desk (jh) |
| start_sec, end_sec | 영상 시작부터 초 |
| module | 어느 팀원 코드인지 |
| detail | 세부 (귀 좌우·검증 점수, 기울기 종류, sy 추적 번호 등) |

## 합치는 방식

- 영상은 한 번만 읽고, 각 모듈이 원래 쓰던 간격으로 프레임을 받는다.
  - cj: 3프레임마다 (채점 때와 같은 포즈 캐시)
  - sy 안경: 1초마다 (sy webcam/test.py 와 같음)
  - sy 필기: 평소엔 안 돌림. `--exam-end 초`(실시간: 프론트 시험 종료 버튼) 2초 전부터 5초 뒤까지 0.2초마다 → 필기 판정이 1초 이상이면 writing_after_end. 예전 방식(내내 판정)은 `--writing-continuous`
  - jh: 처음 5초는 jh scan_seats 로 자리 학습(원래대로 2프레임마다), 이후 **0.5초마다** 판정 (실시간용, 12/16 변경. jh 원래는 2프레임마다 → `--jh-every 0`)
    - 12/16 비교 (부정행위5인 전체): 책상 밑 폰 3/7 → 3/7, 자리이탈 1/1 → 1/1, 손 내리기 오탐 8 → 6/14, jh 처리 89분 → 14분. 짧게 끊기는 행동은 시작을 늦게 잡을 수 있음
    - 0.5초도 영상 1초당 약 2.6초 (노트북 CPU) → 실시간은 아직 아님
- 자리 번호는 cj 하나로 통일. jh 자리는 위치가 가장 가까운 cj 자리로 바꾼다. sy 추적 번호(#n)는 여러 번 맞춘 결과 중 가장 많이 나온 자리로 바꾼다.
- 안경 (12/15 수정, sy 판정 규칙 GlassesState 는 그대로):
  - 사람 구분을 sy 추적 번호 대신 cj 자리로 — 이웃이 고개를 들 때 번호가 뒤바뀌어 남의 점수가 붙던 오인식 제거 (`--glasses-sy-track` 로 예전 방식)
  - 고개를 평소(지난 90초 중앙값)보다 어깨 너비 5% 이상 숙인 순간의 점수는 판단 불가 — 숙인 얼굴은 안경이 안 보여 '벗음'으로 오인 (`--glasses-bow-skip -1` 로 끔)
  - 얼굴 검출: SCRFD 10G/2.5G (sy 기본. `%LOCALAPPDATA%\sy-DL\research-models`, 12/15 설치). 없으면 YuNet. `--glasses-detector yunet` 으로 비교
  - 시작 상태 입력: 답지 머리말 `# 안경: D02, D05` (실시간: 프론트에서 자리별 입력). 쓴 자리는 '씀'에서 시작, 나머지는 판정 안 함
  - 안경 기록 수 (원래 → 최종): 부정행위5인 20 → 5 (실제 벗기 3건 모두), test3 4 → 5, test4 4 → 2 (test3·4는 확인만, 조정 안 함)
- 필기(--writing-continuous): sy의 프레임별 0/1 판정은 그대로, 같은 자리에서 1초 안에 이어지는 1을 한 구간으로 묶는다.

## 새 팀원 추가

1. `paths.py` 에 폴더 추가
2. `adapters/<이름>_adapter.py`: `wants(t)`, `update(t, frame, cj_rows)`, `close() → [dict(seat_id, behavior, start_sec, end_sec, module, detail)]`
3. `run_video.py` 의 `--modules` 에 연결

## sj (12/16 추가)

- `--modules cj,sj` 처럼 넣을 때만 돌림 (노트북 CPU 장당 약 7초, 1초 3장 → 영상 1초당 약 20초). 기본 모듈에는 아직 없음
- sj exam_api.ExamBackend 를 그대로 부름. 판정 장면은 sj `--video` 점검 모드와 같은 프레임
- `--sj-signals combined`: outputs/<이름>_combined.csv 의 cj 기울기→body_tilt, jh 손목→wrist_off_desk, jh 자리비움→absent 를 sj 판정 때마다 보냄.
  sj 규칙대로 두리번=기울기, 휴대폰·쪽지=손목, 건네기=둘 중 하나가 3초 안에 있어야 확정. 확정된 경고만 결과에 씀
  - test4: 단독 22건 → 연결 16건

## 캐시 (12/16)

장면별 **모델 계산 결과만** 저장하고 판정 규칙은 매번 그대로 돌림 → 같은 영상·모델·설정이면 결과가 같음 (test4 로 확인).
판정 기준을 바꾸거나 sj 신호를 연결해도 캐시를 그대로 씀.

| 모듈 | 파일 | 저장 내용 | test4 처음 → 다시 |
|---|---|---|---|
| sj | cache/sj/<영상>_<모델>.pkl | 사람 검출 박스 + 분류 확률 | 3799초 → 8초 |
| sy 안경 | cache/sy_glasses/<영상>_<검출기>.pkl | 1초마다 얼굴·안경 점수 관측 | 168초 → 0초 |
| jh | cache/jh/<영상>_<간격>_<입력>_<확대>.pkl | 판정 장면 포즈 (처음 5초 자리 학습은 매번 계산) | 500초 → 116초 |
| cj | cj-dl/cj-eval/cache (원래 있음) | 포즈 | - |

- 판정 간격·입력 크기 같은 설정이 바뀌면 파일 이름이 달라져 새로 계산
- **모델 가중치를 바꾸면 해당 캐시 파일을 지울 것** (파일 이름에 가중치 정보는 없음)
- 계산 중 60장마다 저장 → 중간에 끊겨도 계산한 만큼은 남음

## 프론트 연결 — 녹화 영상 재생 방식 (12/16)

```
cd main
..\.venv313\Scripts\python server.py --replay T1_test4     → 브라우저 http://127.0.0.1:8780/
```
- yh-front 를 이 서버가 그대로 띄움. 이 서버로 열었을 때만 감독 화면이 웹캠 대신 녹화 영상을 재생 (그냥 열면 원래대로 웹캠)
- 촬영 시작 = 영상 재생 / 시험 시작 = 입실 학생·좌석 배치·안경 여부를 서버로 → 그 좌석만 판별 / 시험 종료 = 종료 후 작성 계산
- 감지는 미리 계산한 통합 결과(`outputs/<영상>_combined_sjlinked.csv`, 안경은 `_combined_glassesall.csv` 중 안경 고른 좌석)를 영상 시각에 맞춰 보냄
- 좌석 변환: `front_seats.py` (프론트 script.js 의 좌석 계산과 같음). test4: D01→A2, D02→C3, D03→A3, D04→C4, D05→A4
- **기록 파일**: 시험 시작마다 `main/logs/<날짜_시각>_<시험>.csv` 생성, 감지가 나올 때마다 한 줄씩 바로 추가
  (기록시각·구분(입실/시험 시작/감지/시험 종료)·좌석·수험번호·이름·안경·행동·영상시각·모듈). 실명이 들어가니 외부 공유 금지
- 프론트 수정: `yh-front/script.js` 의 SV_BEHAVIOR(재생 모드 폴링)·감독 화면(영상 재생, 좌석으로 학생 찾기, 서버 박스 표시)만

## CPU 스레드 (12/16)
ultralytics 는 import 될 때 `OMP_NUM_THREADS` 가 비어 있으면 1 로 정한다 → 그 뒤 torch 모델(sj·jh·cj)이 코어 1개로만 돔.
`adapters/threads.py` 를 run_video.py·server.py 맨 위에서 먼저 불러 torch 기본값(물리 코어 수)으로 정해 둠. test3 sj 장당 15초 → 6.7초.

## 알림 시각 alert_sec (12/16)
결과 CSV 에 `alert_sec` 열 추가 = 실시간이라면 경고가 뜨는 순간 (판정이 확정된 시각). `start_sec` 은 확정 뒤 행동 시작으로 거슬러 적은 값.
- cj: 행동이 끝나고 검증까지 마쳐야 기록 → 알림 = 그 순간 (test4 행동 시작부터 중앙값 6.2초, 긴 기울기는 최대 44초 뒤)
- jh: '시작' 알림 순간 (약 2초) / 안경: 3번 연속 확인으로 바뀜 확정 (2초) / sj: 확정 순간 (약 0.7초)
- 재생 서버는 `outputs/<영상>_combined_alert.csv` 를 쓰고 alert_sec 에 맞춰 내보냄 (미래 정보 안 씀).
  test4: `run_video.py --name T1_test4 --modules cj,glasses,jh,sj --glasses-init D01,D02,D03,D04,D05 --out-suffix _alert` (캐시로 2분)
- 시작·끝·행동은 예전 결과와 똑같음 확인 (cj·jh·sj·안경 모두)
- (12/16 저녁) cj 미리 경고: 행동이 끝나기 전에 경고. 기울기 = 시작 확정 순간, 귀 = 시작 확정 + 0.5초 동안 2단계 검증 확률 평균이 기준 이상일 때 (`cj_adapter.EAR_WAIT`).
  끝나고 검증 탈락하면 `<영상>_combined<접미사>_cancelled.csv` 에 '취소된 경고'로 따로 남김 (채점 결과 파일은 그대로).
  개발 영상 부정행위5인: 귀 바로 경고 43% 취소 → 0.5초 대기 3% 취소, 미리 경고 놓침 0. test4 경고 지연 귀 0.8초·기울기 1.1초 (전: 중앙값 6초, 최대 44초)

## 휴대폰 오탐 줄이기 (12/16 밤)
살짝 숙여도 휴대폰 경고가 뜨던 문제. sj 모델 코드는 그대로 두고 통합 쪽에서만 처리.
- **휴대폰 3초 기준** (`sj_adapter.PHONE_MIN_SEC = 3.0`): 3초 안 된 휴대폰 판정은 버림, 경고 시각 = 확정 순간과 시작+3초 중 늦은 쪽.
  test3+4: 경고 12→4건, 맞힌 휴대폰 1/4 그대로. 부정행위5인(sj 학습 영상) 9건 그대로.
- **손 내리고 숙임 (휴대폰 등 의심)** (`adapters/combo.py`, behavior `posture_suspect`, module `cj+jh`):
  같은 좌석에서 jh 손 책상 아래와 cj 깊게 숙임(bow_deep)이 겹치는 구간. 휴대폰이 화면에 안 보여도 의심 자세로 경고.
  run_video.py 에서 cj·jh 를 같이 돌리면 자동으로 추가. test3 1건, test4 2건(3건 중 2건이 실제 부정행위 구간), 5인 0건.
- 기존 `<영상>_combined.csv` 는 새 sj 결과·합친 경고로 갱신 (전 파일: `outputs/_bak_phone/`). 지표: `백엔드_성능지표.xlsx` '휴대폰 기준 강화' 시트

## 종료 후 필기·좌석 겹침 (12/16 밤)
- 종료 후 필기: 판정이 끝나는 순간 서버가 기록 파일에 바로 적고(+ '종료 후 판정' 줄), 영상 시각과 상관없이 프론트로 보냄.
  프론트 촬영 종료는 판정이 끝날 때까지 "종료 후 행동 판정 중…" 으로 기다린 뒤 끝냄 (재생 모드)
- 좌석 겹침: 기본 좌석 영역이 카메라 각도와 안 맞으면 두 사람이 같은 칸에 들어감 (test3: D03·D05 → C4).
  `front_seats.SeatLayout.assign` 이 겹친 사람만 가까운 빈 칸으로 나눔 → test3 D01 C2, D02 A2, D03 C3, D04 A4, D05 C4. 겹치지 않으면 예전과 같음

## 영상 없이 캐시만으로 실행 (12/16 밤, GitHub 공유용)
`run_video.py --cache-only`: 영상을 열지 않고 `cache/meta/<이름>.json`(fps·프레임 수·크기)과 캐시만으로 같은 결과. 모델도 안 불러옴.
- 캐시: `cache/jh`(+ `_scan.pkl` 자리 훑기 결과), `cache/sj`, `cache/sy_glasses`, `cache/cj_verify`(귀 2단계 검증 확률), `cj-dl/cj-eval/cache`(자세·손가락)
- 캐시에 없는 장면이 나오면 `CacheMiss` 로 멈춤 (조용히 다른 결과를 내지 않게)
- 영상으로 한 번 실행하면 새 캐시와 meta 가 저장됨. test3·test4·부정행위5인: 영상 실행 결과 = 캐시만 실행 결과 (alert CSV 완전히 같음, 각 10~20초)
- 채점·보고서 스크립트: `eval/score_all.py`, `eval/make_report_xlsx.py` (프로젝트 폴더를 인자로)
- 프론트 재생(`server.py`)·종료 후 필기·`render_video.py` 는 영상이 있어야 함

## 관리자 화면 '전체 기록' 연결 (12/17)
- 감독 화면에서 시험을 치르면 쌓이는 `logs/*.csv` 를 `admin_log.py` 가 관리자 형식(`dummy/report/events.json` 과 같은 모양)으로 바꿈
- API: `GET /api/exams/events`(전체), `GET /api/exams/{examId}/events`, `.../events.csv`(원본 기록). 시험·고사실마다 가장 최근 기록 파일
- 행동 키: 귀 → earL/earR(상세의 left_ear/right_ear), 기울기 tilt, 자리 비움 away, 손 책상 아래 wrist, 안경 glasses, 두리번 look.
  관리자 표에 칸이 없는 note·pass·phone·write·posture 는 기록(알림 건수·영상 검토 구간)에만. 취소된 경고는 뺌
- 기록 파일에 `고사실`·`행동코드` 열 추가 (감독 화면이 시험 시작 때 고사실을 보냄)
- admin.js: 서버로 열었을 때만 그 시험의 더미 기록을 실제 기록으로 바꿈 (파일로 열면 더미 그대로)
- 서버 행동 이름을 프론트 경고 카드와 같게: 쪽지 사용 · 물건 건네기 · 휴대폰 사용 · 두리번거리기

## 12/17 추가 (통합 규칙 · 화면)

- **휴대폰 확인** (`adapters/combo.py phone_confirm`): sj 휴대폰 경고는 ① 손에 든 휴대폰 검출(`phone_detect.py`, YOLO11n — 결과 `cache/phone/`) 또는 ② 손 책상 아래 + 깊게 숙임 이 있을 때만. 책상 위에 가만히 있는 물건(계산기 등)은 제외
- **자리비움**: 일어서서(사람 박스 1.5배 이상) 사라질 때만, 사라지고 1.5초 뒤 경고. 숙여서 안 보이는 것은 제외. 비어 있는 자리·일어서 있는 동안의 다른 경고는 빼거나 취소
- **물건 건네기 의심** (`passing_suspect`): 옆으로 기울며 그쪽으로 팔을 뻗음
- **좌석**: 감독관이 입실 체크한 좌석에 영상 속 사람을 1:1로 붙임 (`front_seats.py assign_present`)
- **종료 후 작성**: 시험 시작 때 모델을 미리 불러 두고, 자리마다 1초 쌓이는 즉시 경고
- **프론트**: 큰 경고 카드 = 종료 후 작성·쪽지 사용 의심·휴대폰 사용 (두리번·건네기는 목록·머리 위만), 알림 목록에 영상 시각·이유, 좌석 배치도 교사 시점(교탁 아래)
- **관리자**: 감독관 기록(main/logs)을 더미와 따로 '… · 실제 기록' 시험으로 추가, 전체 기록 표에 쪽지·건네기·휴대폰·종료 후 작성·손 내리고 숙임 칸 추가
- **관리자 영상 검토**: '실제 기록' 시험은 실제 녹화 영상(`GET /api/videos/{영상 이름}`)으로 재생, 감지 구간을 누르면 경고 2초 전으로 이동, 전체보기도 같은 영상·같은 위치. 수험자 목록·전체 기록 표는 감독관이 입실 체크한 학생만

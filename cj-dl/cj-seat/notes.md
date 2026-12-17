# cj-seat — 자리(책상 번호) 인식 공통 모듈

모든 행동 감지 기능(몸 기울기, 귀 만지기, 자리 이탈 등)이 **같은 파일**로 책상 번호를 정함
→ 같은 카메라·같은 배치면 어느 기능에서든 같은 학생 = 같은 번호 (D01, D02 ...)

## 위치
```
03. 딥러닝프로젝트(26.12.08-12.18)/
  cj-seat/
    seats.py          ← 공통 모듈 (SeatMap, seat_point)
    notes.md
  cj-inclination/cj-model/predict.py   ← cj-seat/seats.py 를 불러 씀
  cj-ear/cj-model/predict.py           ← cj-seat/seats.py 를 불러 씀
```
- 각 기능 폴더 안에는 자리 인식 코드가 없음 (예전 cj-inclination/cj-model/seats.py, cj-ear common.py 의 SeatMap 삭제)
- cj-leftear / cj-rightear 는 비교용 옛 버전이라 그대로 둠 (자체 SeatMap 사용)

## 불러 쓰는 법 (각 기능의 predict.py)
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cj-seat"))   # cj-xxx/cj-model/ 에서 두 단계 위 = 프로젝트 폴더
from seats import SeatMap

seats = SeatMap(scan_sec=5, match=1.0, out_dir=OUT_DIR, prefix="기능이름")
# 매 프레임
people = [(추적ID, 박스, kp(17,2), conf(17,)), ...]     # YOLO-pose 추적 결과
sids = seats.update(frame, t, people)       # 훑는 중이면 None, 끝나면 {추적ID: 'D01' 또는 None}
if sids is None:
    seats.draw_scanning(show, t, people)    # 'Scanning seats...' 화면
    continue
seats.draw(show, occupied=set(v for v in sids.values() if v))
# sids[추적ID] 가 None 이면 자리 밖 사람(감독관 등) → seats.draw_unseated(show, box), 판정·기록 안 함
# 'r' 키: seats.rescan()  (기존 번호 유지, 새 자리만 추가)
```

## 팀 통합 프로그램(main.py)에서
- SeatMap 을 **1개만** 만들고 `sids` 를 모든 기능에 똑같이 넘김 (기능마다 따로 훑지 않음)
- 폴더를 한 곳에 모아도 `seats.py` 가 main.py 와 같은 폴더에 있으면 `from seats import SeatMap` 으로 바로 됨

## 규칙
- 시작 후 scan_sec 초 동안 사람 위치를 모아, 전체 프레임의 40% 이상 같은 곳에 보인 위치 = 자리 (지나가는 사람 제외)
- 번호: 화면 아래(앞줄)부터 한 줄씩, 줄 안에서는 왼쪽부터
- 사람 위치 = 어깨 가운데, 크기 = 어깨너비 × 1.5 (고개 숙여도 덜 움직임). 어깨가 안 보이면 두 귀로 대체
- 어깨·귀가 모두 안 보이는 검출은 자리 후보에서 제외 (12/11: 화면 끝에 다리만 보인 사람, 책상 다리 오검출이 가짜 자리가 되던 문제)
- 실행 중: 자리 크기 × match 안의 가장 가까운 사람 1명을 그 자리에 배정. 추적 ID가 바뀌어도 같은 자리면 같은 번호
- 자리 확정 시 `<out_dir>/seats/<prefix>_<시각>.jpg/.json` 저장 (번호가 어느 책상인지 확인용)

## 검증 (12/11)
- 같은 영상(2명)에서 cj-ear, cj-inclination 모두 D01 = 앞쪽 여학생, D02 = 뒤쪽 남학생 (예전엔 귀=머리 기준, 기울기=어깨 기준이라 번호가 달라질 수 있었음)
- 감지 횟수는 바꾸기 전과 같음 (귀: D01 오른쪽 4 / D02 왼쪽 4·오른쪽 3, 기울기: 6 / 12)

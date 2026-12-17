# sy-DL 웹캠 테스트

GitHub에서 ZIP을 받았다면 압축을 풀고 `sy-model`과 `webcam`이 들어 있는 폴더에서 PowerShell을 연다.
웹캠 테스트에는 저장소에 있는 학습 가중치를 사용하며 학습용 사진이나 영상은 필요하지 않다.

## 최초 설치

Windows에서 Python 3.13과 Windows Python Launcher를 설치한 뒤, 프로젝트 폴더에서 다음 명령을 한 번 실행한다.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

스크립트는 `.venv`를 만들고 두 웹캠에 필요한 패키지를 설치한다. InsightFace의 SCRFD 10G와 2.5G를 받아 SHA256을 확인한 뒤 `%LOCALAPPDATA%\sy-DL\research-models\`에 저장한다. 정상 파일이 이미 있으면 재사용한다. [InsightFace 공식 배포](https://github.com/deepinsight/insightface/releases/tag/v0.7) · [가중치 사용 조건](https://github.com/deepinsight/insightface#license)

## 안경 착용과 상태 변화

```powershell
.\.venv\Scripts\python.exe -X utf8 .\webcam\test.py
```

사람별 착용 상태와 최근 착용·벗음 시각을 표시한다. 벗음은 착용 점수 0.20 이하의 유효 관측이 3초 이내에 세 번 들어오면 확정한다.
두 SCRFD 가중치가 기본 위치에 있으면 SCRFD 10G와 2.5G를 사용한다. 가중치를 준비하기 전에도 패키지가 설치되어 있으면 저장소의 YuNet 검출기로 실행된다.

## 필기 여부

```powershell
.\.venv\Scripts\python.exe -X utf8 .\webcam\test_writing_efficientnet.py
```

두 웹캠 프로그램의 기본 카메라 번호는 `0`이다. 다른 카메라는 `--camera 1` 등으로 지정한다. `Q` 또는 `Esc`로 종료한다.

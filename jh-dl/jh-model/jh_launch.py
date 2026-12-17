"""
바탕화면 실행 파일(시험감독 실행/*.bat)이 부르는 실행기

    python jh_launch.py me        각도 맞추고 녹화 (나만 판정, 모자이크 없음)
    python jh_launch.py quick     지난 자리 그대로 바로 녹화 (나만)
    python jh_launch.py collect_touch  학습용 녹화 2번 옷 만지기
    python jh_launch.py collect_desk   학습용 녹화 3번 책상 밑 손 (높은 각도)
    python jh_launch.py multi     보이는 사람마다 자리 만들고 모두 판정
    python jh_launch.py result    가장 최근 결과 창 + 결과 폴더
    python jh_launch.py trim      가장 최근 녹화에서 앞부분 빼고 결과 보기
    python jh_launch.py latest    가장 최근 녹화본 + 결과 창
    python jh_launch.py pick      녹화본 골라서 영상 + 결과 창
"""

import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
PY = [sys.executable, "-P", "-W", "ignore"]
ENV = {**os.environ, "PYTHONPATH": HERE, "PYTHONIOENCODING": "utf-8"}
END = "끝낼 때: 감독 창을 누르고 q  (안 되면 Esc 또는 창 X)"


def run(*args):
    return subprocess.call(PY + list(args), env=ENV)


def banner(*lines):
    print("=" * 50)
    for ln in lines:
        print(" " + ln)
    print("=" * 50)


def pick_cam():
    """연결된 웹캠 찾기. 2개 이상이면 번호를 고름 (Enter = 마지막 번호, 보통 새로 꽂은 USB 캠)"""
    os.environ["OPENCV_LOG_LEVEL"] = "FATAL"  # 없는 캠 번호 오류 메시지 숨김
    os.environ["OPENCV_VIDEOIO_PRIORITY_OBSENSOR"] = "0"
    import cv2
    found = []
    for i in range(4):
        c = cv2.VideoCapture(i)
        ok = c.isOpened() and c.read()[0]
        c.release()
        if ok:
            found.append(i)
    if len(found) <= 1:
        return str(found[0]) if found else "0"
    print("연결된 웹캠: " + ", ".join(f"{i}번" for i in found) + "  (0번 = 보통 노트북 내장 캠)")
    a = input(f"쓸 캠 번호 (그냥 Enter = {found[-1]}번) : ").strip()
    return a if a.isdigit() and int(a) in found else str(found[-1])


def seats_then_monitor(setup_args, monitor_args):
    if os.path.exists("seating.csv"):
        os.remove("seating.csv")
    cam = pick_cam()
    if run("jh_seat_setup.py", "--source", cam, *setup_args) != 0:
        return
    run("jh_exam_monitor.py", "--source", cam, "--seats", "seats.json", *monitor_args)  # 12/12: 기본이 '자리 훑기'로 바뀌어서 직접 지정
    print("\n결과와 녹화는 jh-model\\results 폴더에 있어요.")


def videos():
    return sorted(glob.glob(os.path.join("results", "video_*.mp4")), key=os.path.getmtime)


def open_video_and_result(v):
    stamp = os.path.basename(v)[len("video_"):-len(".mp4")]
    print(f"녹화: {os.path.basename(v)}")
    os.startfile(os.path.abspath(v))
    if os.path.exists(os.path.join("results", f"summary_{stamp}.json")):
        print("결과 창은 아무 키나 누르거나 X 로 닫으세요.")
        run("jh_show_result.py", stamp)
    else:
        print("이 녹화의 결과 파일이 없어요.")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "me":
        banner("1) angle 창: 각도 맞추고 Enter", "2) 감독 화면: 녹화 시작 (나만 판정, 모자이크 없음)", "3) " + END)
        seats_then_monitor(["--empty", "4", "--live", "--no-blur"], ["--only-me"])
    elif mode == "quick":
        banner("지난번에 맞춘 자리 그대로 바로 녹화 (나만 판정, 모자이크 없음)",
               "노트북이나 의자를 옮겼으면 1번 파일을 쓰세요.", END)
        run("jh_exam_monitor.py", "--source", pick_cam(), "--seats", "seats.json", "--only-me")
        print("\n결과와 녹화는 jh-model\\results 폴더에 있어요.")
    elif mode == "multi":
        banner("처음 5초 동안 자리를 훑고(팀 공통 자리 인식) 모두 판정 (모자이크 없음)",
               "1) 처음 5초: 모두 앉아서 팔을 책상 위에 올려 두세요 (평소 자세·책상 색을 배움)",
               "2) 그다음 자동으로 판정·녹화 시작", "3) " + END)
        if os.path.exists("seating.csv"):
            os.remove("seating.csv")
        run("jh_exam_monitor.py", "--source", pick_cam())  # 12/12: --seats 없이 = 자리 먼저 훑기
        print("\n결과와 녹화는 jh-model\\results 폴더에 있어요.")
    elif mode == "result":
        print("가장 최근 결과 창을 띄워요. (아무 키나 누르거나 X 로 닫기)")
        run("jh_show_result.py")
        os.startfile(os.path.abspath("results"))
    elif mode == "trim":
        print("가장 최근 녹화에서, 시험을 시작한 녹화 시간을 넣으면 그 전 부분을 빼고 다시 셉니다.")
        sec = input("몇 초부터 시작했나요? (예: 10 또는 1:05) : ").strip()
        files = [f for f in glob.glob(os.path.join("results", "summary_*.json")) if "_from" not in f]
        if not files:
            print("결과가 없어요.")
            return
        stamp = os.path.basename(max(files, key=os.path.getmtime))[len("summary_"):-len(".json")]
        if run("jh_trim.py", stamp, "--from", sec) == 0:
            n = int(float(sec.split(":")[0]) * 60 + float(sec.split(":")[1])) if ":" in sec else int(float(sec))
            run("jh_show_result.py", f"{stamp}_from{n}")
    elif mode == "latest":
        vs = videos()
        if not vs:
            print("녹화본이 없어요.")
            return
        open_video_and_result(vs[-1])
    elif mode == "pick":
        vs = videos()
        if not vs:
            print("녹화본이 없어요.")
            return
        print("녹화본 목록 (맨 아래가 가장 최근)")
        for i, v in enumerate(vs, 1):
            print(f"  {i:>2}) {os.path.basename(v)}")
        pick = input("볼 번호를 입력하세요 : ").strip()
        if not pick.isdigit() or not 1 <= int(pick) <= len(vs):
            print("번호가 없어요.")
            return
        open_video_and_result(vs[int(pick) - 1])
    elif mode in ("collect_touch", "collect_desk"):
        which = mode.split("_")[1]
        what = {"touch": "2번 옷 만지기 (목 → 어깨 → 팔 → 상반신), 행동 10개",
                "desk": "3번 책상 밑 손 + 배꼽 아래 (카메라를 높은 곳에), 행동 7개"}[which]
        banner("학습용 녹화: " + what,
               "화면 위 안내대로 행동하면 정답이 자동으로 같이 저장돼요",
               "Enter 시작 / Space 멈춤·계속 / r 방금 행동 다시 / n 건너뛰기 / q 끝내기")
        run("jh_collect.py", "--source", pick_cam(), "--set", which)
        print("\n저장 위치: jh-model\\results\\collect")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

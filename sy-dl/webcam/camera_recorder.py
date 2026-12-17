"""원본 카메라 영상을 저장하면서 미리보기에는 최신 프레임을 전달한다."""

from datetime import datetime
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition, Event, Thread
from time import monotonic

import cv2


OUTPUTS = Path(__file__).resolve().parent / "outputs"


class RecordingCamera:
    def __init__(self, camera_index, output_dir=None):
        self.camera_index = camera_index
        self.output_dir = OUTPUTS if output_dir is None else output_dir
        self.stop = Event()
        self.ready = Condition()
        self.latest = None
        self.error = None
        self.finished = False
        self.worker = Thread(target=self._capture, name="webcam-recording")

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.worker.join()
        if exc is None and self.error is not None:
            raise self.error

    def read(self):
        with self.ready:
            self.ready.wait_for(lambda: self.latest is not None or self.finished)
            if self.error is not None:
                raise self.error
            if self.latest is None:
                raise OSError("카메라 영상이 종료됐습니다.")
            latest, self.latest = self.latest, None
            return latest

    def _capture(self):
        try:
            self._record()
        except Exception as error:
            self.error = error
        finally:
            with self.ready:
                self.finished = True
                self.ready.notify_all()

    def _record(self):
        camera = cv2.VideoCapture(self.camera_index)
        try:
            if not camera.isOpened():
                raise OSError(f"웹캠 {self.camera_index}번을 열 수 없습니다. 다른 앱의 카메라 사용 여부를 확인하세요.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            fps = camera.get(cv2.CAP_PROP_FPS)
            fps = fps if isfinite(fps) and 5 <= fps <= 60 else 30.0
            ok, frame = camera.read()
            if not ok or frame is None:
                raise OSError("카메라 프레임을 읽을 수 없습니다.")
            self._save_frames(camera, fps, frame)
        finally:
            camera.release()

    def _save_frames(self, camera, fps, first_frame):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with NamedTemporaryFile(dir=self.output_dir, prefix=f"webcam_{stamp}_",
                                suffix=".partial.mp4", delete=False) as file:
            partial = Path(file.name)
        target = partial.with_name(partial.name.replace(".partial.mp4", ".mp4"))
        writer = None
        written = 0
        try:
            height, width = first_frame.shape[:2]
            writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise OSError(f"MP4 녹화 파일을 열 수 없습니다: {partial}")
            print(f"녹화 시작: {target}", flush=True)
            frame = previous = first_frame
            start = now = monotonic()
            next_slot = 0
            while True:
                if frame.shape != first_frame.shape:
                    raise OSError("카메라 해상도가 녹화 중 변경됐습니다.")
                slot = round((now - start) * fps)
                if slot >= next_slot:
                    # 짧은 카메라 지연을 보정해 파일의 재생 시간이 실제 촬영 시간에 가깝게 유지된다.
                    for _ in range(min(slot - next_slot, round(fps))):
                        writer.write(previous)
                    writer.write(frame)
                    written += 1
                    next_slot = slot + 1
                previous = frame
                with self.ready:
                    self.latest = (frame, now)
                    self.ready.notify()
                if self.stop.is_set():
                    break
                ok, frame = camera.read()
                now = monotonic()
                if not ok or frame is None:
                    if self.stop.is_set():
                        break
                    raise OSError("녹화 중 카메라 신호가 끊겼습니다.")
        finally:
            if writer is not None:
                writer.release()
            if written:
                partial.replace(target)
                print(f"녹화 저장: {target}", flush=True)
            else:
                partial.unlink(missing_ok=True)

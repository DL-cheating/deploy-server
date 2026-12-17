"""검토 도구가 기록하는 영상 구간별 정답 CSV."""

import csv
import os
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile


FIELDS = ("video", "start_sec", "end_sec", "expected", "x", "y", "track_id")


@dataclass(frozen=True)
class Target:
    x: float
    y: float
    track_id: int | None


@dataclass(frozen=True)
class Correction:
    video: str
    start: float
    end: float
    expected: int
    target: Target


def video_key(video, csv_path):
    try:
        return Path(os.path.relpath(video.resolve(), csv_path.resolve().parent)).as_posix()
    except ValueError:  # Windows에서 드라이브가 다른 경우
        return video.resolve().as_posix()


def read_corrections(path):
    try:
        file = path.open(newline="", encoding="utf-8-sig")
    except FileNotFoundError:
        return []
    with file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"학습용 CSV의 헤더를 확인하세요: {path}")
        return [
            Correction(row["video"], float(row["start_sec"]), float(row["end_sec"]), int(row["expected"]),
                       Target(float(row["x"]), float(row["y"]), int(row["track_id"]) if row["track_id"] else None))
            for row in reader
        ]


def existing_target(corrections, target):
    targets = {item.target for item in corrections}
    closest = sorted(targets, key=lambda old: (abs(old.x - target.x) + abs(old.y - target.y), old.x, old.y))
    for old in closest:
        if target.track_id is not None and target.track_id == old.track_id:
            return old
    return next((old for old in closest if abs(old.x - target.x) <= .035
                 and abs(old.y - target.y) <= .075), target)


def overlay_correction(corrections, new):
    updated = []
    for old in corrections:
        same_person = old.video == new.video and (old.target.x, old.target.y) == (new.target.x, new.target.y)
        if not same_person or old.end <= new.start or new.end <= old.start:
            updated.append(old)
            continue
        if old.start < new.start:
            updated.append(replace(old, end=new.start))
        if new.end < old.end:
            updated.append(replace(old, start=new.end))
    updated.append(new)
    return sorted(updated, key=lambda item: (item.video, item.start, item.target.x, item.target.y))


@contextmanager
def lock_csv(path):
    # 두 검토 창이 같은 CSV에 기록해도 읽기→수정→교체가 한 번씩 끝나도록 한다.
    with path.with_suffix(path.suffix + ".lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def save_correction(path, correction):
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock_csv(path):
        old = read_corrections(path)
        target = existing_target([item for item in old if item.video == correction.video], correction.target)
        saved = replace(correction, target=target)
        rows = overlay_correction(old, saved)
        tmp = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8-sig", newline="", delete=False)
        try:
            with tmp as file:
                writer = csv.writer(file)
                writer.writerow(FIELDS)
                for item in rows:
                    writer.writerow((item.video, f"{item.start:.6f}", f"{item.end:.6f}", item.expected,
                                     f"{item.target.x:.6f}", f"{item.target.y:.6f}", item.target.track_id))
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return saved, rows

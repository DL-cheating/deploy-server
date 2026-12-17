"""관리자가 설정한 정보의 서버 저장소 (12/17) — 관리자 화면이 저장하고 감독관 화면이 읽는다.

    main/data/<이름>.json   저장된 값 (실명·연락처가 들어가므로 저장소에 올리지 않음)
    없으면 yh-front/dummy 의 기본 데이터 (처음 한 번 관리자가 저장할 때까지)

이름:
    exams     시험 목록            [{examId, title, datetime, site, siteShort, room, rooms, scoreReleaseAt, ...}]
    codes     감독관·관리자 코드   [{code, role, name, examId, room, phone, gender}]
    rosters   고사실별 수험자 명단 [{examId, room, examinees: [{seat, name, examNo, gender, birth, school, phone}]}]
    seatmaps  웹캠 좌석 영역       [{examId, columns, rows, area}]
    marks     수험생별 확인 표시   [{examId, examNo, status: "check"(확인필요) | "ok"(이상없음)}]  감독관·관리자 표가 같이 씀

API (server.py): GET /api/data/<이름> → 값 / POST /api/data/<이름> (본문 = 전체 목록) → 저장
"""
import json
import os
import threading
from pathlib import Path

import paths

DATA = paths.MAIN / "data"
DUMMY = paths.PROJECT / "yh-front" / "dummy"
NAMES = ("exams", "codes", "rosters", "seatmaps", "marks")
_lock = threading.Lock()


def _dummy(name):
    def rd(p):
        return json.load(open(DUMMY / p, encoding="utf-8"))
    if name == "exams":
        return rd("exam/exams.json")
    if name == "codes":
        return rd("code/codes.json")
    if name == "seatmaps":
        return rd("camera/seat-map.json")
    if name == "marks":
        return []
    out = []                                                # rosters: 시험마다 파일 하나
    for p in sorted((DUMMY / "examinee").glob("student*.json")):
        out += json.load(open(p, encoding="utf-8"))
    return out


def load(name):
    if name not in NAMES:
        raise KeyError(name)
    f = DATA / f"{name}.json"
    with _lock:
        if f.exists():
            return json.load(open(f, encoding="utf-8"))
    return _dummy(name)


def save(name, value):
    if name not in NAMES:
        raise KeyError(name)
    if not isinstance(value, list):
        raise ValueError("목록(JSON 배열)이어야 합니다")
    DATA.mkdir(exist_ok=True)
    f = DATA / f"{name}.json"
    tmp = f.with_suffix(".tmp")
    with _lock:
        json.dump(value, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        os.replace(tmp, f)                                  # 쓰는 도중 읽어도 깨진 파일을 안 보게
    return len(value)

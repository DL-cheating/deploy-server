"""exam_api 의 자리 배정 · 확정 규칙 점검 (가짜 모델 사용, 가중치 필요 없음):  .venv/bin/python sj-model/src/inference/test_exam_api.py"""
import numpy as np
from exam_api import ExamBackend

F = np.zeros((1080, 1920, 3), np.uint8)
A, B = (100, 100, 400, 500, 1), (900, 100, 1200, 500, 1)


class Det:
    def __init__(self): self.b = [A, B]
    def boxes(self, im): return self.b


class Eng:
    def __init__(self): self.lab = {}          # 박스 왼쪽 x → 클래스 번호
    def probs_batch(self, pairs): return [np.eye(5)[self.lab.get(b[0], 0)] for _, b in pairs]


def new():
    d, e = Det(), Eng()
    return ExamBackend("final_v3", e, d), d, e


def run(be, t, n, dt=0.3):
    for _ in range(n):
        t = round(t + dt, 3)
        s = be.process(F, t)
    return t, {p["person"]: p for p in s["people"]}


# 1) 신호가 없으면 우리 모델만으로 확정, 다른 사람에게 번지지 않음
be, d, e = new(); t, p = run(be, 0, 3)
assert len(p) == 2 and all(not q["warnings"] for q in p.values())
e.lab = {100: 4}; t, p = run(be, t, 5); e.lab = {}; t, p = run(be, t, 8)
assert p[1]["phone_use"] == 1 and p[2]["phone_use"] == 0 and p[1]["warnings"] == ["휴대폰 사용이 의심됩니다."]
# 2) 두리번은 구간마다 1회, 한 구간 안에서는 늘지 않음
for k in (1, 2):
    e.lab = {900: 3}; t, p = run(be, t, 10); e.lab = {}; t, p = run(be, t, 8)
    assert p[2]["looking_around"] == k
# 3) 박스 순서가 바뀌어도 같은 번호, 안 보이면 visible=False
d.b = [B, A]; t, p = run(be, t, 1); assert p[1]["box"][0] == 100
d.b = [A]; t, p = run(be, t, 1); assert not p[2]["visible"] and p[2]["looking_around"] == 2
# 4) 신호가 연결되면: 우리 모델만 경고 → 확인 필요, 함께 나오면 확정
be, d, e = new(); t, p = run(be, 0, 3); be.signals(1, dict(wrist_off_desk=0, body_tilt=0))
e.lab = {100: 1}; t, p = run(be, t, 5); assert p[1]["note"] == 0 and p[1]["check"] == ["note"]
be.signals(1, dict(wrist_off_desk=1)); t, p = run(be, t, 1); assert p[1]["note"] == 1 and p[1]["check"] == []
# 5) 확정되지 않은 채 끝나면 사라짐
be, d, e = new(); t, p = run(be, 0, 3); be.signals(1, dict(body_tilt=0))
e.lab = {100: 3}; t, p = run(be, t, 5); e.lab = {}; t, p = run(be, t, 14); assert p[1]["looking_around"] == 0 and p[1]["check"] == []
# 6) 자리 비움이면 판정하지 않음, 종료 후 작성은 외부 신호로만 1
be, d, e = new(); t, p = run(be, 0, 3); be.signals(1, dict(absent=1)); e.lab = {100: 4}; t, p = run(be, t, 6)
assert p[1]["phone_use"] == 0 and p[1]["post_exam_writing"] == 0
be.signals(1, dict(post_exam_writing=1)); assert be.state()["people"][0]["post_exam_writing"] == 1
# 7) 시각이 되돌아가거나 모르는 신호면 오류, reset 후에는 처음부터
for f in (lambda: be.process(F, 0), lambda: be.signals(1, dict(x=1)), lambda: be.signals(99, {})):
    try: f()
    except ValueError: pass
    else: raise AssertionError
assert be.reset()["people"] == []; be.process(F, 0)
# 8) 한 사람에게 겹친 박스가 나와도 한 명
be, d, e = new(); d.b = [A, B, (110, 110, 400, 330, 1)]; t, p = run(be, 0, 4); assert sorted(p) == [1, 2]
print("모두 통과")

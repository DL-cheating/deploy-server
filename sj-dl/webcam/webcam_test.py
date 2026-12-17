#!/usr/bin/env python3
"""웹캠 기반 실시간 행동 분류 테스트 (EXP 07) — 모델의 정성 평가와 실시간 동작 검증용.

실행 (sj-dl_v0/ 에서):
    .venv/bin/python webcam/webcam_test.py                 # MacBook 내장 카메라, 브라우저가 자동으로 열림
    .venv/bin/python webcam/webcam_test.py --source 1      # 다른 카메라 번호
    .venv/bin/python webcam/webcam_test.py --source 영상.mov   # 영상 파일로 동작 확인 (실시간 속도로 반복 재생)

화면: 실시간 영상(사람 박스) · 모델 입력 크롭 · 현재 예측 · 5개 클래스 확률 · 쪽지/건네기/휴대폰 0·1 · 두리번거리기 누적 횟수
조작: 모델 선택(models.json) · 판정 규칙/임계값 · 안정화 시간 · 초기화 · 실제 수행 행동 입력(예측과 비교) · 로그 저장
로그: webcam/logs/session_<시각>/ frames.csv(추론 1회 = 1행), events.csv(행동 시작/종료), summary.json

파이프라인은 평가 코드와 동일: 사람 검출(Faster R-CNN R50-FPN v2) → 크롭 → 분류 → (이동평균 → 판정 → 행동 구간 상태 기계).
출력은 부정행위 확정이 아니라 '관찰된 행동' 탐지 결과이다. 웹캠 결과는 독립 평가셋 결과와 별도로 기록한다.
"""
import argparse
import collections
import csv
import datetime
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SJ = os.path.normpath(os.path.join(HERE, "..", "sj-model"))
sys.path.insert(0, os.path.join(SJ, "src"))
from project_paths import R  # noqa: E402
from common_v3 import ALL_CLASSES, KO, WARN, Engine, PersonDetector, apply_bias, decide  # noqa: E402
from temporal_v3 import BehaviorTracker  # noqa: E402

BOX_COLOR = {"normal": (120, 190, 90), "note": (0, 190, 240), "passing": (220, 90, 200), "looking_around": (240, 160, 40),
             "phone_use": (70, 70, 240)}


def now_str():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


class App:
    def __init__(self, a):
        self.a = a
        with open(R(os.path.join(HERE, a.models)), encoding="utf-8") as fp:
            self.specs = collections.OrderedDict((s["key"], s) for s in json.load(fp))
        self.member_cache, self.engines = {}, {}
        self.lock = threading.RLock()
        self.cfg = dict(det_interval=1.0, mirror=a.mirror, smooth_s=1.0, min_on_s=1.0, min_off_s=1.0)
        self.tracker = BehaviorTracker()
        self.set_model(a.model if a.model in self.specs else next(iter(self.specs)), init=True)
        self.frame, self.frame_id = None, 0
        self.view_jpg = self.crop_jpg = None
        self.box, self.box_label = None, "normal"
        self.state = dict(status="카메라 준비 중")
        self.gt, self.gt_since = None, None
        self.running = True
        self.cam_fps = 0.0
        self.t0 = time.time()
        self.log_fp = self.ev_fp = None
        self.new_log()
        self.reset_stats()

    # ------------------------------------------------------------------ 설정
    def set_model(self, key, init=False):
        s = self.specs[key]
        with self.lock:
            self.cfg.update(model=key, mode=s.get("mode", "argmax"), bias=float(s.get("normal_bias", 0.0)),
                            thr={c: float((s.get("thresholds") or {}).get(c, 0.5)) for c in WARN})
            for k in ("smooth_s", "min_on_s", "min_off_s"):
                if k in s:
                    self.cfg[k] = float(s[k])
            self.apply_cfg()
            if not init:
                self.reset_stats(reason=f"model={key}")

    def apply_cfg(self):
        t, c = self.tracker, self.cfg
        t.mode, t.bias, t.thr = c["mode"], c["bias"], dict(c["thr"])
        t.smooth_s, t.min_on_s, t.min_off_s = c["smooth_s"], c["min_on_s"], c["min_off_s"]

    def reset_stats(self, reason="reset"):
        with self.lock:
            self.tracker.reset()
            self.gt_stats = {c: dict(n=0, correct=0, pred=collections.Counter()) for c in ALL_CLASSES}
            self.gt_segments = collections.Counter()
            if self.gt:
                self.gt_segments[self.gt] += 1
            self.n_infer = 0
            self.write_event(reason, "RESET")

    def set_gt(self, g):
        with self.lock:
            g = g if g in ALL_CLASSES else None
            if g != self.gt:
                self.gt = g
                if g:
                    self.gt_segments[g] += 1
                self.write_event(f"gt={g}", "GT")

    # ------------------------------------------------------------------ 로그
    def new_log(self):
        with self.lock:
            self.close_log()
            self.log_dir = os.path.join(HERE, "logs", f"session_{now_str()}")
            os.makedirs(self.log_dir, exist_ok=True)
            self.log_fp = open(os.path.join(self.log_dir, "frames.csv"), "w", newline="", encoding="utf-8-sig")
            self.log_w = csv.writer(self.log_fp)
            self.log_w.writerow(["time", "t_s", "model", "mode", "normal_bias"] + [f"thr_{c}" for c in WARN]
                                + ["smooth_s", "min_on_s", "min_off_s", "person_found"]
                                + [f"p_{c}" for c in ALL_CLASSES] + [f"s_{c}" for c in ALL_CLASSES]
                                + ["frame_label", "label", "active", "out_note", "out_passing", "out_phone_use",
                                   "looking_around_count", "gt", "match", "det_ms", "cls_ms", "infer_fps"])
            self.ev_fp = open(os.path.join(self.log_dir, "events.csv"), "w", newline="", encoding="utf-8-sig")
            self.ev_w = csv.writer(self.ev_fp)
            self.ev_w.writerow(["time", "t_s", "kind", "detail", "model", "gt"])

    def write_event(self, detail, kind):
        if getattr(self, "ev_fp", None):
            self.ev_w.writerow([datetime.datetime.now().isoformat(timespec="milliseconds"), f"{time.time() - self.t0:.2f}",
                                kind, detail, self.cfg.get("model"), self.gt or ""])
            self.ev_fp.flush()

    def summary(self):
        with self.lock:
            st = {}
            for c, v in self.gt_stats.items():
                if v["n"]:
                    st[c] = dict(frames=v["n"], frame_accuracy=round(v["correct"] / v["n"], 4), predicted=dict(v["pred"]),
                                 actual_segments=self.gt_segments[c], predicted_segments=self.tracker.counts.get(c))
            return dict(kind="webcam_test (독립 평가셋 결과와 별도)", log_dir=self.log_dir, model=self.cfg["model"],
                        model_label=self.specs[self.cfg["model"]]["label"], config={k: v for k, v in self.cfg.items()},
                        outputs=self.tracker.outputs(), counts=dict(self.tracker.counts), events=self.tracker.events,
                        by_actual_behavior=st, n_inferences=self.n_infer, saved=datetime.datetime.now().isoformat(timespec="seconds"))

    def close_log(self):
        if getattr(self, "log_fp", None):
            with open(os.path.join(self.log_dir, "summary.json"), "w", encoding="utf-8") as fp:
                json.dump(self.summary(), fp, ensure_ascii=False, indent=1, default=str)
            self.log_fp.close()
            self.ev_fp.close()
            self.log_fp = self.ev_fp = None

    # ------------------------------------------------------------------ 추론 스레드
    def infer_loop(self):
        det = PersonDetector()
        last_id, last_det, box, det_ms = -1, -1e9, None, 0.0
        cls_ema, fps_ema, t_prev = None, None, None
        while self.running:
            with self.lock:
                fid, frame, key = self.frame_id, self.frame, self.cfg["model"]
            if frame is None or fid == last_id:
                time.sleep(0.004)
                continue
            last_id = fid
            if key not in self.engines:
                self.state = dict(self.state, status=f"모델 불러오는 중: {self.specs[key]['label']}")
                try:
                    self.engines[key] = Engine(self.specs[key], cache=self.member_cache)
                except Exception as e:  # 아직 학습되지 않은 모델 등
                    self.state = dict(self.state, status=f"모델을 불러올 수 없음: {e}")
                    time.sleep(1.0)
                    continue
            eng = self.engines[key]
            im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t = time.time()
            if eng.need_crop and t - last_det >= self.cfg["det_interval"]:
                td = time.perf_counter()
                box = det.choose(det.boxes(im), *im.size)
                det_ms = (time.perf_counter() - td) * 1000
                last_det = t
            tc = time.perf_counter()
            p = eng.probs(im, box if eng.need_crop else None)
            cls_ms = (time.perf_counter() - tc) * 1000
            cls_ema = cls_ms if cls_ema is None else 0.8 * cls_ema + 0.2 * cls_ms
            crops = eng.input_images(im, box if eng.need_crop else None)
            with self.lock:
                if key != self.cfg["model"]:
                    continue
                c = self.cfg
                r = self.tracker.update(t - self.t0, p)
                frame_lab = ALL_CLASSES[int(decide(p, c["mode"], c["bias"], c["thr"]))]
                lab, sm = r["label"], r["smooth"]
                for cname in r["started"]:
                    self.write_event(cname, "START")
                for cname in r["ended"]:
                    self.write_event(cname, "END")
                if t_prev is not None:
                    f = 1.0 / max(t - t_prev, 1e-6)
                    fps_ema = f if fps_ema is None else 0.9 * fps_ema + 0.1 * f
                t_prev = t
                self.n_infer += 1
                match = ""
                if self.gt:
                    g = self.gt_stats[self.gt]
                    g["n"] += 1
                    g["correct"] += int(lab == self.gt)
                    g["pred"][lab] += 1
                    match = int(lab == self.gt)
                out = self.tracker.outputs()
                active = [k for k, v in self.tracker.active.items() if v]
                self.log_w.writerow([datetime.datetime.now().isoformat(timespec="milliseconds"), f"{t - self.t0:.3f}", key, c["mode"],
                                     c["bias"]] + [c["thr"][k] for k in WARN] + [c["smooth_s"], c["min_on_s"], c["min_off_s"],
                                                                                  int(box is not None)]
                                    + [f"{v:.4f}" for v in p] + [f"{v:.4f}" for v in sm]
                                    + [frame_lab, lab, "|".join(active), out["note"], out["passing"], out["phone_use"],
                                       out["looking_around_count"], self.gt or "", match, f"{det_ms:.1f}", f"{cls_ms:.1f}",
                                       f"{fps_ema or 0:.1f}"])
                if self.n_infer % 20 == 0:
                    self.log_fp.flush()
                self.box, self.box_label = box, lab
                gts = {k: dict(n=v["n"], acc=(v["correct"] / v["n"] if v["n"] else None), seg=self.gt_segments[k],
                               pred_seg=self.tracker.counts.get(k), pred=dict(v["pred"]))
                       for k, v in self.gt_stats.items() if v["n"] or self.gt_segments[k]}
                self.state = dict(
                    status="동작 중" if (box is not None or not eng.need_crop) else "사람 미검출 — 화면 전체로 분류 중",
                    model=key, model_label=self.specs[key]["label"], cfg=dict(c), label=lab, label_ko=KO[lab],
                    frame_label=frame_lab, probs=[round(float(v), 4) for v in apply_bias(p, 0)],
                    smooth=[round(float(v), 4) for v in sm], active=active, outputs=out, counts=dict(self.tracker.counts),
                    events=[dict(label=e["label"], start=round(e["start"], 1), end=None if e["end"] is None else round(e["end"], 1))
                            for e in self.tracker.events[-8:]],
                    gt=self.gt, gt_stats=gts, infer_fps=round(fps_ema or 0, 1), cam_fps=round(self.cam_fps, 1),
                    det_ms=round(det_ms, 1), cls_ms=round(cls_ema, 1), img=eng.members[0].img,
                    n=self.n_infer, log_dir=os.path.relpath(self.log_dir, os.path.dirname(HERE)), t=round(t - self.t0, 1))
            # 모델 입력 크롭 미리보기 (dual 이면 두 뷰를 나란히)
            th = [np.asarray(v.resize((max(1, round(v.size[0] * 240 / v.size[1])), 240))) for v in crops]
            cj = cv2.imencode(".jpg", cv2.cvtColor(np.hstack(th), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
            self.crop_jpg = cj

    # ------------------------------------------------------------------ 카메라 (메인 스레드)
    def capture_loop(self):
        a = self.a
        is_file = not str(a.source).isdigit()
        cap = cv2.VideoCapture(a.source) if is_file else cv2.VideoCapture(int(a.source), cv2.CAP_AVFOUNDATION)
        if not is_file:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not cap.isOpened():
            print("\n[오류] 카메라를 열 수 없습니다.\n"
                  "  · 시스템 설정 → 개인정보 보호 및 보안 → 카메라 에서 이 터미널(또는 Visual Studio Code)을 허용한 뒤 다시 실행하세요.\n"
                  "  · 다른 앱이 카메라를 쓰고 있으면 종료하세요.  · 다른 카메라는 --source 1 처럼 번호를 바꿔 보세요.\n")
            self.running = False
            return
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        t_last, n, t_fps, fails = time.time(), 0, time.time(), 0
        while self.running:
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                fails += 1
                if fails > 50:
                    print("[오류] 카메라 프레임을 읽지 못했습니다.")
                    self.running = False
                time.sleep(0.05)
                continue
            fails = 0
            if is_file:
                dt = 1.0 / src_fps - (time.time() - t_last)
                if dt > 0:
                    time.sleep(dt)
                t_last = time.time()
            if max(frame.shape[:2]) > 1280:
                s = 1280 / max(frame.shape[:2])
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if self.cfg["mirror"] and not is_file:
                frame = cv2.flip(frame, 1)   # 거울 모드: 분류에도 좌우 반전된 화면이 들어감 (학습 증강에 좌우 반전 포함)
            with self.lock:
                self.frame, self.frame_id = frame, self.frame_id + 1
                box, lab = self.box, self.box_label
            show = frame.copy()
            if box is not None:
                cv2.rectangle(show, (box[0], box[1]), (box[2], box[3]), BOX_COLOR[lab], 3)
                cv2.putText(show, lab, (box[0] + 6, max(24, box[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, BOX_COLOR[lab], 2)
            if show.shape[1] > 960:
                show = cv2.resize(show, (960, round(show.shape[0] * 960 / show.shape[1])), interpolation=cv2.INTER_AREA)
            self.view_jpg = cv2.imencode(".jpg", show, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            n += 1
            if time.time() - t_fps >= 1.0:
                self.cam_fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()
            if a.max_seconds and time.time() - self.t0 > a.max_seconds:
                self.running = False
        cap.release()

    # ------------------------------------------------------------------ 명령
    def command(self, d):
        with self.lock:
            if "model" in d and d["model"] in self.specs:
                self.set_model(d["model"])
            if "mode" in d and d["mode"] in ("argmax", "threshold"):
                self.cfg["mode"] = d["mode"]
            if "bias" in d:
                self.cfg["bias"] = float(d["bias"])
            for k, v in (d.get("thr") or {}).items():
                if k in WARN:
                    self.cfg["thr"][k] = min(0.99, max(0.01, float(v)))
            for k in ("smooth_s", "min_on_s", "min_off_s", "det_interval"):
                if k in d:
                    self.cfg[k] = max(0.0, float(d[k]))
            if "mirror" in d:
                self.cfg["mirror"] = bool(d["mirror"])
            self.apply_cfg()
            if d.get("reset"):
                self.reset_stats()
            if "gt" in d:
                self.set_gt(d["gt"])
            if d.get("new_log"):
                self.new_log()
                self.reset_stats(reason="new_log")
            if d.get("quit"):
                self.running = False
        return dict(ok=True, cfg=self.cfg)


PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>웹캠 행동 분류 테스트</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f5f6f8;--card:#fff;--ink:#1c2330;--mute:#6b7585;--line:#e2e6ec;--acc:#2f6fed;
--normal:#4c9a52;--note:#d79a00;--passing:#b545a8;--looking_around:#2a8fd6;--phone_use:#d8463c}
@media(prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1e232b;--ink:#e8ecf2;--mute:#97a1b0;--line:#313846}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,"Apple SD Gothic Neo",sans-serif}
header{padding:12px 20px;display:flex;gap:14px;align-items:baseline;flex-wrap:wrap;border-bottom:1px solid var(--line)}
h1{font-size:17px;margin:0}.sub{color:var(--mute);font-size:12px}
main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(340px,1fr);gap:14px;padding:14px 20px;max-width:1500px;margin:0 auto}
@media(max-width:980px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:14px}
.card h2{font-size:13px;margin:0 0 8px;color:var(--mute);font-weight:600;letter-spacing:.02em}
#video{width:100%;border-radius:8px;background:#000;display:block;aspect-ratio:16/9;object-fit:contain}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
#crop{height:150px;border-radius:6px;background:#000;max-width:100%}
#pred{font-size:30px;font-weight:700;line-height:1.1}.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;border:1px solid var(--line);color:var(--mute)}
.bar{display:grid;grid-template-columns:96px 1fr 92px;gap:8px;align-items:center;margin:5px 0}
.track{height:16px;background:var(--line);border-radius:4px;position:relative;overflow:hidden}
.fill{position:absolute;left:0;top:0;bottom:0;border-radius:4px;transition:width .12s}
.raw{position:absolute;top:0;bottom:0;width:2px;background:var(--ink);opacity:.55}
.thr{position:absolute;top:-2px;bottom:-2px;width:0;border-left:2px dashed var(--ink)}
.num{font-variant-numeric:tabular-nums;text-align:right;font-size:12px;color:var(--mute)}
.outs{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.out{border:1px solid var(--line);border-radius:8px;padding:8px;text-align:center}
.out b{display:block;font-size:26px;font-variant-numeric:tabular-nums}.out.on{border-color:currentColor}
.out small{color:var(--mute)}
select,button,input[type=number]{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:7px;padding:6px 10px}
button{cursor:pointer}button:hover{border-color:var(--acc)}button.sel{background:var(--acc);color:#fff;border-color:var(--acc)}
button.warn{border-color:#d8463c;color:#d8463c}
select{width:100%}
label.s{display:grid;grid-template-columns:118px 1fr 48px;gap:8px;align-items:center;margin:4px 0;font-size:13px}
input[type=range]{width:100%}.off{opacity:.4}
table{border-collapse:collapse;width:100%;font-size:12.5px}th,td{padding:4px 6px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--mute);font-weight:600}
.kv{display:grid;grid-template-columns:repeat(4,auto);gap:4px 16px;font-size:12.5px;color:var(--mute)}.kv b{color:var(--ink);font-variant-numeric:tabular-nums}
#ev{font-size:12.5px;color:var(--mute);max-height:92px;overflow:auto}
</style></head><body>
<header><h1>웹캠 실시간 행동 분류 테스트</h1><span class="sub">정성 평가 · 실시간 동작 검증용 (부정행위 확정이 아닌 '관찰된 행동' 표시)</span>
<span class="sub" id="status"></span></header>
<main><div>
 <div class="card"><img id="video" src="/video" alt="실시간 영상"></div>
 <div class="card"><h2>실제 수행 행동 입력 — 지금 하고 있는 행동을 누르면 예측과 비교됩니다 (키보드 0~4, 해제 Esc)</h2>
  <div class="row" id="gtbtns"></div>
  <table id="gttab" style="margin-top:10px"><thead><tr><th>실제 행동</th><th>프레임 수</th><th>일치율</th><th>입력 구간 수</th><th>예측 구간 수</th><th>예측 분포</th></tr></thead><tbody></tbody></table>
 </div>
 <div class="card"><h2>최근 행동 구간 (시작~종료, 초)</h2><div id="ev">—</div></div>
</div><div>
 <div class="card"><h2>현재 예측</h2>
  <div class="row"><img id="crop" alt="모델 입력 크롭"><div><div id="pred">—</div>
   <div class="sub" style="margin-top:6px">프레임 단독 판정: <span id="fl">—</span></div>
   <div class="sub">왼쪽 = 모델 입력 크롭 (<span id="img">224</span>px로 축소되어 입력)</div></div></div>
  <div id="bars" style="margin-top:10px"></div>
  <div class="sub">막대 = 이동평균 확률, 세로선 = 현재 프레임 확률, 점선 = 판정 임계값</div>
 </div>
 <div class="card"><h2>최종 출력</h2><div class="outs" id="outs"></div></div>
 <div class="card"><h2>모델</h2><select id="model"></select>
  <div class="kv" style="margin-top:10px"><span>추론 <b id="ifps">0</b> FPS</span><span>분류 <b id="cms">0</b> ms</span><span>사람 검출 <b id="dms">0</b> ms</span><span>카메라 <b id="cfps">0</b> FPS</span></div>
 </div>
 <div class="card"><h2>판정 기준</h2>
  <div class="row" style="margin-bottom:8px"><button id="m_argmax">최대 확률 (argmax)</button><button id="m_threshold">행동별 임계값</button></div>
  <label class="s">정상 가중 b<input type="range" id="bias" min="-1" max="3" step="0.1"><span class="num" id="bias_v"></span></label>
  <div id="thrs"></div>
  <h2 style="margin-top:12px">연속 프레임 안정화</h2>
  <label class="s">이동평균 (초)<input type="range" id="smooth_s" min="0" max="3" step="0.1"><span class="num" id="smooth_s_v"></span></label>
  <label class="s">시작 확정 (초)<input type="range" id="min_on_s" min="0" max="3" step="0.1"><span class="num" id="min_on_s_v"></span></label>
  <label class="s">종료 확정 (초)<input type="range" id="min_off_s" min="0" max="3" step="0.1"><span class="num" id="min_off_s_v"></span></label>
  <label class="s">사람 검출 주기<input type="range" id="det_interval" min="0.2" max="3" step="0.1"><span class="num" id="det_interval_v"></span></label>
 </div>
 <div class="card"><h2>상태 · 로그</h2>
  <div class="row"><button class="warn" id="reset">카운트·상태 초기화 (R)</button><button id="newlog">새 로그 시작</button>
   <label><input type="checkbox" id="mirror"> 거울 모드</label></div>
  <div class="sub" style="margin-top:8px">로그 저장 위치: <span id="logdir"></span> · 추론 <span id="n">0</span>회</div>
 </div>
</div></main>
<script>
const C=["normal","note","passing","looking_around","phone_use"],KO={normal:"정상",note:"쪽지",passing:"건네기",looking_around:"두리번거리기",phone_use:"휴대폰"};
const $=id=>document.getElementById(id);let S={},dirty={};
function cmd(o){return fetch('/cmd',{method:'POST',body:JSON.stringify(o)})}
$('bars').innerHTML=C.map(c=>`<div class="bar"><span>${KO[c]}</span><div class="track"><div class="fill" id="f_${c}" style="background:var(--${c})"></div><div class="raw" id="r_${c}"></div>${c!='normal'?`<div class="thr" id="t_${c}"></div>`:''}</div><span class="num" id="n_${c}"></span></div>`).join('');
$('outs').innerHTML=[['note','쪽지 사용'],['passing','건네기'],['phone_use','휴대폰 사용'],['looking_around','두리번 횟수']].map(([c,t])=>`<div class="out" id="o_${c}" style="color:var(--${c})"><small>${t}</small><b>0</b><small id="a_${c}">&nbsp;</small></div>`).join('');
$('thrs').innerHTML=C.slice(1).map(c=>`<label class="s">${KO[c]} 임계값<input type="range" id="thr_${c}" min="0.05" max="0.95" step="0.01"><span class="num" id="thr_${c}_v"></span></label>`).join('');
$('gtbtns').innerHTML=C.map((c,i)=>`<button data-gt="${c}">${i} ${KO[c]}</button>`).join('')+'<button data-gt="">해제</button>';
document.querySelectorAll('[data-gt]').forEach(b=>b.onclick=()=>cmd({gt:b.dataset.gt||null}));
document.addEventListener('keydown',e=>{if(e.target.tagName=='SELECT'||e.target.tagName=='INPUT')return;
 if(e.key>='0'&&e.key<='4')cmd({gt:C[+e.key]});else if(e.key=='Escape')cmd({gt:null});else if(e.key=='r'||e.key=='R')cmd({reset:1})});
fetch('/models').then(r=>r.json()).then(m=>{$('model').innerHTML=m.map(x=>`<option value="${x.key}">${x.label}</option>`).join('');});
$('model').onchange=e=>cmd({model:e.target.value});
$('m_argmax').onclick=()=>cmd({mode:'argmax'});$('m_threshold').onclick=()=>cmd({mode:'threshold'});
$('reset').onclick=()=>cmd({reset:1});$('newlog').onclick=()=>cmd({new_log:1});$('mirror').onchange=e=>cmd({mirror:e.target.checked});
function slider(id,key,sub){const el=$(id);el.oninput=()=>{dirty[id]=Date.now();$(id+'_v').textContent=(+el.value).toFixed(2);cmd(sub?{thr:{[sub]:+el.value}}:{[key]:+el.value})}}
['bias','smooth_s','min_on_s','min_off_s','det_interval'].forEach(k=>slider(k,k));C.slice(1).forEach(c=>slider('thr_'+c,null,c));
function setS(id,v){if(dirty[id]&&Date.now()-dirty[id]<800)return;$(id).value=v;$(id+'_v').textContent=(+v).toFixed(2)}
async function tick(){try{S=await (await fetch('/state')).json()}catch(e){$('status').textContent='서버 연결 끊김';return}
 $('status').textContent=S.status||'';if(!S.cfg)return;const cf=S.cfg;
 $('pred').textContent=S.label_ko;$('pred').style.color=`var(--${S.label})`;$('fl').textContent=KO[S.frame_label];$('img').textContent=S.img;
 C.forEach((c,i)=>{$('f_'+c).style.width=(S.smooth[i]*100)+'%';$('r_'+c).style.left=`calc(${S.probs[i]*100}% - 1px)`;
  $('n_'+c).textContent=S.smooth[i].toFixed(2)+' / '+S.probs[i].toFixed(2);
  if(c!='normal'){const t=$('t_'+c);t.style.left=(cf.thr[c]*100)+'%';t.style.display=cf.mode=='threshold'?'block':'none'}});
 [['note',S.outputs.note],['passing',S.outputs.passing],['phone_use',S.outputs.phone_use],['looking_around',S.outputs.looking_around_count]].forEach(([c,v])=>{
  const o=$('o_'+c);o.querySelector('b').textContent=v;o.classList.toggle('on',S.active.includes(c));$('a_'+c).innerHTML=S.active.includes(c)?'진행 중':'&nbsp;'});
 if(document.activeElement!=$('model'))$('model').value=S.model;
 $('m_argmax').classList.toggle('sel',cf.mode=='argmax');$('m_threshold').classList.toggle('sel',cf.mode=='threshold');
 $('thrs').classList.toggle('off',cf.mode!='threshold');
 setS('bias',cf.bias);['smooth_s','min_on_s','min_off_s','det_interval'].forEach(k=>setS(k,cf[k]));C.slice(1).forEach(c=>setS('thr_'+c,cf.thr[c]));
 $('mirror').checked=cf.mirror;$('ifps').textContent=S.infer_fps;$('cms').textContent=S.cls_ms;$('dms').textContent=S.det_ms;$('cfps').textContent=S.cam_fps;
 $('logdir').textContent=S.log_dir;$('n').textContent=S.n;
 document.querySelectorAll('[data-gt]').forEach(b=>b.classList.toggle('sel',(b.dataset.gt||null)==S.gt));
 $('gttab').tBodies[0].innerHTML=Object.entries(S.gt_stats).map(([c,v])=>`<tr><td style="color:var(--${c})">${KO[c]}</td><td>${v.n}</td><td>${v.acc==null?'—':(v.acc*100).toFixed(1)+'%'}</td><td>${v.seg}</td><td>${v.pred_seg==null?'—':v.pred_seg}</td><td>${Object.entries(v.pred).map(([k,n])=>KO[k]+' '+n).join(' · ')}</td></tr>`).join('')||'<tr><td colspan="6" style="color:var(--mute)">아직 입력된 실제 행동이 없습니다.</td></tr>';
 $('ev').innerHTML=S.events.length?S.events.slice().reverse().map(e=>`<span style="color:var(--${e.label})">${KO[e.label]}</span> ${e.start} ~ ${e.end==null?'진행 중':e.end}`).join('<br>'):'—';
 $('crop').src='/crop.jpg?'+S.n;}
setInterval(tick,200);
</script></body></html>"""


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif p == "/state":
                self._send(json.dumps(app.state, ensure_ascii=False, default=str).encode("utf-8"), "application/json")
            elif p == "/models":
                self._send(json.dumps([dict(key=k, label=s["label"]) for k, s in app.specs.items()], ensure_ascii=False).encode("utf-8"),
                           "application/json")
            elif p == "/summary":
                self._send(json.dumps(app.summary(), ensure_ascii=False, indent=1, default=str).encode("utf-8"), "application/json")
            elif p == "/crop.jpg":
                self._send(app.crop_jpg or b"", "image/jpeg", 200 if app.crop_jpg else 404)
            elif p == "/video":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = None
                try:
                    while app.running:
                        j = app.view_jpg
                        if j is None or j is last:
                            time.sleep(0.02)
                            continue
                        last = j
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                d = json.loads(self.rfile.read(n) or b"{}")
                out = app.command(d)
            except Exception as e:
                out = dict(ok=False, error=str(e))
            self._send(json.dumps(out, ensure_ascii=False).encode("utf-8"), "application/json")
    return H


def main():
    ap = argparse.ArgumentParser(description="웹캠 실시간 행동 분류 테스트")
    ap.add_argument("--source", default="0", help="카메라 번호 또는 영상 파일 경로")
    ap.add_argument("--models", default="models.json", help="모델 목록 (webcam/ 기준)")
    ap.add_argument("--model", default="final_v4", help="처음 선택할 모델 key")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-mirror", dest="mirror", action="store_false", help="거울 모드 끄기")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=0, help="지정 시간 후 자동 종료 (동작 점검용)")
    a = ap.parse_args()
    app = App(a)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(app))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    th = threading.Thread(target=app.infer_loop, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{a.port}/"
    print(f"웹캠 테스트 화면: {url}   (종료: Ctrl+C)\n로그: {app.log_dir}", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        app.capture_loop()
    except KeyboardInterrupt:
        pass
    finally:
        app.running = False
        th.join(timeout=5)
        with app.lock:
            app.close_log()
        srv.shutdown()
        print(f"종료. 로그 저장: {app.log_dir}")


if __name__ == "__main__":
    main()

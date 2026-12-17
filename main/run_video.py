"""녹화 영상 하나 → 팀원 모듈을 모두 돌려 결과 파일 하나 (outputs/<이름>_combined.csv)

예)
  python run_video.py --name 부정행위5인              # cj-eval/answers 의 '# 이름:' 으로 영상·간격·시작 시각을 찾음
  python run_video.py --video D:/영상/a.mp4 --stride 3
  python run_video.py --name test3 --modules cj,glasses --max-sec 60
  python run_video.py --name T1_test4 --modules cj,glasses,jh,sj --glasses-init D01,D02,D03,D04,D05 --cache-only
      → 영상 없이 main/cache 와 cj-eval/cache 만으로 같은 결과 (캐시에 없는 장면이 나오면 멈춤)

결과 열: video, seat_id, behavior, start_sec, end_sec, module, detail
  behavior: ear_touch, tilt (cj) / glasses_on, glasses_off, writing_after_end (sy, --exam-end 일 때) / absent, wrist_under_desk (jh) / note, passing, looking_around, phone_use (sj, --modules 에 sj 를 넣을 때)
  seat_id : cj 자리 번호(D01…). 다른 모듈은 박스를 cj 학생과 맞춰 자리를 붙임 (못 맞추면 빈칸)
"""
import adapters.threads  # noqa: F401  (ultralytics 가 CPU 를 코어 1개로 묶기 전에 먼저)
import argparse
import csv
from collections import defaultdict
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

paths.add_paths()
try:
    import onnxruntime
    onnxruntime.set_default_logger_severity(3)      # sy 모델 로드 때 'Removing initializer' 경고 숨김
except ImportError:
    pass

COLUMNS = ["video", "seat_id", "behavior", "start_sec", "end_sec", "module", "detail", "alert_sec"]
# alert_sec = 실시간이라면 경고가 뜨는 순간 (판정이 확정된 시각). start_sec 은 확정 뒤 행동 시작으로 거슬러 적은 값


def find_video(args):
    import run_eval as R
    if args.name:
        for name, video, ans, feats, stride in R.VIDEOS + R.TEST_VIDEOS + R.NORMAL_VIDEOS:
            if name == args.name:
                return name, Path(video), stride, ans
        sys.exit(f"cj-eval/answers 에 '# 이름: {args.name}' 인 답지가 없습니다")
    v = Path(args.video)
    return v.stem, v, args.stride, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="", help="cj-eval/answers 의 영상 이름")
    ap.add_argument("--video", default="", help="영상 파일 (답지 없이)")
    ap.add_argument("--stride", type=int, default=3, help="cj 자세 인식 프레임 간격 (--video 일 때)")
    ap.add_argument("--modules", default="cj,glasses,writing,jh")
    ap.add_argument("--exam-end", type=float, default=None,
                    help="시험 종료 시각(초). 이 뒤에도 필기 중인 자리를 writing_after_end 로 기록 (실시간: 프론트 종료 버튼)")
    ap.add_argument("--end-window", type=float, default=5.0, help="종료 후 필기를 판정할 시간(초)")
    ap.add_argument("--writing-continuous", action="store_true", help="필기를 영상 내내 판정 (12/15 이전 방식, 느림)")
    ap.add_argument("--writing-every", type=float, default=0.2, help="필기 판정 간격(초)")
    ap.add_argument("--glasses-bow-skip", type=float, default=0.05,
                    help="고개를 평소보다 이만큼 숙인 순간의 안경 점수는 판단 불가로 (음수 = 끔)")
    ap.add_argument("--glasses-detector", default="auto", choices=["auto", "yunet"],
                    help="안경 얼굴 검출: auto = SCRFD 파일이 있으면 SCRFD(sy 기본), yunet = 비교용")
    ap.add_argument("--glasses-init", default="header",
                    help="시작 때 안경 쓴 자리: header = 답지 '# 안경:' 줄, 'D02,D05' 처럼 직접, none = 안 씀")
    ap.add_argument("--glasses-sy-track", action="store_true",
                    help="안경: cj 자리 대신 sy 추적 번호로 사람 구분 (12/15 이전 방식. 이웃이 고개 들 때 번호가 뒤바뀌는 오인식 있음)")
    ap.add_argument("--jh-every", type=float, default=0.5,
                    help="jh 판정 간격(초). 기본 0.5 = 실시간용 (12/16 비교: 재현율 같고 6배 빠름). 0 = jh 원래(2프레임마다). 처음 자리 훑기는 항상 원래대로")
    ap.add_argument("--jh-imgsz", type=int, default=1280, help="jh 판정 입력 크기 (jh 원래 1280). 자리 훑기는 항상 1280")
    ap.add_argument("--jh-no-zoom", action="store_true", help="jh 판정에서 멀리 있는 사람 확대 단계를 끔 (자리 훑기는 그대로)")
    ap.add_argument("--sj-signals", default="",
                    help="sj 에 다른 모델 신호 연결: 'combined' = outputs/<이름>_combined.csv 의 cj 기울기·jh 손목·자리비움 구간을 보냄")
    ap.add_argument("--out-suffix", default="", help="결과 파일 이름 뒤에 붙일 말 (설정 비교용)")
    ap.add_argument("--max-sec", type=float, default=0, help="앞에서부터 이 초까지만 (빠른 점검용)")
    ap.add_argument("--cache-only", action="store_true",
                    help="영상 없이 캐시만으로 실행 (main/cache/meta/<이름>.json 의 fps·프레임 수 사용, 모델 안 불러옴)")
    args = ap.parse_args()
    if not args.name and not args.video:
        ap.error("--name 또는 --video")
    mods = {m.strip() for m in args.modules.split(",")}

    name, video, stride, ans = find_video(args)
    print(f"[영상] {name}: {video.name}  (cj 간격 {stride}프레임)")
    meta_file = paths.MAIN / "cache" / "meta" / f"{name}.json"
    if args.cache_only:
        import json
        from adapters.frame_cache import FrameCache
        if not meta_file.exists():
            sys.exit(f"캐시만 실행: {meta_file} 이 없습니다 (영상으로 한 번 실행하면 생김)")
        meta = json.load(open(meta_file, encoding="utf-8"))
        FrameCache.STRICT = True
        print(f"[캐시만] 영상 없이 실행: {meta['frames']}장, {meta['fps']:.2f}fps, {meta['width']}x{meta['height']}")
    elif not video.exists():
        sys.exit(f"영상이 없습니다: {video}  (캐시가 있으면 --cache-only)")

    from adapters.cj_adapter import CjAdapter          # cj는 자리 번호를 매기므로 항상 돌림
    cj = CjAdapter(name, video, stride, ans)
    others = []
    if "glasses" in mods:
        from adapters.sy_adapter import SyGlassesAdapter
        bs = args.glasses_bow_skip
        wearers = None
        if args.glasses_init == "header" and ans:
            import run_eval as R
            v = R.read_header(R.EVAL / "answers" / ans).get("안경")
            wearers = None if v is None else [x.strip() for x in v.split("(")[0].split(",") if x.strip()]
        elif args.glasses_init not in ("header", "none"):
            wearers = [x.strip() for x in args.glasses_init.split(",") if x.strip()]
        print(f"[sy 안경] 시작 때 안경 쓴 자리: {'모름 (첫 판정으로 시작)' if wearers is None else ', '.join(wearers)}")
        others.append(("glasses", SyGlassesAdapter(bow_skip=None if bs < 0 else bs, by_seat=not args.glasses_sy_track,
                                                    detector=args.glasses_detector, wearers=wearers, cache_name=name)))
        print(f"[sy 안경] 얼굴 검출: {others[-1][1].detector_name}")
    if "writing" in mods and args.exam_end is not None:
        from adapters.sy_adapter import SyExamEndWriting
        w = SyExamEndWriting(args.exam_end, window=args.end_window, every=args.writing_every)
        print(f"[sy 필기] 시험 종료 {args.exam_end:.1f}초 뒤 {args.end_window:.0f}초 판정 (체크포인트 {w.ckpt.parent.name})")
        others.append(("writing", w))
    elif "writing" in mods and args.writing_continuous:
        from adapters.sy_adapter import SyWritingAdapter
        w = SyWritingAdapter(every=args.writing_every)
        print(f"[sy 필기] 계속 판정 (체크포인트: {w.ckpt.parent.name})")
        others.append(("writing", w))
    elif "writing" in mods:
        print("[sy 필기] --exam-end 가 없어 건너뜀 (필기는 시험 종료 후에만 판정)")

    if args.cache_only:
        import numpy as np
        cap, fps = None, meta["fps"]
        blank = np.zeros((meta["height"], meta["width"], 3), np.uint8)   # 모델은 안 돌고(캐시) 크기만 쓰는 곳용
    else:
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        import json
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(fps=fps, frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                       height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), video=video.name),
                  open(meta_file, "w", encoding="utf-8"), ensure_ascii=False)
    if "jh" in mods:
        from adapters.jh_adapter import JhAdapter
        others.append(("jh", JhAdapter(fps, every_sec=args.jh_every or None,
                                          judge_imgsz=args.jh_imgsz, judge_zoom=not args.jh_no_zoom, cache_name=name)))
        ev = others[-1][1].every
        print(f"[jh] 자리비움·손목 책상 밑 (yolo11s-pose 1280, 처음 5초 자리 훑기, 판정 {ev}프레임 = {ev / fps:.2f}초마다, 입력 {args.jh_imgsz}, 확대 {'끔' if args.jh_no_zoom else '켬'})")
    if "sj" in mods:
        from adapters.sj_adapter import SjAdapter
        sig = None
        if args.sj_signals == "combined":
            sig = defaultdict(list)
            m = {"tilt": "body_tilt", "wrist_under_desk": "wrist_off_desk", "absent": "absent"}
            for r in csv.DictReader(open(paths.OUTPUTS / f"{name}_combined.csv", encoding="utf-8-sig")):
                if r["behavior"] in m and r["seat_id"]:
                    sig[r["seat_id"]].append((m[r["behavior"]], float(r["start_sec"]), float(r["end_sec"])))
            print(f"[sj] 신호 연결: {name}_combined.csv 의 " + ", ".join(f"{k}→{v}" for k, v in m.items()) +
                  f" ({sum(len(v) for v in sig.values())}구간)")
        others.append(("sj", SjAdapter(fps, cache_name=name, signals=sig)))
        print(f"[sj] 쪽지·건네기·두리번·휴대폰 (final_v4, 1초 3장, {'다른 모델 신호 연결' if sig is not None else 'sj 단독 판정'})")
    spent = {"cj": 0.0, **{k: 0.0 for k, _ in others}}
    t_all, i, last_print = time.time(), -1, 0.0
    while True:
        if cap is None:
            if i + 1 >= meta["frames"]:
                break
        elif not cap.grab():
            break
        i += 1
        t = i / fps
        if args.max_sec and t > args.max_sec:
            break
        need_cj = "cj" in mods and cj.wants(i)
        need = [(k, a) for k, a in others if t >= cj.start and a.wants(t)]
        if not need_cj and not need:
            continue
        frame = blank if cap is None else cap.retrieve()[1]
        if need_cj:
            t0 = time.time()
            cj.update(i, frame)
            spent["cj"] += time.time() - t0
        elif cj.wants(i):
            cj.rows = cj.frames[i][1]
        for k, a in need:
            t0 = time.time()
            a.update(t, frame, cj.rows)
            spent[k] += time.time() - t0
        if t - last_print >= 30:
            last_print = t
            print(f"  {t:6.0f}초 처리  (경과 {time.time() - t_all:.0f}초)", flush=True)
    if cap is not None:
        cap.release()
        if not args.max_sec:                              # 실제로 읽힌 프레임 수 (메타의 프레임 수와 다를 수 있음)
            m = json.load(open(meta_file, encoding="utf-8")); m["frames"] = i + 1
            json.dump(m, open(meta_file, "w", encoding="utf-8"), ensure_ascii=False)

    events = cj.close() if "cj" in mods else []
    for k, a in others:
        if k == "jh":
            from adapters.jh_adapter import cj_seat_points
            events += a.close(cj_seat_points(cj.frames))
        else:
            events += a.close()
    if "cj" in mods and "jh" in mods:                 # 손 책상 아래 + 깊게 숙임 → 휴대폰 등 의심 (adapters/combo.py)
        from adapters.combo import posture_suspect
        combo = posture_suspect(events)
        print(f"[합친 경고] 손 내리고 숙임 {len(combo)}건")
        events += combo
    if "cj" in mods:                                  # 물건 건네기 의심: 옆으로 기울며 그쪽으로 팔 뻗음 (adapters/combo.py)
        from adapters.combo import passing_suspect
        ps = passing_suspect(events, cj.frames)
        print(f"[합친 경고] 옆으로 기울며 팔 뻗음(물건 건네기 의심) {len(ps)}건")
        events += ps
    if "sj" in mods and "cj" in mods:                 # 휴대폰은 확인 신호가 있을 때만 (adapters/combo.py phone_confirm)
        from adapters.combo import phone_confirm, phone_seen
        seen = phone_seen(name, cj.frames)
        if seen is None:
            print("[휴대폰 확인] 휴대폰 검출 결과 없음 (phone_detect.py 먼저) → sj 휴대폰 그대로")
        else:
            events, nd = phone_confirm(events, seen)
            print(f"[휴대폰 확인] 손에 든 휴대폰 검출 {len(seen)}번 / 확인 안 된 sj 휴대폰 {nd}건 뺌")
    if "cj" in mods:                                  # 자리비움은 일어나서 나간 경우만 (숙여서 안 보인 것 제외)
        from adapters.combo import absent_needs_standing
        events, na = absent_needs_standing(events, cj.frames)
        print(f"[자리비움 확인] 일어선 흔적 없이 사라진 자리비움 {na}건 뺌")
        from adapters.combo import standing_suppress
        events, ns = standing_suppress(events, cj.frames)
        print(f"[일어섬] 일어서 있는 동안 뜬 같은 자리 경고 {ns}건 뺌")
    from adapters.combo import absent_suppress            # 자리비움 중인 자리의 다른 경고는 빼거나 취소
    n0 = len(events)
    events, absent_cancel = absent_suppress(events)
    print(f"[자리비움 정리] 비어 있는 자리의 다른 경고 {n0 - len(events)}건 뺌 (그중 이미 떠서 취소 {len(absent_cancel)}건)")
    events.sort(key=lambda e: (e["start_sec"], e["seat_id"] or "~"))

    paths.OUTPUTS.mkdir(parents=True, exist_ok=True)
    out = paths.OUTPUTS / f"{name}_combined{args.out_suffix}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as fp:
        wr = csv.DictWriter(fp, fieldnames=COLUMNS)
        wr.writeheader()
        for e in events:
            wr.writerow({**e, "video": name, "seat_id": e["seat_id"] or "",
                         "start_sec": f"{e['start_sec']:.1f}", "end_sec": f"{e['end_sec']:.1f}",
                         "alert_sec": f"{e.get('alert_sec', e['end_sec']):.1f}"})

    # 실시간 경고 중 나중에 취소된 것 (cj: 시작 때 경고했지만 끝나고 검증 탈락) — 채점용 결과와 따로 저장
    cancelled = [c for k, a in [("cj", cj)] + others if "cj" in mods or k != "cj" for c in getattr(a, "cancelled", [])]
    cancelled += absent_cancel
    cout = paths.OUTPUTS / f"{name}_combined{args.out_suffix}_cancelled.csv"
    if not cancelled and cout.exists():
        cout.unlink()                                  # 지난 실행의 취소 목록이 남아 서버가 옛 경고를 띄우지 않게
    if cancelled:
        with open(cout, "w", newline="", encoding="utf-8-sig") as fp:
            wr = csv.DictWriter(fp, fieldnames=COLUMNS)
            wr.writeheader()
            for e in sorted(cancelled, key=lambda e: e["alert_sec"]):
                wr.writerow({**e, "video": name, "seat_id": e["seat_id"] or "", "start_sec": f"{e['start_sec']:.1f}",
                             "end_sec": f"{e['end_sec']:.1f}", "alert_sec": f"{e['alert_sec']:.1f}"})
        print(f"[취소된 경고] {len(cancelled)}건 → {cout.name}")

    from collections import Counter
    cnt = Counter(e["behavior"] for e in events)
    noseat = Counter(e["behavior"] for e in events if not e["seat_id"])
    print(f"[결과] {out}")
    for b, n in sorted(cnt.items()):
        print(f"   {b:12s} {n:4d}건" + (f"  (자리 못 맞춤 {noseat[b]})" if noseat[b] else ""))
    for k, a in others:
        if getattr(a, "skipped", 0):
            print(f"   (안경: 고개 숙임으로 판단 불가 처리 {a.skipped}회)")
    dur = i / fps
    print(f"[시간] 영상 {dur:.0f}초 / 처리 {time.time() - t_all:.0f}초  — " +
          ", ".join(f"{k} {v:.0f}초" for k, v in spent.items()))


if __name__ == "__main__":
    main()

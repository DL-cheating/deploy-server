/* yh-web 스크립트 — 모든 페이지의 <head>에서 불러옴 */

/* ============================================================
 * 화면 맞춤 (반응형)
 * ============================================================ */
/*
 * 반응형 화면 맞춤
 * - 723x407 디자인을 창 크기에 맞게 확대/축소 (--scale)
 * - 남는 가로/세로는 논리 크기를 늘려 꽉 채움 (--stage-w / --stage-h)
 * - [data-cover="WxH"] 요소: 부모를 꽉 덮도록 확대 (배경 사진 + 예시 박스용)
 */
(function () {
  const BASE_W = 723;
  const BASE_H = 407;
  const MAX_SCALE = 1.4; // 이보다 크게는 키우지 않음 (남는 공간은 레이아웃이 채움)
  const root = document.documentElement;

  // 모바일 세로 배치(폭 700 이하 · 세로가 더 김): 모든 페이지가 같은 기준 폭(430)으로 맞춤
  // (723 기준이면 0.5배 정도로 너무 작아짐). 페이지별 세로 배치는 styles.css 의 .is-stacked 규칙
  const STACK_W = 430;
  const STACK_MAX_VW = 700;
  // <html data-no-stack> 페이지(종료)는 모바일 배치 없이 늘 데스크톱 배치
  const noStack = root.hasAttribute("data-no-stack");
  const noScale = root.hasAttribute("data-no-scale");
  const isStacked = (vw, vh) => !noStack && vw <= STACK_MAX_VW && vh > vw;
  // 모바일 배치로 바뀌는 순간 갑자기 커지지 않도록, 바뀌기 직전 배율(min(700, 높이) / 723)보다 크게 키우지 않음
  const stackMaxScale = (vh) => Math.min(STACK_MAX_VW, vh) / BASE_W;

  function fitStage() {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const stacked = isStacked(vw, vh);
    root.classList.toggle("is-stacked", stacked);
    // <html data-no-scale> 페이지(종료)는 확대/축소 없이 늘 실제 크기(배율 1)
    const scale = noScale
      ? 1
      : stacked
        ? Math.min(vw / STACK_W, stackMaxScale(vh))
        : Math.min(vw / BASE_W, vh / BASE_H, MAX_SCALE);
    root.style.setProperty("--scale", scale);
    root.style.setProperty("--stage-w", `${vw / scale}px`);
    root.style.setProperty("--stage-h", `${vh / scale}px`);
    // 무대 높이·폭 / 기본 크기 — 화면이 기본보다 크게 남을 때 그림을 키우는 데 사용 (종료 캐릭터)
    root.style.setProperty("--stage-hr", vh / scale / BASE_H);
    root.style.setProperty("--stage-wr", vw / scale / BASE_W); // 무대 폭 / 기본 폭(723)
  }

  function fitCovers() {
    document.querySelectorAll("[data-cover]").forEach((el) => {
      const [w, h] = el.dataset.cover.split("x").map(Number);
      const parent = el.parentElement;
      const s = Math.max(parent.clientWidth / w, parent.clientHeight / h);
      el.style.width = `${w}px`;
      el.style.height = `${h}px`;
      el.style.transform = `translate(-50%, -50%) scale(${s})`;
    });
  }

  function fit() {
    fitStage();
    fitCovers();
  }

  fitStage();
  document.addEventListener("DOMContentLoaded", fitCovers);
  window.addEventListener("resize", fit);

  window.SV_FIT = { fit };
})();

/* 화면에 HTML 로 넣는 값의 특수문자 바꾸기 (XSS 방지)
 * 수험생 이름·좌석·수험번호·알림 행동처럼 서버/파일에서 온 값은 innerHTML 에 넣기 전에 꼭 거침 */
function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[ch]);
}

/* ============================================================
 * 데이터: dummy 폴더 (코드 / 시험 / 수험생)
 * ============================================================ */
/* 감독관/관리자 코드 → 시험 정보 / 수험생 명단
 * 코드: yh-web/dummy/code/codes.json
 * 시험 정보: yh-web/dummy/exam/exams.json
 * 수험생: yh-web/dummy/examinee/student1~5.json
 * 웹캠 좌석 영역: yh-web/dummy/camera/seat-map.json
 */
(function () {
  // script.js 위치(yh-web/) 기준으로 dummy 경로 계산
  const DUMMY = new URL("dummy/", document.currentScript.src);

  // 다른 스크립트가 바로 쓸 수 있도록 동기로 읽음 (로컬 서버에서 실행)
  function loadJSON(path) {
    const xhr = new XMLHttpRequest();
    xhr.open("GET", new URL(path, DUMMY), false);
    xhr.send();
    if (xhr.status !== 200) throw new Error(`더미 데이터를 불러오지 못했습니다: ${path}`);
    return JSON.parse(xhr.responseText);
  }

  // 관리자가 설정한 정보(시험·감독관 코드·수험자 명단·좌석 영역)는 서버(main/server.py, /api/data/*)에서 받음 → 관리자가 저장한 값이 그대로 옴.
  // 서버 없이 열었을 때(파일·단순 정적 서버)만 예전처럼 dummy/ 파일 (+ 같은 브라우저에서 고친 감독관 명단)을 씀
  function serverJSON(name) {
    try {
      const xhr = new XMLHttpRequest();
      xhr.open("GET", `/api/data/${name}`, false);
      xhr.send();
      if (xhr.status === 200) return JSON.parse(xhr.responseText);
    } catch (e) {}
    return null;
  }
  const savedCodes = localStorage.getItem("yh:codes");
  const codes = serverJSON("codes") || (savedCodes ? JSON.parse(savedCodes) : loadJSON("code/codes.json"));
  const exams = serverJSON("exams") || loadJSON("exam/exams.json");
  // 시험·고사실별 명단: [{examId, room, examinees}] (더미는 시험마다 파일 하나 student1~5.json)
  const rosters = serverJSON("rosters") || [1, 2, 3, 4, 5].flatMap((n) => loadJSON(`examinee/student${n}.json`));
  const roomKey = (v) => String(v || "").replace(/\s|고사실/g, ""); // "21고사실" / "21" → "21"
  // 그 고사실 명단이 없으면 빈 명단 (다른 고사실의 명단은 쓰지 않음)
  const rosterOf = (examId, room) =>
    (rosters.find((r) => r.examId === examId && roomKey(r.room) === roomKey(room)) || { examinees: [] }).examinees;
  const seatMaps = serverJSON("seatmaps") || loadJSON("camera/seat-map.json");

  // { "시험ID": { title, datetime, site, siteShort, room } }
  const EXAMS = Object.fromEntries(
    exams.map(({ examId, ...info }) => [examId, info])
  );

  // { "코드": { name, role, examId } }
  const SUPERVISORS = Object.fromEntries(
    codes.map(({ code, ...info }) => [code, info])
  );

  // 로그인 없이 페이지를 바로 열었을 때 쓰는 기본 코드 (감독관)
  const DEFAULT_CODE = (codes.find((c) => c.role === "감독관") || codes[0]).code;

  // { "시험ID": { columns, rows, area } } — 웹캠 화면 속 좌석 위치 (SV_SEATCAM 참고)
  const SEAT_MAPS = Object.fromEntries(seatMaps.map(({ examId, ...m }) => [examId, m]));

  window.SV_DATA = { EXAMS, SUPERVISORS, DEFAULT_CODE, SEAT_MAPS, rosterOf };

  /**
   * 좌석 배치도: 수험생 목록으로 교탁 + 열(A~) x 번호(1~) 칸을 그림
   * 칸마다 이름 / 좌석번호 / 수험번호. 반환: { 좌석: 칸 요소 }
   */
  function renderSeatChart(el, students) {
    const cols = [...new Set(students.map((s) => s.seat[0]))].sort();
    const rows = Math.max(...students.map((s) => Number(s.seat.slice(1))));
    const bySeat = Object.fromEntries(students.map((s) => [s.seat, s]));

    let cells = "";
    for (let r = 1; r <= rows; r++) {
      for (const c of cols) {
        const st = bySeat[c + r];
        cells += st
          ? `<div class="seat" data-seat="${escapeHTML(st.seat)}" title="${escapeHTML(st.seat)} ${escapeHTML(st.name)}">
               <span class="seat__name">${escapeHTML(st.name)}</span><span class="seat__no">${escapeHTML(st.seat)}</span>
               <span class="seat__exam">${escapeHTML(st.examNo)}</span>
             </div>`
          : `<div class="seat seat--none"></div>`;
      }
    }

    el.style.setProperty("--seat-cols", cols.length);
    el.innerHTML = `
      <div class="seat-chart__front">교탁</div>
      <div class="seat-chart__cols">${cols.map((c) => `<span>${escapeHTML(c)}</span>`).join("")}</div>
      <div class="seat-chart__grid">${cells}</div>`;

    return Object.fromEntries(
      [...el.querySelectorAll(".seat[data-seat]")].map((n) => [n.dataset.seat, n])
    );
  }

  window.SV_SEATS = { render: renderSeatChart };
})();

/* ============================================================
 * 페이지 간 상태 (sessionStorage)
 * ============================================================ */
/* 페이지 간 공유 상태 (sessionStorage) */
(function () {
  const KEY = "supervision-state";

  function createState(code) {
    const sup = SV_DATA.SUPERVISORS[code];
    const exam = SV_DATA.EXAMS[sup.examId];
    return {
      code,
      supervisor: sup,
      exam: {
        title: exam.title,
        datetime: exam.datetime,
        site: exam.site,
        siteShort: exam.siteShort,
        room: sup.room || exam.room, // 관리자가 배정한 고사실
      },
      // 입실 여부 / 안경 유무 디폴트: 미입실 / 미착용 — 명단은 그 시험(·고사실)의 것
      students: SV_DATA.rosterOf(sup.examId, sup.room || exam.room).map((s) => ({ ...s, present: false, glasses: false })),
      // 카메라 점검: wait | running | done | missing | fail
      checks: { camera: "wait", face: "wait", storage: "wait" },
      faceMissing: [],
      session: { elapsedMs: 0, recordedBytes: 0, alerts: [] },
    };
  }

  function load() {
    try {
      const raw = sessionStorage.getItem(KEY);
      if (raw) return JSON.parse(raw);
    } catch (e) {
      /* ignore */
    }
    // 바로 열었을 때도 동작하도록 데모 코드로 채움
    const s = createState(SV_DATA.DEFAULT_CODE);
    save(s);
    return s;
  }

  function save(state) {
    sessionStorage.setItem(KEY, JSON.stringify(state));
  }

  function update(fn) {
    const s = load();
    fn(s);
    save(s);
    return s;
  }

  function login(code) {
    if (!SV_DATA.SUPERVISORS[code]) return null;
    const s = createState(code);
    save(s);
    return s;
  }

  function reset() {
    sessionStorage.removeItem(KEY);
  }

  function counts(state) {
    const total = state.students.length;
    const present = state.students.filter((s) => s.present).length;
    return { total, present, absent: total - present };
  }

  function formatClock(ms) {
    const t = Math.floor(ms / 1000);
    const h = String(Math.floor(t / 3600)).padStart(2, "0");
    const m = String(Math.floor((t % 3600) / 60)).padStart(2, "0");
    const sec = String(t % 60).padStart(2, "0");
    return `${h}:${m}:${sec}`;
  }

  window.SV = { load, save, update, login, reset, counts, formatClock };
})();

/* ============================================================
 * 웹캠 + 사람 인식
 * ============================================================ */
/* 웹캠 연결 + 사람 인식 (MediaPipe Object Detector, 'person' 만) — 사람 전체를 박스로 */
(function () {
  const MP_VERSION = "0.10.14";
  const MP_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
  const MODEL_URL =
    "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite";

  let detectorPromise = null;
  let lastTimestamp = 0;

  /** 감지 1회. 여러 곳(미리보기 박스, 좌석 점검)이 같은 감지기를 써도 시간값이 겹치지 않게 함 */
  function detect(detector, video) {
    lastTimestamp = Math.max(performance.now(), lastTimestamp + 1);
    return detector.detectForVideo(video, lastTimestamp);
  }

  /** 카메라 스트림 열기. 실패하면 null */
  async function open() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return null;
    try {
      return await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
    } catch (e) {
      return null;
    }
  }

  /** 녹화 영상 재생 모드(main/server.py 로 열었을 때)면 영상 주소, 아니면 null */
  let replayPromise = null;
  function replaySource() {
    if (!replayPromise) {
      replayPromise = fetch("/api/status", { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : null))
        .then((st) => (st && st.video) || null)
        .catch(() => null);
    }
    return replayPromise;
  }

  /** 웹캠 실시간 모드(main/server.py --live)면 서버 상태, 아니면 null */
  let livePromise = null;
  function liveSource() {
    if (!livePromise) {
      livePromise = fetch("/api/status", { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : null))
        .then((st) => (st && st.live ? st : null))
        .catch(() => null);
    }
    return livePromise;
  }

  /** 실시간 모드: 웹캠 화면을 서버로 계속 보냄 (서버가 책상을 찾고 행동을 판정). 이전 전송이 안 끝났으면 건너뜀 */
  const uploaders = new Map();
  function startUpload(video) {
    if (uploaders.has(video)) return;
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    let busy = false;
    const timer = setInterval(() => {
      if (busy || video.readyState < 2 || !video.videoWidth) return;
      const w = Math.min(video.videoWidth, 960);
      canvas.width = w;
      canvas.height = Math.round((video.videoHeight * w) / video.videoWidth);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      busy = true;
      canvas.toBlob(
        (blob) => {
          if (!blob) return (busy = false);
          fetch("/api/live/frame", { method: "POST", body: blob })
            .catch(() => {})
            .finally(() => (busy = false));
        },
        "image/jpeg",
        0.8
      );
    }, 120);
    uploaders.set(video, timer);
  }

  function stopUpload() {
    uploaders.forEach((timer) => clearInterval(timer));
    uploaders.clear();
  }

  /** video 요소에 스트림 연결. 성공 여부 반환 */
  async function attach(video) {
    const src = await replaySource();
    if (src) {
      // 재생 모드: 웹캠 대신 녹화 영상을 카메라처럼 연결 (카메라 점검·전체화면용, 반복 재생)
      video.src = src;
      video.muted = true;
      video.playsInline = true;
      video.loop = true;
      await video.play().catch(() => {});
      return { replay: true, getTracks: () => [] };
    }
    const stream = await open();
    if (!stream) return null;
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play().catch(() => {});
    if (await liveSource()) startUpload(video);
    return stream;
  }

  function stop(stream) {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stopUpload();
  }

  function loadDetector() {
    if (!detectorPromise) {
      detectorPromise = import(`${MP_URL}/vision_bundle.mjs`)
        .then(async ({ ObjectDetector, FilesetResolver }) => {
          const fileset = await FilesetResolver.forVisionTasks(`${MP_URL}/wasm`);
          return ObjectDetector.createFromOptions(fileset, {
            baseOptions: { modelAssetPath: MODEL_URL },
            runningMode: "VIDEO",
            categoryAllowlist: ["person"],
            scoreThreshold: 0.4,
            maxResults: 40,
          });
        })
        .catch(() => null);
    }
    return detectorPromise;
  }

  /**
   * video(object-fit: cover)를 기준으로 사람 박스를 container 좌표로 콜백.
   * onFaces([{left, top, width, height}]) / 반환: 정지 함수
   */
  function track(video, container, onFaces) {
    let running = true;
    let lastTime = -1;

    loadDetector().then((detector) => {
      if (!detector || !running) return;

      const loop = () => {
        if (!running) return;
        if (video.readyState >= 2 && video.currentTime !== lastTime) {
          lastTime = video.currentTime;
          const result = detect(detector, video);
          onFaces(toContainer(result.detections || [], video, container));
        }
        requestAnimationFrame(loop);
      };
      loop();
    });

    return () => {
      running = false;
    };
  }

  function toContainer(detections, video, container) {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    const scale = Math.max(cw / vw, ch / vh);
    const ox = (cw - vw * scale) / 2;
    const oy = (ch - vh * scale) / 2;

    return detections.map(({ boundingBox: b }) => ({
      left: ox + b.originX * scale,
      top: oy + b.originY * scale,
      width: b.width * scale,
      height: b.height * scale,
    }));
  }

  window.SV_CAM = { open, attach, stop, track, loadDetector, detect, replaySource, liveSource };
})();

/* ============================================================
 * 좌석별 인식 (웹캠 화면의 좌석 칸 ↔ 사람 위치)
 * ============================================================ */
/*
 * 좌석 영역: dummy/camera/seat-map.json (시험별)
 *  - columns: 웹캠 화면에서 왼쪽 → 오른쪽으로 보이는 열 순서
 *             카메라가 교탁 쪽에서 수험생을 바라보므로 배치도와 좌우가 반대 (D C B A)
 *  - rows:    화면 위 → 아래로 보이는 번호 순서 (뒷줄이 위, 앞줄이 아래)
 *  - area:    좌석 전체가 보이는 사각형의 네 꼭짓점 (영상 가로/세로 대비 0~1)
 *             네 꼭짓점 사이를 원근에 맞게 나눠 좌석 칸을 만듦 (앞줄일수록 크게)
 * 판정: 몇 초 동안 여러 프레임에서 사람을 찾고, 사람의 상반신 위치가 들어간 좌석 칸을 '착석'으로 봄
 * 백엔드 연결 시: SEAT_CHECK_API 에 주소를 넣으면 프레임을 서버로 보내 판정 결과를 받음
 */
(function () {
  // 예: "/api/seat-check" → POST multipart(image, examId) → { "present": ["A1", "B2", ...] }
  const SEAT_CHECK_API = null;

  const SAMPLE_MS = 2500; // 이 시간 동안 프레임을 모아서 판정
  const HIT_RATIO = 0.3; // 이 비율 이상의 프레임에서 사람이 잡힌 좌석 = 착석
  const BODY_Y = 0.3; // 사람 박스에서 좌석을 정하는 기준점 높이 (위에서 30% = 상반신)

  const DEFAULT_AREA = {
    topLeft: [0.18, 0.2],
    topRight: [0.82, 0.2],
    bottomRight: [1, 0.98],
    bottomLeft: [0, 0.98],
  };

  /** 시험의 좌석 영역. 설정이 없으면 수험생 좌석으로 기본 영역 생성 */
  function getMap(examId, students) {
    const m = SV_DATA.SEAT_MAPS[examId];
    if (m) return m;
    const cols = [...new Set(students.map((s) => s.seat[0]))].sort().reverse();
    const rows = Math.max(...students.map((s) => Number(s.seat.slice(1))));
    return {
      columns: cols,
      rows: Array.from({ length: rows }, (_, i) => rows - i),
      area: DEFAULT_AREA,
    };
  }

  /* 단위 정사각형 (u, v) → 좌석 영역 사각형 (원근 변환) */
  function homography({ topLeft: [x0, y0], topRight: [x1, y1], bottomRight: [x2, y2], bottomLeft: [x3, y3] }) {
    const sx = x0 - x1 + x2 - x3;
    const sy = y0 - y1 + y2 - y3;
    let g = 0;
    let h = 0;
    if (sx || sy) {
      const dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2;
      const den = dx1 * dy2 - dx2 * dy1;
      g = (sx * dy2 - dx2 * sy) / den;
      h = (dx1 * sy - sx * dy1) / den;
    }
    return [
      [x1 - x0 + g * x1, x3 - x0 + h * x3, x0],
      [y1 - y0 + g * y1, y3 - y0 + h * y3, y0],
      [g, h, 1],
    ];
  }

  function invert3([[a, b, c], [d, e, f], [g, h, i]]) {
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const det = a * A + b * B + c * C;
    return [
      [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
      [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
      [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
    ];
  }

  const apply = (M, x, y) => {
    const w = M[2][0] * x + M[2][1] * y + M[2][2];
    return [(M[0][0] * x + M[0][1] * y + M[0][2]) / w, (M[1][0] * x + M[1][1] * y + M[1][2]) / w];
  };

  /** 좌석 영역 계산기: cells (좌석별 꼭짓점, 0~1) + locate(x, y) → 좌석 | null */
  function layout(map) {
    const H = homography(map.area);
    const Hinv = invert3(H);
    const nc = map.columns.length;
    const nr = map.rows.length;

    const cells = [];
    map.rows.forEach((row, j) => {
      map.columns.forEach((col, i) => {
        const pts = [
          [i / nc, j / nr], [(i + 1) / nc, j / nr],
          [(i + 1) / nc, (j + 1) / nr], [i / nc, (j + 1) / nr],
        ].map(([u, v]) => apply(H, u, v));
        cells.push({ seat: `${col}${row}`, pts, center: apply(H, (i + 0.5) / nc, (j + 0.5) / nr) });
      });
    });

    function locate(x, y) {
      const [u, v] = apply(Hinv, x, y);
      if (!(u >= 0 && u < 1 && v >= 0 && v < 1)) return null;
      return `${map.columns[Math.floor(u * nc)]}${map.rows[Math.floor(v * nr)]}`;
    }

    return { cells, locate };
  }

  /** 지금 프레임의 사람 기준점들 (영상 대비 0~1, 박스 가로 중앙 · 상반신 높이) */
  function personPoints(detector, video) {
    const { detections = [] } = SV_CAM.detect(detector, video);
    return detections.map(({ boundingBox: b }) => [
      (b.originX + b.width / 2) / video.videoWidth,
      (b.originY + b.height * BODY_Y) / video.videoHeight,
    ]);
  }

  /**
   * 좌석별 착석 판정
   * onFrame(points): 프레임마다 사람 기준점 (미리보기 표시용)
   * 반환: { present: [좌석], ratio: { 좌석: 0~1 }, frames }
   */
  async function check(video, map, examId, onFrame = () => {}, seated = []) {
    if (await SV_CAM.liveSource()) return checkByLive(map, seated);
    if (SEAT_CHECK_API) return checkByServer(video, examId);

    const detector = await SV_CAM.loadDetector();
    if (!detector) throw new Error("사람 인식 모델을 불러오지 못했습니다");
    if (!video.videoWidth) throw new Error("카메라 영상이 없습니다");

    const { locate } = layout(map);
    const hits = {};
    let frames = 0;
    let lastTime = -1;
    const end = performance.now() + SAMPLE_MS;

    await new Promise((resolve) => {
      const loop = () => {
        if (performance.now() >= end) return resolve();
        if (video.readyState >= 2 && video.currentTime !== lastTime) {
          lastTime = video.currentTime;
          const faces = personPoints(detector, video);
          new Set(faces.map(([x, y]) => locate(x, y)).filter(Boolean)).forEach((seat) => {
            hits[seat] = (hits[seat] || 0) + 1;
          });
          frames++;
          onFrame(faces);
        }
        requestAnimationFrame(loop);
      };
      loop();
    });

    const ratio = {};
    for (const seat in hits) ratio[seat] = hits[seat] / Math.max(frames, 1);
    const present = Object.keys(ratio).filter((seat) => ratio[seat] >= HIT_RATIO);
    return { present, ratio, frames };
  }

  /* 웹캠 실시간: 서버가 카메라에서 책상을 스스로 찾음 (사람이 그린 좌석 영역 안 씀).
   * 책상 찾기를 처음부터 다시 하고(약 5초), 끝나면 입실 좌석에 찾은 사람을 맞춰 돌려받음 */
  async function checkByLive(map, present) {
    const post = (url, body) =>
      fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((r) => r.json());
    await post("/api/live/rescan", {});
    const limit = performance.now() + 30000;
    while (performance.now() < limit) {
      await new Promise((r) => setTimeout(r, 700));
      const res = await post("/api/live/seats", { seatMap: map, present });
      if (res.error) throw new Error(res.error);
      if (res.ready) return { present: res.matched, ratio: {}, frames: 1, seats: res.seats };
    }
    throw new Error("카메라에서 책상(사람)을 찾지 못했습니다");
  }

  /* 백엔드 판정: 현재 프레임을 JPEG 로 보내고 착석 좌석 목록을 받음 */
  async function checkByServer(video, examId) {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.85));

    const body = new FormData();
    body.append("image", blob, "frame.jpg");
    body.append("examId", examId);
    const res = await fetch(SEAT_CHECK_API, { method: "POST", body });
    if (!res.ok) throw new Error(`좌석 인식 서버 오류 (${res.status})`);
    const { present = [] } = await res.json();
    return { present, ratio: {}, frames: 1 };
  }

  window.SV_SEATCAM = { getMap, layout, check };
})();

/* ============================================================
 * 응시 현황 팝업
 * ============================================================ */
/* 응시 현황 확인 팝업 */
(function () {
  function markup({ total, present, absent }) {
    return `
      <div class="popup" role="dialog" aria-modal="true" aria-labelledby="popup-title">
        <div class="popup__content">
          <h1 class="popup__title" id="popup-title">응시 현황을 확인해 주세요</h1>
          <dl class="popup__stats">
            <div class="popup__stat"><dt>지원자</dt><dd>${total} 명</dd></div>
            <div class="popup__stat"><dt>응시생</dt><dd>${present} 명</dd></div>
            <div class="popup__stat"><dt>결시생</dt><dd>${absent} 명</dd></div>
          </dl>
        </div>
        <div class="popup__actions">
          <button type="button" class="btn popup__btn popup__btn--cancel" data-action="cancel">취소</button>
          <button type="button" class="btn btn--primary popup__btn" data-action="confirm">확인</button>
        </div>
      </div>`;
  }

  /**
   * container 안에 팝업을 띄움.
   * opts: { counts, onCancel, onConfirm, modal = true }
   */
  function open(container, { counts, onCancel, onConfirm, modal = true }) {
    const wrap = document.createElement("div");
    if (modal) wrap.className = "popup-backdrop";
    wrap.innerHTML = markup(counts);
    // 모달은 body 에 붙여 창 전체를 50% 검정으로 덮음
    (modal ? document.body : container).appendChild(wrap);

    const close = () => {
      wrap.remove();
      document.removeEventListener("keydown", onKey);
    };
    const onKey = (e) => {
      if (e.key === "Escape") {
        close();
        onCancel && onCancel();
      }
    };

    wrap.addEventListener("click", (e) => {
      const action = e.target.closest("[data-action]")?.dataset.action;
      if (action === "cancel" || e.target === wrap) {
        close();
        onCancel && onCancel();
      } else if (action === "confirm") {
        onConfirm && onConfirm();
      }
    });
    document.addEventListener("keydown", onKey);
    wrap.querySelector('[data-action="confirm"]').focus();
    return close;
  }

  window.SV_POPUP = { open };
})();

/* ============================================================
 * 행동 감지 설정 (실시간 감지)
 * ============================================================ */
/*
 * 행동 감지 설정
 * TODO: 행동 목록/판별은 백엔드 연결 후 정의 — 지금은 감지 없음 (경고가 나오지 않음)
 */
(function () {
  /**
   * 감지기 시작. phase: "during" | "after"
   * onDetect({ action, faceIndex }) 를 호출하도록 백엔드 연결 시 구현 / 반환: 정지 함수
   */
  const seenIds = new Set();

  function start(phase, getFaceCount, onDetect, opts = {}) {
    if (!opts.replay && !opts.live) return () => {};
    // 녹화 영상 재생 모드: 지금 영상 시각까지 나온 감지만 받음 (실시간처럼 미래는 안 봄) → 처음 보는 것만 알림
    const video = opts.video;
    // 이미 띄운 경고는 '시험 종료'로 감지를 다시 시작해도 또 띄우지 않음 (새 시험 시작 때만 비움)
    if (phase === "during") seenIds.clear();
    const seen = seenIds;
    let running = true;
    const poll = async () => {
      if (!running) return;
      try {
        // 실시간: 서버 시계가 '지금'이라 until 은 서버가 정함
        const r = await fetch(`/api/events?until=${opts.live ? 0 : video.currentTime}`, { cache: "no-store" });
        const d = await r.json();
        (d.events || []).forEach((e) => {
          if (seen.has(e.id)) return;
          seen.add(e.id);
          onDetect({ action: e.action, faceIndex: -1, seat: e.seat, box: e.box, t: e.t, id: e.id, cancel: e.cancel, module: e.module, detail: e.detail });
        });
      } catch (e) {}
      if (running) setTimeout(poll, 300);
    };
    poll();
    return () => {
      running = false;
    };
  }

  /** 녹화 영상 재생 모드 확인 (main/server.py 로 열었을 때만 켜짐) */
  async function replayStatus() {
    try {
      const r = await fetch("/api/status", { cache: "no-store" });
      return r.ok ? await r.json() : null;
    } catch (e) {
      return null;
    }
  }

  async function post(url, body) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return r.json();
  }

  /** 재생 모드: 종료 후 필기 판정 상태 ("대기" | "계산 중" | "완료 (..)" | "실패: ..") */
  async function writingStatus() {
    try {
      const r = await fetch(`/api/events?until=0`, { cache: "no-store" });
      return (await r.json()).writing;
    } catch (e) {
      return null;
    }
  }

  window.SV_BEHAVIOR = { start, replayStatus, post, writingStatus };
})();

/* ============================================================
 * 페이지별 동작 — <body data-page="..."> 값에 맞는 함수만 실행
 * ============================================================ */
const PAGES = {
  /* ---------- 온보딩 ---------- */
  "onboarding"() {
    const stage = document.querySelector(".onboarding");
    const screen = document.getElementById("screen");

    // 사라짐 시간을 바꾸면 styles.css 의 .onboarding__screen > * transition 도 같이 맞추기
    const SHOW_MS = 4000; // 로고 확대(2.5초) + 잠깐 머무름
    const LEAVE_MS = 600; // 온보딩 → 인증 (사라짐)

    // 새로 시작: 이전 감독 세션 정리
    sessionStorage.removeItem("supervision-state");

    let leaving = false;
    function leave() {
      if (leaving) return;
      leaving = true;
      stage.classList.add("is-leaving");
      setTimeout(() => location.replace(screen.href), LEAVE_MS);
    }

    setTimeout(leave, SHOW_MS);

    // 클릭하면 바로 인증으로 (건너뛰기)
    screen.addEventListener("click", (e) => {
      e.preventDefault();
      leave();
    });
  },

  /* ---------- 인증 ---------- */
  "auth"() {
    const stage = document.querySelector(".auth");
    const form = document.getElementById("auth-form");
    const input = document.getElementById("auth-input");
    const progress = document.querySelector(".auth__progress");
    const message = document.getElementById("auth-message");

    const FILL_DURATION = 2000; // 막대 바 2초 동안 채움

    let busy = false;

    function setResult(result, text) {
      stage.classList.toggle("is-error", result === "error");
      stage.classList.toggle("is-success", result === "success");
      message.textContent = text;
    }

    function submit() {
      if (busy) return;
      const code = input.value.trim();

      const locked = () => {
        const sec = YH_LIMIT.wait("auth-code");
        if (sec) setResult("error", `시도가 너무 많습니다. ${sec}초 뒤에 다시 입력해주세요`);
        return sec > 0;
      };
      if (locked()) return input.select();

      // 코드의 역할(관리자가 발급할 때 정함): 관리자 → 관리자 로그인 / 감독관 → 시험 정보 확인
      const who = SV_DATA.SUPERVISORS[code];
      const isAdmin = !!who && who.role === "관리자";

      // 틀림: 빨간 테두리 + 빨간 문구
      // 감독관 코드만 감독 상태(시험·고사실·명단)를 만듦. 관리자 코드는 상태 없이 관리자 로그인으로
      if (!who || (!isAdmin && !SV.login(code))) {
        YH_LIMIT.fail("auth-code");
        if (!locked()) setResult("error", "인증코드를 다시 입력해주세요");
        input.select();
        return;
      }
      YH_LIMIT.ok("auth-code");

      // 맞음: 초록 테두리 + 초록 문구 + 바로 막대 바 채우기
      busy = true;
      input.readOnly = true;
      setResult("success", "인증되었습니다");

      requestAnimationFrame(() => {
        stage.classList.add("is-loading");
        progress.setAttribute("aria-valuenow", "100");
      });
      setTimeout(() => {
        // [백엔드] 코드 확인은 서버(POST /api/auth/code → { role, examId, room })로 교체
        location.href = isAdmin ? "admin/login.html" : "supervision/exam-info.html";
      }, FILL_DURATION + 150);
    }

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      submit();
    });

    input.addEventListener("input", () => {
      if (busy) return;
      setResult(null, "");
      if (input.value.length === 6) submit();
    });
  },

  /* ---------- 시험 정보 확인 ---------- */
  "exam-info"() {
    // 감독관 코드에 저장된 시험 정보 표시
    const state = SV.load();
    const { exam, supervisor } = state;

    document.getElementById("supervisor-name").textContent = supervisor.name;

    const fields = {
      title: exam.title,
      datetime: exam.datetime,
      site: exam.site,
      room: exam.room,
      total: `${state.students.length}명`,
    };

    document.querySelectorAll("[data-field]").forEach((el) => {
      el.textContent = fields[el.dataset.field];
    });
  },

  /* ---------- 불일치 신고 (시험 정보 수정) ---------- */
  "mismatch-report"() {
    const state = SV.load();
    const form = document.getElementById("report-form");
    const keys = ["title", "datetime", "site", "room"];
    const input = (k) => document.getElementById(`f-${k}`);

    keys.forEach((k) => (input(k).value = state.exam[k] || ""));
    document.getElementById("f-total").textContent = `${state.students.length}명`;

    // 달력 아이콘: 날짜·시간 선택 → "2026년 11월 19일(목) 08:40" 형식으로 채움
    const picker = document.getElementById("f-picker");
    const DAYS = "일월화수목금토";
    const pad = (n) => String(n).padStart(2, "0");
    function toPicker(text) {
      const m = text.match(/(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일.*?(\d{1,2}):(\d{2})/);
      return m ? `${m[1]}-${pad(m[2])}-${pad(m[3])}T${pad(m[4])}:${m[5]}` : "";
    }
    function fromPicker(v) {
      const d = new Date(v);
      return `${d.getFullYear()}년 ${d.getMonth() + 1}월 ${d.getDate()}일(${DAYS[d.getDay()]}) ${pad(d.getHours())}:${pad(d.getMinutes())}`;
    }
    document.getElementById("cal-btn").addEventListener("click", () => {
      picker.value = toPicker(input("datetime").value);
      if (picker.showPicker) picker.showPicker();
      else picker.focus();
    });
    picker.addEventListener("change", () => {
      if (picker.value) input("datetime").value = fromPicker(picker.value);
    });

    // 수정 완료: 빈 칸이 있으면 그 칸으로, 아니면 저장 후 시험 정보 확인으로 (수정된 정보로 다시 확인)
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const empty = keys.find((k) => !input(k).value.trim());
      keys.forEach((k) => input(k).classList.toggle("is-invalid", !input(k).value.trim()));
      if (empty) {
        input(empty).focus();
        return;
      }
      SV.update((s) => {
        keys.forEach((k) => (s.exam[k] = input(k).value.trim()));
        const short = s.exam.site.match(/^제?\s*\d+\s*시험장/);
        s.exam.siteShort = short ? short[0] : s.exam.site;
      });
      location.href = "exam-info.html";
    });
  },

  /* ---------- 수험생 정보 확인 ---------- */
  "students"() {
    const rowsEl = document.getElementById("student-rows");
    let state = SV.load();

    SV_SEATS.render(document.getElementById("seat-chart"), state.students);

    function badge(student, field) {
      const on = student[field];
      const [label, mod] =
        field === "present"
          ? on ? ["입실완료", "present"] : ["미입실", "absent"]
          : on ? ["착용", "glasses"] : ["미착용", "no-glasses"];
      return `<button type="button" class="badge badge--${mod}" data-seat="${escapeHTML(student.seat)}" data-field="${field}" aria-pressed="${on}">${label}</button>`;
    }

    function render() {
      rowsEl.innerHTML = state.students
        .map(
          (s) => `
          <div class="student-table__row">
            <span>${escapeHTML(s.seat)}</span>
            <span>${escapeHTML(s.name)}</span>
            <span>${escapeHTML(s.examNo)}</span>
            ${badge(s, "present")}
            ${badge(s, "glasses")}
          </div>`
        )
        .join("");
    }

    // 배지 클릭: 미입실 ↔ 입실완료 / 미착용 ↔ 착용
    // 디폴트는 미입실 + 미착용. 미입실로 되돌리면 안경도 미착용으로 함께 되돌림
    rowsEl.addEventListener("click", (e) => {
      const btn = e.target.closest(".badge");
      if (!btn) return;
      const { seat, field } = btn.dataset;
      state = SV.update((s) => {
        const st = s.students.find((x) => x.seat === seat);
        st[field] = !st[field];
        if (field === "present" && !st.present) st.glasses = false;
      });
      const st = state.students.find((x) => x.seat === seat);
      const row = btn.closest(".student-table__row");
      btn.outerHTML = badge(st, field);
      if (field === "present") {
        const g = row.querySelector('.badge[data-field="glasses"]');
        if (g) g.outerHTML = badge(st, "glasses");
      }
    });

    // 다음 화살표 → 응시 현황 팝업
    document.getElementById("next-btn").addEventListener("click", () => {
      SV_POPUP.open(document.querySelector(".stage"), {
        counts: SV.counts(state),
        onConfirm: () => (location.href = "camera-check.html"),
      });
    });

    render();
  },

  /* ---------- 응시 현황 팝업 (단독 미리보기) ---------- */
  "popup-preview"() {
    SV_POPUP.open(document.getElementById("popup-root"), {
      counts: SV.counts(SV.load()),
      modal: false,
      onCancel: () => (location.href = "student-info.html"),
      onConfirm: () => (location.href = "camera-check.html"),
    });
  },

  /* ---------- 카메라 연결 확인 ---------- */
  "camera-check"() {
    const video = document.getElementById("cam-video");
    const seatChart = document.getElementById("seat-chart");
    const nextHint = document.getElementById("next-hint");

    let state = SV.update((s) => {
      // 새로고침 중 끊긴 '점검 중' 상태는 대기로 되돌림
      for (const k in s.checks) if (s.checks[k] === "running") s.checks[k] = "wait";
    });

    /* ---------- 상태 표시 ---------- */
    const VIEW = {
      wait:    { pill: "wait", text: "점검 대기", btn: "점검 실행", disabled: false },
      running: { pill: "wait", text: "점검 중",   btn: "점검 실행", disabled: true },
      done:    { pill: "done", text: "점검 완료", btn: "점검 실행", disabled: true },
      missing: { pill: "miss", text: "인식 누락", btn: "좌석 재점검", disabled: false, wide: true },
      fail:    { pill: "miss", text: "연결 실패", btn: "점검 실행", disabled: false },
      error:   { pill: "miss", text: "인식 실패", btn: "점검 실행", disabled: false },
    };

    // 항목별 버튼 문구 (없으면 상태별 기본 문구)
    const BTN_LABEL = { camera: "카메라 켜기" };

    function renderCheck(key) {
      const v = VIEW[state.checks[key]];
      const el = document.querySelector(`[data-check="${key}"] .check-list__status`);
      // 문구를 바꾼 버튼은 글자 길이에 맞춰 폭 조절 (좌우 여백은 '점검 실행'과 같게)
      // 상태 칸·버튼 칸은 styles.css 에서 고정 열 + 가운데 정렬 (모든 줄이 같은 위치)
      const fit = !!BTN_LABEL[key];
      const cls = fit ? " check-btn--fit" : v.wide ? " check-btn--wide" : "";
      el.innerHTML = `
        <span class="pill pill--${v.pill}"><img src="../icon/status-dot-${v.pill}.svg" alt="" />${v.text}</span>
        <button type="button" class="check-btn${cls}" data-run="${key}" ${v.disabled ? "disabled" : ""}>${BTN_LABEL[key] || v.btn}</button>`;
    }

    const seatEls = SV_SEATS.render(seatChart, state.students);

    // 미입실 = 회색 책상, 인식 누락 = 빨간색
    function renderSeats() {
      state.students.forEach((s) => {
        const el = seatEls[s.seat];
        el.classList.toggle("seat--empty", !s.present);
        el.classList.toggle("seat--missing", s.present && state.faceMissing.includes(s.seat));
      });
    }

    /* ---------- 웹캠 미리보기: 사람 박스 ---------- */
    // 좌석 칸은 화면에 보여주지 않음 (좌석 판정은 SV_SEATCAM / 백엔드가 내부에서 처리)
    const examId = state.supervisor.examId;
    const seatMap = SV_SEATCAM.getMap(examId, state.students);
    const preview = document.getElementById("cam-preview");
    const previewFaces = document.getElementById("cam-faces");
    let stopTracking = null;

    function startTracking() {
      if (stopTracking) return;
      stopTracking = SV_CAM.track(video, preview, (boxes) => {
        previewFaces.innerHTML = boxes
          .map(
            (b) =>
              `<span class="face-box face-box--ok" style="left:${b.left}px;top:${b.top}px;width:${b.width}px;height:${b.height}px"></span>`
          )
          .join("");
      });
    }

    function render() {
      ["camera", "face", "storage"].forEach(renderCheck);
      renderSeats();
      const allDone = Object.values(state.checks).every((v) => v === "done");
      nextHint.hidden = !(allDone || replayMode); // 재생 모드는 점검 없이도 다음으로

    }

    function setCheck(key, value, patch) {
      state = SV.update((s) => {
        s.checks[key] = value;
        if (patch) patch(s);
      });
      render();
    }

    /* ---------- 점검 ---------- */
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    let stream = null;

    async function connectCamera() {
      if (stream) return true;
      stream = await SV_CAM.attach(video);
      const ok = !!stream;
      video.hidden = !ok;
      if (ok) startTracking();
      return ok;
    }

    const runners = {
      // 카메라가 연결되어 있는지 확인
      async camera() {
        setCheck("camera", "running");
        const ok = await connectCamera();
        await wait(600);
        setCheck("camera", ok ? "done" : "fail");
      },

      // 좌석별 인식: 입실한 좌석 칸에 사람이 없으면 인식 누락
      async face() {
        if (state.checks.camera !== "done") await runners.camera();
        if (state.checks.camera !== "done") return;

        setCheck("face", "running");
        try {
          const result = await SV_SEATCAM.check(video, seatMap, examId, () => {},
            state.students.filter((s) => s.present).map((s) => s.seat));
          const detected = new Set(result.present);
          const missing = state.students
            .filter((s) => s.present && !detected.has(s.seat))
            .map((s) => s.seat);
          setCheck("face", missing.length ? "missing" : "done", (s) => {
            s.faceMissing = missing;
          });
        } catch (e) {
          console.warn(e);
          setCheck("face", "error");
        }
      },

      // 영상 저장 공간 확인
      async storage() {
        setCheck("storage", "running");
        let ok = true;
        if (navigator.storage && navigator.storage.estimate) {
          const { quota = Infinity, usage = 0 } = await navigator.storage.estimate();
          ok = quota - usage > 500 * 1024 * 1024; // 500MB 이상 여유
        }
        await wait(900);
        setCheck("storage", ok ? "done" : "fail");
      },
    };

    document.querySelector(".check-list").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-run]");
      if (btn && !btn.disabled) runners[btn.dataset.run]();
    });

    /* ---------- 시작 ---------- */
    let replayMode = false;
    render();
    SV_CAM.replaySource().then((src) => {
      replayMode = !!src;
      render();
    });
    // 이미 연결 확인을 마쳤다면 미리보기 다시 연결
    if (state.checks.camera === "done") {
      connectCamera().then((ok) => {
        if (!ok) setCheck("camera", "fail");
      });
    }
    window.addEventListener("pagehide", () => {
      if (stopTracking) stopTracking();
      SV_CAM.stop(stream);
    });
  },

  /* ---------- 웹캠 전체화면 ---------- */
  "webcam-full"() {
    const state = SV.load();
    const { total, present } = SV.counts(state);

    // 좌측 하단: 시험 정보의 시험장 + 시험실 / 우측 하단: 응시생/지원자
    document.getElementById("room-label").textContent = `${state.exam.siteShort} ${state.exam.room}`;
    document.getElementById("count-label").textContent = `${present}/${total}명 모니터링 중`;

    const view = document.getElementById("view");
    const video = document.getElementById("cam-video");
    const faces = document.getElementById("faces");

    let stream = null;

    function drawFaces(boxes) {
      faces.innerHTML = boxes
        .map(
          (b) =>
            `<span class="face-box face-box--ok" style="left:${b.left}px;top:${b.top}px;width:${b.width}px;height:${b.height}px"></span>`
        )
        .join("");
    }

    SV_CAM.attach(video).then((s) => {
      if (!s) return; // 카메라 없음 → 검정 기본 화면 유지
      stream = s;
      video.hidden = false;
      SV_CAM.track(video, view, drawFaces);
    });

    window.addEventListener("pagehide", () => SV_CAM.stop(stream));
  },

  /* ---------- 실시간 감지 ---------- */
  "live"() {
    const $ = (id) => document.getElementById(id);

    let state = SV.load();
    const { total, present } = SV.counts(state);
    const presentStudents = state.students.filter((s) => s.present);

    $("room-label").textContent = `${state.exam.siteShort} ${state.exam.room}`;
    $("count-label").textContent = `${present}/${total}명 모니터링 중`;

    /* ---------- 단계: 촬영 시작 → 시험 시작 → 시험 종료 → 촬영 종료 ---------- */
    const STEPS = [
      { label: "촬영 시작", icon: "video.svg" }, // 0: 대기
      { label: "시험 시작", icon: "play.svg" }, // 1: 촬영 중
      { label: "시험 종료", icon: "stop-circle.svg" }, // 2: 시험 중 (행동 감지)
      { label: "촬영 종료", icon: "video-off.svg" }, // 3: 시험 종료 후 (종료 후 행동 감지)
    ];
    let step = 0;

    function renderControl() {
      $("control-label").textContent = STEPS[step].label;
      $("exam-status").hidden = step !== 2; // 시험 시작 ~ 시험 종료 사이에만 '시험 중'
      $("control-icon").src = `../icon/${STEPS[step].icon}`;
    }

    /* ---------- 시계 ---------- */
    let startedAt = 0;
    let clockTimer = null;
    const elapsed = () => (startedAt ? Date.now() - startedAt : 0);

    function startClock() {
      startedAt = Date.now();
      $("clock-wrap").classList.add("is-recording");
      clockTimer = setInterval(() => ($("clock").textContent = SV.formatClock(elapsed())), 250);
    }

    function stopClock() {
      clearInterval(clockTimer);
      $("clock").textContent = SV.formatClock(elapsed());
      $("clock-wrap").classList.remove("is-recording");
    }

    /* ---------- 카메라 / 사람 박스 ---------- */
    const view = $("view");
    const video = $("cam-video");
    let stream = null;
    let liveBoxes = null; // 실시간 인식 결과 (카메라 없으면 null)

    const flags = new Map(); // faceIndex → { action, until }
    const seatFlags = new Map(); // (재생 모드) 좌석 → { action, until, box(영상 기준 0~1) }
    let replay = null; // 재생 모드 상태 (/api/status)
    let live = null; // 웹캠 실시간 모드 상태 (main/server.py --live)
    const FLAG_MS = 4000;

    const currentBoxes = () => liveBoxes || []; // 카메라가 없으면 박스 없음

    function renderFaces() {
      // 실시간: 화면 좌표 / 예시: 예시 화면(723x367) 좌표
      // 촬영 시작 전에도 사람 프레임을 보여줌 (카메라가 켜지면 바로)
      const target = liveBoxes ? $("faces") : $("faces-sample");
      const now = Date.now();
      target.innerHTML = currentBoxes()
        .map((b, i) => {
          const flag = flags.get(i);
          const warn = flag && flag.until > now;
          const box = `<span class="face-box face-box--${warn ? "warn" : "ok"}" style="left:${b.left}px;top:${b.top}px;width:${b.width}px;height:${b.height}px"></span>`;
          const label = warn
            ? `<span class="face-label" style="left:${b.left}px;top:${b.top - 20}px;min-width:${b.width}px">${escapeHTML(flag.action)}</span>`
            : "";
          return box + label;
        })
        .join("") + seatFlagHTML(now);
    }

    // 재생 모드: 백엔드가 준 사람 박스(영상 기준 0~1)를 화면(object-fit: cover) 좌표로 그림
    function seatFlagHTML(now) {
      if (!(replay || live) || !video.videoWidth) return "";
      const vw = video.videoWidth, vh = video.videoHeight;
      const cw = view.clientWidth, ch = view.clientHeight;
      const scale = Math.max(cw / vw, ch / vh);
      const ox = (cw - vw * scale) / 2, oy = (ch - vh * scale) / 2;
      let html = "";
      const vt = video.currentTime;
      seatFlags.forEach((f, seat) => {
        if (f.until <= vt || !f.box) return;
        const [x1, y1, x2, y2] = f.box;
        const l = ox + x1 * vw * scale, t = oy + y1 * vh * scale;
        const w = (x2 - x1) * vw * scale, h = (y2 - y1) * vh * scale;
        html += `<span class="face-box face-box--warn" style="left:${l}px;top:${t}px;width:${w}px;height:${h}px"></span>`;
        html += `<span class="face-label" style="left:${l}px;top:${t - 20}px;min-width:${w}px">${escapeHTML(seat + " " + f.action)}</span>`;
      });
      return html;
    }

    const camReady = SV_BEHAVIOR.replayStatus().then((st) => {
      if (st && st.live) live = st; // 영상 없음 → 아래 웹캠 경로 (attach 가 프레임을 서버로 보냄)
      if (st && st.video) {
        // 녹화 영상 재생 모드: 웹캠 대신 영상, '촬영 시작'에 재생
        replay = st;
        video.src = st.video;
        video.muted = true;
        video.playsInline = true;
        video.preload = "auto";
        video.hidden = false;
        $("cam-fallback").hidden = true;
        liveBoxes = [];
        SV_CAM.track(video, view, (boxes) => {
          liveBoxes = boxes;
          renderFaces();
        });
        return;
      }
      return SV_CAM.attach(video).then((s) => {
        if (!s) return;
        stream = s;
        video.hidden = false;
        $("cam-fallback").hidden = true;
        liveBoxes = [];
        SV_CAM.track(video, view, (boxes) => {
          liveBoxes = boxes;
          renderFaces();
        });
      });
    });

    // 예시 화면/경고 만료 갱신 (재생 모드는 영상 시각에 맞춰 자주)
    setInterval(renderFaces, 100);

    /* ---------- 녹화 ---------- */
    let recorder = null;
    let recordedBytes = 0;

    // 실시간(웹캠) 모드: 녹화 조각을 서버로 보내 main/recordings 에 쌓음 → 관리자 영상 검토에서 그 영상을 봄
    let recName = null;
    let uploadChain = Promise.resolve();

    async function startRecording() {
      if (!stream || !window.MediaRecorder) return;
      try {
        if (live) {
          const r = await fetch("/api/live/record/start", { method: "POST" }).then((x) => x.json());
          recName = r.name || null;
        }
        recorder = new MediaRecorder(stream, { videoBitsPerSecond: 1500000 });
        recorder.ondataavailable = (e) => {
          recordedBytes += e.data.size;
          if (recName && e.data.size) {
            // 조각 순서가 바뀌지 않도록 하나씩 차례로
            uploadChain = uploadChain.then(() =>
              fetch(`/api/live/record/${recName}`, { method: "POST", body: e.data }).catch(() => {})
            );
          }
        };
        recorder.start(1000);
      } catch (e) {
        recorder = null;
      }
    }

    function stopRecording() {
      return new Promise((resolve) => {
        if (!recorder || recorder.state === "inactive") return resolve();
        recorder.onstop = async () => {
          if (recName) {
            await uploadChain; // 남은 조각을 다 보낸 뒤 끝 알림
            await fetch(`/api/live/record/${recName}/end`, { method: "POST" }).catch(() => {});
            recName = null;
          }
          resolve();
        };
        recorder.stop();
      });
    }

    /* ---------- 행동 감지 ---------- */
    let stopDetector = () => {};
    const alerts = [];
    let unread = 0;


    /* ---------- 경고 카드 ---------- */
    // 이 행동일 때만 카드를 띄움 (다른 행동은 알림 목록·박스에만)
    // 12/17: 두리번거리기·물건 건네기는 카드에서 뺌 (오탐이 많아 알림 목록·머리 위에만)
    // 쪽지는 시험지 든 것 등과 구분이 약해 "의심"으로 표시 (12/17)
    const WARNING_ACTIONS = ["종료 후 작성", "쪽지 사용 의심", "휴대폰 사용"];
    let warningTimer = null;

    function showWarning({ action, seat, name, examNo }) {
      if (!WARNING_ACTIONS.includes(action)) return;
      $("warning-action").textContent = action;
      $("warning-seat").textContent = seat;
      $("warning-name").textContent = name;
      $("warning-no").textContent = examNo;
      $("warning").hidden = false;
      clearTimeout(warningTimer);
      warningTimer = setTimeout(() => ($("warning").hidden = true), FLAG_MS);
    }

    // 모양 확인용: live.html?alert=demo → 5개 행동의 카드를 차례로 띄움 (알림 목록에는 남기지 않음)
    if (new URLSearchParams(location.search).get("alert") === "demo") {
      const student = presentStudents[0] || state.students[0];
      let i = 0;
      const next = () => student && showWarning({ ...student, action: WARNING_ACTIONS[i++ % WARNING_ACTIONS.length] });
      next();
      setInterval(next, FLAG_MS);
    }

    function onDetect({ action, faceIndex, seat, box, id, cancel, t, module, detail }) {
      if (cancel) {
        // 재생 모드: 먼저 띄운 경고가 검증에서 탈락 → 알림 목록과 화면 박스에서 지움
        const i = alerts.findIndex((a) => a.id === cancel);
        if (i >= 0) alerts.splice(i, 1);
        seatFlags.delete(seat);
        state = SV.update((s) => (s.session.alerts = alerts));
        renderAlerts();
        renderFaces();
        return;
      }
      if (faceIndex >= 0) flags.set(faceIndex, { action, until: Date.now() + FLAG_MS });
      if (seat) {
        // 재생 모드: 알림 받은 영상 시각부터 4초 표시 (끝 시각은 실시간에선 모르므로 안 씀). 같은 좌석에 겹치면 행동을 이어 붙임
        const old = seatFlags.get(seat);
        const until = video.currentTime + FLAG_MS / 1000;
        const live = old && old.until > video.currentTime;
        seatFlags.set(seat, {
          action: live && !old.action.includes(action) ? `${old.action}·${action}` : action,
          box,
          until: live ? Math.max(old.until, until) : until,
        });
      }

      const pool = presentStudents.length ? presentStudents : state.students;
      // 백엔드가 좌석을 주면 그 좌석 학생, 아니면 예전처럼 얼굴 순서
      const student =
        (seat && state.students.find((s) => s.seat === seat)) || pool[Math.max(faceIndex, 0) % pool.length];
      const alert = {
        time: SV.formatClock(elapsed()),
        action,
        seat: student.seat,
        name: student.name,
        examNo: student.examNo,
        id,
        // 재생 모드: 영상 시각·판정 모델·이유 (머리 위 표시는 4초 뒤 사라지므로 목록에서 확인)
        videoTime: typeof t === "number" ? SV.formatClock(t * 1000) : "",
        why: [module, detail].filter(Boolean).join(" · "),
      };
      alerts.unshift(alert);
      showWarning(alert);
      if (!panelOpen) unread += 1;

      state = SV.update((s) => (s.session.alerts = alerts));
      renderAlerts();
      renderFaces();
    }

    function startDetector(phase) {
      stopDetector();
      stopDetector = SV_BEHAVIOR.start(phase, () => currentBoxes().length, onDetect, { replay: !!replay, live: !!live, video });
    }

    /* ---------- 알림 사이드바 ---------- */
    let panelOpen = false;

    function renderAlerts() {
      $("alert-list").innerHTML = alerts
        .map(
          (a) => `
          <li class="alert-item${a.videoTime ? " alert-item--why" : ""}">
            <span class="alert-item__time">${escapeHTML(a.time)}</span>
            <span class="alert-item__action">${escapeHTML(a.action)}</span>
            <span class="alert-item__seat">${escapeHTML(a.seat)}</span>
            <span class="alert-item__name">${escapeHTML(a.name)}</span>
            <span class="alert-item__no">${escapeHTML(a.examNo)}</span>
            ${a.videoTime ? `<span class="alert-item__why" title="${escapeHTML(a.why || "")}">영상 ${escapeHTML(a.videoTime)}${a.why ? " · " + escapeHTML(a.why) : ""}</span>` : ""}
          </li>`
        )
        .join("");
      $("alert-empty").hidden = alerts.length > 0;
      $("bell-badge").hidden = unread === 0;
      $("bell-count").textContent = unread > 9 ? "9+" : unread;
    }

    $("bell").addEventListener("click", () => {
      panelOpen = !panelOpen;
      $("alert-panel").classList.toggle("is-open", panelOpen);
      $("bell").setAttribute("aria-expanded", String(panelOpen));
      if (panelOpen) unread = 0;
      renderAlerts();
    });

    /* ---------- 버튼 동작 ---------- */
    $("control-btn").addEventListener("click", async () => {
      if (step === 0) {
        // 촬영 시작: 시계 시작 + 녹화
        await camReady;
        startClock();
        if (replay) video.play().catch(() => {});
        else await startRecording();
        step = 1;
      } else if (step === 1) {
        // 시험 시작: 행동 감지 시작 (재생·실시간 모드: 입실 학생·좌석 배치·안경 여부를 백엔드로)
        if (replay || live) {
          const examId = state.supervisor.examId;
          const res = await SV_BEHAVIOR.post("/api/exam/start", {
            t: video.currentTime,
            examId,
            room: state.exam.room, // 관리자 '전체 기록'에서 고사실 구분
            students: state.students,
            seatMap: SV_SEATCAM.getMap(examId, state.students),
          });
          console.log("[재생] 시험 시작", res);
        }
        startDetector("during");
        step = 2;
      } else if (step === 2) {
        // 시험 종료: 종료 후 행동 감지
        if (replay || live) await SV_BEHAVIOR.post("/api/exam/end", { t: video.currentTime });
        startDetector("after");
        step = 3;
      } else {
        // 촬영 종료
        await finish();
        return;
      }
      renderControl();
      renderFaces();
    });

    async function finish() {
      $("control-btn").disabled = true;
      if (replay) {
        // 재생 모드: 종료 후 필기 판정이 끝날 때까지 기다렸다가 끝냄 (결과 알림을 받은 뒤 종료)
        $("control-label").textContent = "종료 후 행동 판정 중…";
        for (let i = 0; i < 120; i++) {
          const w = await SV_BEHAVIOR.writingStatus();
          if (w !== "계산 중") break;
          await new Promise((r) => setTimeout(r, 500));
        }
        await new Promise((r) => setTimeout(r, 700)); // 마지막 알림 받기
      }
      stopDetector();
      clearTimeout(warningTimer);
      $("warning").hidden = true;
      stopClock();
      if (replay) video.pause();
      await stopRecording();

      const ms = elapsed();
      SV.update((s) => {
        s.session.elapsedMs = ms;
        s.session.recordedBytes = recordedBytes;
        s.session.alerts = alerts;
        s.transfer = { status: "ready", progress: 0 };
      });

      // 3초 전환 애니메이션 후 데이터 전송 페이지로
      $("leave").hidden = false;
      setTimeout(() => {
        SV_CAM.stop(stream);
        location.href = "behavior-log.html"; // 행동 누적 기록 확인 → 데이터 전송
      }, 3000);
    }

    renderControl();
    renderAlerts();
    window.addEventListener("pagehide", () => SV_CAM.stop(stream));
  },

  /* ---------- 수험생별 행동 누적 기록 (촬영 종료 → 이 화면 → 데이터 전송) ---------- */
  /* 관리자 화면 '수험생별 행동 누적 기록'(admin.js BEHAVIORS·점수 규칙)과 같은 표를, 이 감독관 고사실의 학생만 */
  "behavior-log"() {
    const state = SV.load();
    const session = state.session || {};
    // 행동 이름(경고 카드·알림 목록에 쓰는 말) → 표 열 키. 귀 만지기는 상세(왼/오른)로 나눔. admin_log.py 와 같은 규칙
    const KEY = {
      "두리번거리기": "look", "자리 비움": "away", "안경 착용": "glasses", "안경 벗음": "glasses", "몸 기울기": "tilt",
      "손 책상 아래": "wrist", "쪽지 사용 의심": "note", "물건 건네기": "pass", "물건 건네기 의심": "pass",
      "휴대폰 사용": "phone", "종료 후 작성": "write", "손 내리고 숙임 (휴대폰 등 의심)": "posture",
    };
    // 표에 보이는 7개 열 (관리자 표와 같음) + 점수에만 들어가는 나머지 (per = 1회당, once = 한 번이라도 있으면)
    const SHOWN = [
      { key: "look", label: "두리번거리기", per: 1 },
      { key: "away", label: "자리비움", once: 10 },
      { key: "glasses", label: "안경유무", once: 10 },
      { key: "earL", label: "왼쪽 귀", per: 1 },
      { key: "earR", label: "오른쪽 귀", per: 1 },
      { key: "tilt", label: "몸 기울기 변화", per: 1 },
      { key: "wrist", label: "손목 책상 위 X", per: 2 },
    ];
    const HIDDEN = [
      { key: "note", once: 10 }, { key: "pass", once: 10 }, { key: "phone", once: 10 }, { key: "write", once: 10 },
      { key: "posture", per: 2 },
    ];
    const points = (b, n) => (!n ? 0 : b.once ? b.once : n * b.per);
    const keyOf = (a) => (a.action === "귀 만지기" ? (/right_ear/.test(a.why || "") ? "earR" : "earL") : KEY[a.action]);

    // 이 고사실 학생(state.students = 관리자가 저장한 이 고사실 명단)별 횟수 =
    //   더미 기록(dummy/report/events.json, 수험번호로 맞춤) + 이번 시험에서 감독관 화면이 실제로 감지한 경고(session.alerts)
    const room = state.exam.room;
    const esc = escapeHTML;
    const dummyEvents = () =>
      fetch("../dummy/report/events.json", { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : []))
        .then((list) => (list.find((e) => e.examId === state.supervisor.examId) || {}).events || [])
        .catch(() => []);

    function build(dummy) {
      return state.students
        .map((st) => {
          const counts = {};
          if (!st.present) return { st, counts, total: 0 }; // 결시: 행동 기록이 없음
          const add = (k) => k && (counts[k] = (counts[k] || 0) + 1);
          dummy.forEach((e) => e.examNo === st.examNo && add(e.behavior)); // 더미
          (session.alerts || []).forEach((a) => {
            // 실제 경고: 수험번호가 있으면 수험번호로, 없으면 좌석으로 그 학생 것인지 맞춤
            if (a.examNo && st.examNo ? a.examNo === st.examNo : a.seat === st.seat) add(keyOf(a));
          });
          const total = [...SHOWN, ...HIDDEN].reduce((sum, b) => sum + points(b, counts[b.key] || 0), 0);
          return { st, counts, total };
        })
        .sort((a, b) => b.total - a.total || a.st.seat.localeCompare(b.st.seat, "ko", { numeric: true }));
    }
    // 확인 표시: 수험번호별 '확인필요' / '이상없음' (서버 marks 에 저장 → 관리자 표에도 같이 보임. 서버가 없으면 이 브라우저에만)
    const examId = state.supervisor.examId;
    const getMarks = () =>
      fetch("/api/data/marks", { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null)
        .then((m) => m || JSON.parse(localStorage.getItem("yh:marks") || "[]"));
    let markQueue = Promise.resolve(); // 저장은 눌린 순서대로 하나씩 (연달아 눌러도 서로 덮어쓰지 않게)
    const saveMark = (examNo, status) =>
      (markQueue = markQueue.then(async () => {
        const list = (await getMarks()).filter((m) => !(m.examId === examId && m.examNo === examNo)); // 최신 목록에 덮어쓰기
        if (status) list.push({ examId, examNo, status });
        localStorage.setItem("yh:marks", JSON.stringify(list));
        await fetch("/api/data/marks", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(list) }).catch(() => {});
      }));
    Promise.all([dummyEvents(), getMarks()]).then(([dummy, marks]) => {
      const status = Object.fromEntries(marks.filter((m) => m.examId === examId).map((m) => [m.examNo, m.status]));
      draw(build(dummy), status);
    });

    function draw(rows, status) {
      const absent = rows.filter((r) => !r.st.present).length;
      document.getElementById("sub").textContent = `${room} · 수험자 ${rows.length}명${absent ? ` (결시 ${absent}명)` : ""}`;
      document.getElementById("head").innerHTML = ["고사실", "좌석", "이름", "수험번호", ...SHOWN.map((b) => b.label), "누적 점수", "확인"]
        .map((h) => `<span>${esc(h)}</span>`)
        .join("");
      const flag = (examNo) => {
        const check = status[examNo] === "check";
        return `<button type="button" class="badge ${check ? "badge--check" : "badge--ok"}" data-no="${esc(examNo)}" aria-pressed="${check}">${check ? "확인필요" : "이상없음"}</button>`;
      };
      // 숫자 4단계 색: 그 학생 안에서 점수 기여 순위 1위 t1(가장 진하고 굵게) … 4위 이하 t4(회색). 0 은 zero
      const tier = (ranks, p) => "t" + Math.min(ranks.indexOf(p) + 1, 4);
      document.getElementById("rows").innerHTML = rows.length
        ? rows
            .map(({ st, counts, total }) => {
              if (!st.present) {
                const dash = SHOWN.map(() => `<span class="zero">-</span>`).join("");
                return `<div class="blog-row absent"><span>${esc(room)}</span><span>${esc(st.seat)}</span><span>${esc(st.name)}</span><span>${esc(st.examNo)}</span>${dash}<span class="zero">-</span><span class="zero">결시</span></div>`;
              }
              const pts = SHOWN.map((b) => points(b, counts[b.key] || 0));
              const ranks = [...new Set(pts.filter((p) => p > 0))].sort((a, c) => c - a);
              const cells = SHOWN.map((b, i) => {
                const n = counts[b.key] || 0;
                return n
                  ? `<span class="${tier(ranks, pts[i])}" title="${esc(b.label)} ${n}회 → ${pts[i]}점">${n}</span>`
                  : `<span class="zero">0</span>`;
              }).join("");
              return `<div class="blog-row"><span>${esc(room)}</span><span>${esc(st.seat)}</span><span>${esc(st.name)}</span><span>${esc(st.examNo)}</span>${cells}<span class="total" title="두리번거리기·왼쪽 귀·오른쪽 귀·몸 기울기 변화 1회당 1점, 손목 책상 위 X·손 내리고 숙임 1회당 2점, 자리비움·안경유무·쪽지·물건 건네기·휴대폰·종료 후 작성은 1번이라도 있으면 10점">${total}점</span>${flag(st.examNo)}</div>`;
            })
            .join("")
        : `<p class="blog__empty">이 고사실의 수험자 명단이 없습니다.</p>`;
    }

    document.getElementById("rows").addEventListener("click", (e) => {
      const btn = e.target.closest(".badge");
      if (!btn) return;
      const check = btn.getAttribute("aria-pressed") !== "true"; // 누를 때마다 확인필요 ↔ 이상없음
      btn.setAttribute("aria-pressed", String(check));
      btn.classList.toggle("badge--check", check);
      btn.classList.toggle("badge--ok", !check);
      btn.textContent = check ? "확인필요" : "이상없음";
      saveMark(btn.dataset.no, check ? "check" : null);
    });

    document.getElementById("next-btn").addEventListener("click", () => (location.href = "transfer.html"));
  },

  /* ---------- 데이터 전송 ---------- */
  "transfer"() {
    const $ = (id) => document.getElementById(id);
    const stage = $("stage");

    let state = SV.load();
    const session = state.session || {};

    /* ---------- 전송할 데이터 크기 ---------- */
    const GB = 1024 ** 3;
    const MB = 1024 ** 2;
    // 녹화 용량이 없으면(카메라 없음) 녹화 시간 기준 추정, 녹화도 없으면 0
    const totalBytes =
      session.recordedBytes > 0
        ? session.recordedBytes
        : session.elapsedMs > 0
          ? (session.elapsedMs / 1000) * 2.5 * MB
          : 0;

    const TRANSFER_MS = 10000; // 데모 전송 시간

    /* ---------- 서버 연결 확인 ----------
     * 백엔드 연결 시 TRANSFER_API 에 서버 주소를 넣으면 `${TRANSFER_API}/health` 응답으로 판단.
     * 지금(null)은 데모: 인터넷 연결 여부로 판단. 주소 끝에 ?server=off 를 붙이면 미연결 화면 확인 가능 */
    const TRANSFER_API = null;
    const forceOff = new URLSearchParams(location.search).get("server") === "off";
    let serverOk = !TRANSFER_API && !forceOff && navigator.onLine; // 첫 화면 깜빡임 방지용 초기값

    async function checkServer() {
      if (forceOff) return false;
      if (!TRANSFER_API) return navigator.onLine;
      try {
        const res = await fetch(`${TRANSFER_API}/health`, { cache: "no-store" });
        return res.ok;
      } catch {
        return false;
      }
    }

    function formatSize(bytes) {
      return bytes >= GB ? `${(bytes / GB).toFixed(1)}GB` : `${(bytes / MB).toFixed(1)}MB`;
    }

    function formatEta(ms) {
      const sec = Math.max(0, Math.ceil(ms / 1000));
      return `약 ${Math.floor(sec / 60)}분 ${sec % 60}초`;
    }

    /* ---------- 상태: ready → sending → done ---------- */
    let transfer = state.transfer || { status: "ready", progress: 0 };
    let timer = null;

    function save() {
      state = SV.update((s) => (s.transfer = transfer));
    }

    function render() {
      const { status } = transfer;
      const p = transfer.progress;
      const pct = Math.round(p * 100);
      stage.dataset.status = status;
      const offline = status === "ready" && !serverOk;
      stage.dataset.server = offline ? "off" : "on";
      $("send-btn").disabled = offline;

      const text = {
        ready: offline
          ? ["서버에 연결되지 않았습니다", "서버를 연결해주세요. 연결 후 전송 상태 새로고침을 눌러주세요."]
          : ["시험 데이터 전송 전", "녹화 영상과 운영 로그를 서버로 전송해주세요."],
        sending: ["시험 데이터 전송 중...", "녹화 영상과 운영 로그를 서버로 전송하고 있습니다."],
        done: ["시험 데이터 전송 완료", "녹화 영상과 운영 로그가 서버에 안전하게 저장되었습니다."],
      }[status];
      $("label").textContent = text[0];
      $("sub").textContent = text[1];

      $("percent").textContent = `${pct}\u00A0%`; // 숫자와 % 사이 띄어쓰기 한 칸 (줄바꿈 안 되는 공백)
      $("progress-fill").style.width = `${p * 100}%`;
      $("progress").setAttribute("aria-valuenow", String(pct));

      // 데이터 전송이 끝나야 감독 종료 가능
      const endBtn = $("end-btn");
      endBtn.disabled = status !== "done";
      endBtn.title = status === "done" ? "" : "데이터 전송을 완료해야 감독을 종료할 수 있어요";

      $("meta-state").textContent = { ready: "전송 대기", sending: "전송 중", done: "전송 완료" }[status];
      $("meta-size").textContent = `${formatSize(totalBytes * p)} / ${formatSize(totalBytes)}`;

      if (status === "done") {
        $("meta-key").textContent = "완료 시각";
        const d = new Date(transfer.doneAt);
        $("meta-value").textContent = `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
      } else {
        $("meta-key").textContent = status === "ready" ? "예상 소요" : "예상 완료";
        $("meta-value").textContent = formatEta(TRANSFER_MS * (1 - p));
      }
    }

    function tick() {
      transfer.progress = Math.min(1, transfer.progress + 100 / TRANSFER_MS);
      if (transfer.progress >= 1) {
        clearInterval(timer);
        transfer.status = "done";
        transfer.doneAt = Date.now();
      }
      save();
      render();
    }

    function startSending() {
      transfer.status = "sending";
      save();
      render();
      clearInterval(timer);
      timer = setInterval(tick, 100);
    }

    /* ---------- 버튼 ---------- */
    $("send-btn").addEventListener("click", () => {
      if (!serverOk) return;
      startSending();
    });

    // 전송 상태 새로고침: 서버 연결을 다시 확인
    $("refresh-btn").addEventListener("click", async () => {
      const icon = $("refresh-icon");
      icon.classList.remove("is-spinning");
      void icon.offsetWidth;
      icon.classList.add("is-spinning");
      serverOk = await checkServer();
      render();
    });

    $("end-btn").addEventListener("click", () => {
      if (transfer.status !== "done") return; // 전송 전·중에는 종료 불가
      clearInterval(timer);
      SV.reset();
      location.href = "end.html"; // 감독 종료 → 종료 페이지
    });

    /* ---------- 시작 ---------- */
    render();
    checkServer().then((ok) => {
      serverOk = ok;
      render();
    });
    if (transfer.status === "sending") startSending(); // 새로고침 시 이어서 전송
  },
};

/* 엔터 키 막기 (모든 페이지)
 * - 입력칸에서 엔터로 제출되지 않음 (인증 코드 · 불일치 신고 수정)
 * - 포커스된 버튼·링크도 엔터로 눌리지 않음 → 마우스/터치로만 진행
 * - 한글 입력 중 엔터(글자 확정)도 제출로 이어지지 않도록 함께 막음 */
document.addEventListener(
  "keydown",
  (e) => {
    if (e.key === "Enter" || e.keyCode === 13) e.preventDefault();
  },
  true
);

document.addEventListener("DOMContentLoaded", () => {
  const init = PAGES[document.body.dataset.page];
  if (init) init();
});

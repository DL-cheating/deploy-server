/**
 * 관리자 화면 공통 스크립트
 * - 1200x675 캔버스(.app)를 창 크기에 맞춰 비율 그대로 확대/축소, 가운데 정렬
 * - <aside data-sidebar="exams|progress|scores|report|mypage"> 에 사이드바를 채움
 * - 비밀번호 "표시", 인증코드 보기/숨기기
 */
(function () {
  const W = 1200;
  const H = 675;

  const MOBILE = 720; // 논리 폭이 이보다 좁으면 모바일 배치
  const FIXED = 1.0; // 좁은 화면(태블릿·모바일)에서 고정되는 배율 — Figma 크기 그대로
  const ZOOM = 0.95; // 전체 배율: 위에서 정한 배율에 곱함 (1.0 = 원래 크기, 0.95 = 5% 작게)

  /**
   * 배율 s: 창이 좁아질 때 줄어들기만 하고, FIXED 에 닿으면 그 뒤로는 고정 (다시 커지지 않음)
   *  - sDesk : 1200x675 를 통째로 넣는 배율 (데스크톱 방식)
   *  s = max(sDesk, min(FIXED, vh/675)) × ZOOM
   * 논리 폭 L = vw / s 가 1200 이상이면 캔버스 통째 배치, 미만이면 레이아웃을 다시 배치(fluid)
   * → 창 폭 약 1140(1200 × 0.95) 이하부터 배율 0.95 고정, 요소 크기 그대로 레이아웃만 바뀜
   * ZOOM < 1 이면 넓은 창에서 캔버스가 창보다 작아져 가운데에 놓임(둘레는 여백)
   */
  function fit() {
    const app = document.querySelector(".app");
    if (!app) return;
    const root = document.documentElement;
    const vw = root.clientWidth || window.innerWidth;
    const vh = window.innerHeight;

    const sDesk = Math.min(vw / W, vh / H);
    const s = Math.max(sDesk, Math.min(FIXED, vh / H)) * ZOOM;
    const L = vw / s;
    root.style.setProperty("--s", s); // body 에 붙는 팝업(시험 선택)도 같은 배율로

    // ZOOM < 1 이면 캔버스(1200×675)를 통째로 줄이면 창 둘레가 비므로, 로그인·회원가입 외에는 fluid 배치로 창을 꽉 채움
    const pinTop = app.hasAttribute("data-pin-top");
    if (L >= W - 0.5 && (ZOOM >= 1 || pinTop)) {
      root.removeAttribute("data-fluid");
      root.dataset.mode = "desktop";
      app.style.zoom = "";
      if (app.hasAttribute("data-pin-top")) {
        // 로그인·회원가입: 화면 맨 위에 붙이고, 캔버스를 창 폭만큼 넓혀 헤더 구분선이 끝까지 이어지게
        app.style.width = `${L}px`;
        app.style.height = `${Math.max(H, vh / s)}px`;
        app.style.transform = `scale(${s})`;
        return;
      }
      app.style.width = "";
      app.style.height = "";
      const x = (vw - W * s) / 2;
      const y = (vh - H * s) / 2;
      app.style.transform = `translate(${x}px, ${y}px) scale(${s})`;
      return;
    }

    root.setAttribute("data-fluid", "");
    root.dataset.mode = L < MOBILE ? "mobile" : "fluid";
    app.style.transform = "";
    app.style.width = "";
    app.style.height = "";
    app.style.zoom = s;
    root.style.setProperty("--L", `${L}px`);
    root.style.setProperty("--vhL", `${vh / s}px`);
  }

  const MENU = [
    { key: "exams", label: "시험 관리", href: "exams.html" },
    { key: "progress", label: "진행·전송 현황", href: "progress.html" },
    { key: "scores", label: "성적·검토 대상", href: "scores.html" },
    { key: "report", label: "결과 리포트", href: "report.html" },
  ];

  function renderSidebar() {
    const aside = document.querySelector("[data-sidebar]");
    if (!aside) return;
    const active = aside.dataset.sidebar;
    const items = MENU.map((m) => {
      const on = m.key === active;
      return `<a class="menu__item${on ? " is-active" : ""}" href="${m.href}"${on ? ' aria-current="page"' : ""}>
          <img src="../icon/${on ? "nav-dot-active" : "nav-dot-idle"}.svg" alt="" />${m.label}</a>`;
    }).join("");

    aside.className = "sidebar";
    aside.innerHTML = `
      <div class="sidebar__top">
        <div class="brand">
          <p class="brand__name">시험 감독 보조 서비스</p>
          <p class="brand__role">관리자용</p>
        </div>
        <nav class="menu">${items}</nav>
      </div>
      <a class="profile" href="mypage.html"${active === "mypage" ? ' aria-current="page"' : ""}>
        <span class="avatar">
          <span class="avatar__photo"><img src="../icon/admin-avatar.png" alt="" /></span>
          <img class="avatar__ring" src="../icon/avatar-ring.svg" alt="" />
        </span>
        <span class="profile__name"></span>
      </a>`;
    // 이름: 마이페이지에서 정보 수정으로 저장한 이름 (없으면 기본값)
    const saved = JSON.parse(localStorage.getItem("yh:admin-profile") || "{}");
    aside.querySelector(".profile__name").textContent = saved.name || "홍길동";
  }

  function bindToggles() {
    // 비밀번호 표시/숨기기
    document.querySelectorAll("[data-reveal]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const input = btn.parentElement.querySelector("input");
        const show = input.type === "password";
        input.type = show ? "text" : "password";
        btn.textContent = show ? "숨김" : "표시";
      });
    });

    // 인증코드 보기/숨기기
    document.querySelectorAll("[data-code]").forEach((btn) => {
      if (btn.closest(".sv-table")) return; // 감독관 표는 bindSupervisors 에서 (행을 다시 그리므로)
      const text = btn.parentElement.querySelector(".code-text");
      if (!btn.dataset.code) return;
      btn.addEventListener("click", () => showCode(btn, text, btn.dataset.shown !== "true"));
    });
  }

  // 인증코드 보이기/가리기 (재발급 후에도 버튼의 data-code 를 그때그때 읽음)
  function showCode(btn, text, show) {
    btn.dataset.shown = String(show);
    text.textContent = show ? btn.dataset.code : "••••••";
    btn.querySelector("img").src = `../icon/${show ? "eye" : "eye-off"}.svg`;
    btn.setAttribute("aria-label", show ? "인증코드 숨기기" : "인증코드 보기");
  }

  /* 감독관 명단·코드 저장: 관리자가 수정·추가·재발급한 명단 전체를 브라우저 저장소(localStorage "yh:codes")에
     → 같은 주소의 감독관 앱(script.js)도 이 명단을 먼저 읽음 (재발급 뒤에는 새 코드로만 로그인) */
  const CODES_KEY = "yh:codes";

  /* 서버 저장소 (main/server.py, /api/data/*): 관리자가 설정한 시험·감독관 코드·수험자 명단을 서버에 저장 → 감독관 화면이 거기서 읽음.
     서버 없이 열면(파일·정적 서버) 저장은 이 브라우저(localStorage)에만 되고 감독관 화면과는 이어지지 않음 */
  const serverGet = (name) =>
    fetch(`/api/data/${name}`, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null);
  const serverSave = (name, list) =>
    fetch(`/api/data/${name}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(list) })
      .then((r) => r.ok)
      .catch(() => false);
  const strip = ({ code, role, name, examId, room, phone, gender }) => ({ code, role, name, examId, room, phone, gender });
  const saveCodes = () => {
    const list = DATA.codes.map(strip);
    localStorage.setItem(CODES_KEY, JSON.stringify(list));
    return serverSave("codes", list);
  };

  function newCode() {
    const used = new Set(DATA.codes.map((c) => c.code));
    let code;
    do code = String(Math.floor(100000 + Math.random() * 900000));
    while (used.has(code));
    return code;
  }

  // 관리자 로그인: dummy/admin/admins.json 의 이메일·비밀번호와 비교
  // 로그아웃: 관리자 로그인 정보를 지우고 감독관 앱의 인증 화면(코드 입력)으로 돌아감
  // [백엔드] 서버 세션도 끊기: POST /api/auth/logout
  function bindLogout() {
    document.querySelectorAll("[data-logout]").forEach((a) =>
      a.addEventListener("click", () => sessionStorage.removeItem("admin"))
    );
  }

  function bindLogin() {
    const form = document.querySelector("[data-login]");
    if (!form) return;
    const error = form.querySelector(".auth-error");
    const email = form.elements.email;
    const remember = form.elements.remember;

    const saved = localStorage.getItem("adminEmail");
    if (saved) {
      email.value = saved;
      remember.checked = true;
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      error.hidden = true;
      const locked = () => {
        const sec = YH_LIMIT.wait("admin-login");
        if (!sec) return false;
        error.textContent = `로그인 시도가 너무 많습니다. ${sec}초 뒤에 다시 시도해주세요.`;
        error.hidden = false;
        return true;
      };
      if (locked()) return;
      let admins = [];
      try {
        const res = await fetch("../dummy/admin/admins.json", { cache: "no-store" });
        admins = await res.json();
      } catch {
        error.textContent = "관리자 정보를 불러오지 못했습니다. 로컬 서버로 열어주세요.";
        error.hidden = false;
        return;
      }
      const id = email.value.trim().toLowerCase();
      // 마이페이지에서 비밀번호를 바꿨으면 그 비밀번호로 비교
      const pwOf = (a) => localStorage.getItem("yh:admin-pw:" + a.email.toLowerCase()) || a.passwordHash;
      let admin = admins.find((a) => a.email.toLowerCase() === id);
      try {
        if (admin && !(await YH_PW.verify(form.elements.password.value, pwOf(admin)))) admin = null;
      } catch {
        error.textContent = "비밀번호를 확인할 수 없습니다. localhost 또는 https 주소로 열어주세요.";
        error.hidden = false;
        return;
      }
      if (!admin) {
        YH_LIMIT.fail("admin-login");
        if (locked()) return;
        error.textContent = "이메일 또는 비밀번호가 올바르지 않습니다.";
        error.hidden = false;
        return;
      }
      YH_LIMIT.ok("admin-login");
      if (remember.checked) localStorage.setItem("adminEmail", admin.email);
      else localStorage.removeItem("adminEmail");
      sessionStorage.setItem("admin", JSON.stringify({ email: admin.email, name: admin.name, role: admin.role }));
      location.href = form.getAttribute("action");
    });
  }

  // 비밀번호 규칙: 영어 + 숫자 포함 8자 이상. 입력할 때마다 빨강(틀림) / 초록(맞음) 안내
  const PW_RULE = /^(?=.*[A-Za-z])(?=.*\d).{8,}$/;

  const PW_RULE_MSG = "영어, 숫자를 포함하여 8자 이상으로 입력해주세요.";

  // 입력칸 아래 안내 + 테두리 색: ok=true 초록, false 빨강, null 숨김
  function setHint(input, ok, text) {
    const box = input.closest(".auth-input");
    const hint = input.closest(".auth-field").querySelector(".pw-hint");
    if (ok === null) {
      hint.hidden = true;
      box.classList.remove("is-valid", "is-invalid");
      return;
    }
    hint.hidden = false;
    hint.textContent = text;
    hint.classList.toggle("is-valid", ok);
    box.classList.toggle("is-valid", ok);
    box.classList.toggle("is-invalid", !ok);
  }

  // 회원가입: 비밀번호 규칙 + 비밀번호 확인 일치 여부를 입력할 때마다 표시
  function bindPasswordRule() {
    const pw = document.querySelector("[data-pw-rule]");
    if (!pw) return;
    const confirm = document.querySelector("[data-pw-confirm]");

    function checkRule(force) {
      if (!pw.value && !force) return setHint(pw, null), false;
      const ok = PW_RULE.test(pw.value);
      setHint(pw, ok, ok ? "사용 가능한 비밀번호입니다." : PW_RULE_MSG);
      return ok;
    }

    function checkConfirm(force) {
      if (!confirm) return true;
      if (!confirm.value && !force) return setHint(confirm, null), false;
      const ok = confirm.value !== "" && confirm.value === pw.value;
      setHint(confirm, ok, ok ? "비밀번호가 일치합니다." : "비밀번호가 일치하지 않습니다.");
      return ok;
    }

    pw.addEventListener("input", () => {
      checkRule(false);
      if (confirm && confirm.value) checkConfirm(false);
    });
    if (confirm) confirm.addEventListener("input", () => checkConfirm(false));

    pw.form.noValidate = true; // 브라우저 기본 말풍선 대신 위 안내로 표시
    pw.form.addEventListener("submit", (e) => {
      const ruleOk = checkRule(true);
      const confirmOk = checkConfirm(true);
      const agree = pw.form.elements.agree;
      if (!ruleOk || !confirmOk || (agree && !agree.checked)) {
        e.preventDefault();
        if (!ruleOk) pw.focus();
        else if (!confirmOk) confirm.focus();
        else agree.focus();
      }
    });
  }

  /* ---------- 드롭다운 ----------
     <div class="dd" [data-filter="표 선택자"]>
       <button class="select">라벨<img></button>
       <div class="dd__menu" hidden> <button class="dd__opt">옵션</button>… </div>
     </div>
     - 열면 트리거 자리에 메뉴(머리글 + 옵션)가 펼쳐지고 화살표가 위로 뒤집힘
     - 옵션 선택 → 트리거 라벨 변경 (같은 옵션 다시 선택 → 처음 라벨로 되돌림)
     - data-filter 가 있으면 그 표에서 해당 배지가 있는 행만 표시 */
  let openDd = null;

  function closeDd(focus) {
    if (!openDd) return;
    const dd = openDd;
    openDd = null;
    dd.querySelector(".dd__menu").hidden = true;
    const trigger = dd.querySelector(":scope > .select");
    trigger.setAttribute("aria-expanded", "false");
    if (focus) trigger.focus();
  }

  // 버튼에 보이는 글자 (드롭다운은 폭 고정용 숨은 글자가 함께 들어 있어 .dd__label 만 읽음)
  const getLabel = (trigger) => (trigger.querySelector(".dd__label, .head-ctrl__text") || trigger).textContent.trim();

  // 드롭다운 폭 고정: 모든 항목 글자를 같은 칸에 겹쳐 두고(안 보이게) 가장 긴 글자 폭으로 상자 크기를 정함
  // → 어떤 항목을 골라도 가로 길이가 그대로
  function sizeLabel(btn, label, texts) {
    const sizer = document.createElement("span");
    sizer.className = "dd__sizer";
    sizer.append(
      label,
      ...texts.map((t) => {
        const g = document.createElement("span");
        g.className = "dd__ghost";
        g.setAttribute("aria-hidden", "true");
        g.textContent = t;
        return g;
      })
    );
    [...btn.childNodes].forEach((n) => n.nodeType === 3 && n.remove());
    btn.prepend(sizer);
  }

  function setLabel(trigger, text) {
    const lab = trigger.querySelector(":scope > .dd__sizer > .dd__label");
    if (lab) {
      lab.textContent = text;
      return;
    }
    const span = trigger.querySelector(".head-ctrl__text"); // 제목 줄 상자는 글자를 span 에 (… 줄임용)
    if (span) {
      span.textContent = text;
      return;
    }
    const node = [...trigger.childNodes].find((n) => n.nodeType === 3 && n.nodeValue.trim());
    if (node) node.nodeValue = text;
  }

  function filterRows(selector, value) {
    const table = document.querySelector(selector);
    if (!table) return;
    table.querySelectorAll(".tr").forEach((row) => {
      const hit = !value || [...row.querySelectorAll(".badge")].some((b) => b.textContent.trim() === value);
      row.classList.toggle("is-filtered-out", !hit);
      const prev = row.previousElementSibling;
      if (prev && prev.classList.contains("divider")) prev.classList.toggle("is-filtered-out", !hit);
    });
  }

  function initDropdown(dd) {
    const trigger = dd.querySelector(":scope > .select");
    const menu = dd.querySelector(".dd__menu");
    if (!trigger || !menu || dd.dataset.ready) return;
    dd.dataset.ready = "1";
    const base = trigger.textContent.trim();
    trigger.dataset.base = base;
    trigger.setAttribute("aria-haspopup", "listbox");
    trigger.setAttribute("aria-expanded", "false");
    menu.setAttribute("role", "listbox");

    // 메뉴 윗칸 = 트리거 복제. 글자는 숨겨 빈칸으로 두되 자리는 유지 → 화살표가 같은 위치
    // (화살표는 CSS 로 위아래 뒤집힘)
    const head = trigger.cloneNode(true);
    head.classList.add("dd__head");
    head.removeAttribute("aria-haspopup");
    head.removeAttribute("aria-expanded");
    head.setAttribute("aria-label", "닫기");
    const ph = document.createElement("span");
    ph.className = "dd__ph";
    ph.setAttribute("aria-hidden", "true");
    ph.textContent = base;

    // 폭 고정: 트리거와 윗칸 모두 "기본 글자 + 모든 항목" 중 가장 긴 폭
    const texts = [base, ...[...menu.querySelectorAll(".dd__opt")].map((o) => o.textContent.trim())];
    const label = document.createElement("span");
    label.className = "dd__label";
    label.textContent = base;
    sizeLabel(trigger, label, texts);
    sizeLabel(head, ph, texts);

    // 원래 윗칸 글자는 첫 번째 옵션(디폴트)으로: 처음엔 선택된 상태, 누르면 필터 해제
    const def = document.createElement("button");
    def.className = "dd__opt dd__opt--default is-selected";
    def.setAttribute("aria-selected", "true");
    def.textContent = base;
    const ts = getComputedStyle(trigger);
    def.style.fontSize = ts.fontSize;
    def.style.lineHeight = ts.lineHeight;
    def.style.color = ts.color;
    // 목록형(고사실 선택): 디폴트 칸 없이 1고사실부터 전체 목록, 5개까지 보이고 그 아래는 스크롤
    const scroller = dd.classList.contains("dd--list") ? document.createElement("div") : null;
    if (scroller) {
      scroller.className = "dd__scroll";
      scroller.append(...menu.querySelectorAll(".dd__opt"));
      menu.append(scroller);
      menu.prepend(head);
      const cur = [...scroller.children].find((o) => o.textContent.trim() === base);
      if (cur) {
        cur.classList.add("is-selected");
        cur.setAttribute("aria-selected", "true");
      }
    } else {
      menu.prepend(head, def);
    }

    trigger.addEventListener("click", (e) => {
      e.stopPropagation();
      if (openDd === dd) return closeDd();
      closeDd();
      menu.hidden = false;
      // 펼쳐도 트리거 상자는 그대로: 메뉴 위쪽을 트리거 위쪽에 맞추고,
      // 머리글 위 여백을 트리거 안쪽 여백과 같게 해서 내용은 아래로만 생기게 함
      menu.style.paddingTop = (trigger.offsetHeight - 2 - head.offsetHeight) / 2 + "px";
      trigger.setAttribute("aria-expanded", "true");
      openDd = dd;
      if (scroller) scroller.scrollTop = 0; // 고사실 목록은 항상 1고사실부터
    });

    head.addEventListener("click", (e) => {
      e.stopPropagation();
      closeDd();
    });

    menu.querySelectorAll(".dd__opt").forEach((opt) => {
      opt.type = "button";
      opt.setAttribute("role", "option");
      opt.addEventListener("click", (e) => {
        e.stopPropagation();
        const value = opt.textContent.trim();
        menu.querySelectorAll(".dd__opt").forEach((o) => {
          const on = o === opt;
          o.classList.toggle("is-selected", on);
          o.setAttribute("aria-selected", String(on));
        });
        setLabel(trigger, value);
        ph.textContent = value;
        if (dd.dataset.filter) filterRows(dd.dataset.filter, opt === def ? "" : value);
        // 정렬 등 다른 동작은 이 이벤트를 받아서 처리 (처음 항목이면 value 는 기본 글자)
        dd.dispatchEvent(new CustomEvent("dd-change", { detail: { value, isDefault: opt === def } }));
        closeDd();
      });
    });
  }

  function bindDropdowns() {
    document.querySelectorAll(".dd").forEach(initDropdown);
    document.addEventListener("click", (e) => {
      if (openDd && !openDd.contains(e.target)) closeDd();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && openDd) {
        e.stopPropagation();
        closeDd(true);
      }
    });
  }

  /* ---------- 더미 데이터: 감독관 앱과 같은 dummy/ 폴더 ----------
     시험 dummy/exam/exams.json · 수험생 dummy/examinee/student1~5.json (시험마다 하나) · 감독관 코드 dummy/code/codes.json
     진행 dummy/progress/progress.json · 성적 dummy/score/scores.json · 결과 dummy/report/reports.json
     관리자에서 보는 시험·명단·코드가 감독관 앱에 그대로 쓰임 */
  let DATA = { exams: [], byId: {}, rosters: [], codes: [], progress: [], scores: [], reports: [], events: [] };

  const getJSON = (path) =>
    fetch("../dummy/" + path).then((res) => {
      if (!res.ok) throw new Error(path);
      return res.json();
    });

  // "2026년 11월 15일(일) 10:10" → 날짜·시각 분리 + 오늘 기준 상태(예정 / 진행 중 / 진행 완료)
  function enrichExam(x) {
    const m = x.datetime.match(/(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일\s*\((.)\)\s*(\d{1,2}:\d{2})/);
    if (!m) return { ...x, date: x.datetime, time: "", status: "예정" };
    const [, y, mo, d, wd, time] = m;
    const day = new Date(+y, +mo - 1, +d);
    const today = new Date();
    today.setHours(0, 0, 0, 0);
    const status = day > today ? "예정" : day < today ? "진행 완료" : "진행 중";
    return { ...x, date: `${y}.${mo.padStart(2, "0")}.${d.padStart(2, "0")}(${wd})`, time, status };
  }

  function loadData() {
    // 진행·성적·리포트는 없어도 나머지 화면은 뜨도록 빈 목록으로
    const optional = (path) => getJSON(path).catch(() => []);
    let codesFromServer = false;
    return Promise.all([
      serverGet("exams").then((v) => v || getJSON("exam/exams.json")),
      serverGet("codes").then((v) => ((codesFromServer = !!v), v || getJSON("code/codes.json"))),
      serverGet("rosters").then(
        (v) => v || Promise.all([1, 2, 3, 4, 5].map((n) => optional(`examinee/student${n}.json`))).then((files) => files.flat())
      ),
      optional("progress/progress.json"),
      optional("score/scores.json"),
      optional("report/reports.json"), // [백엔드] 검토 상태 → 아래 "검토 완료" 주석의 API 로 교체
      optional("report/events.json"), // [백엔드] 행동 기록 원본(타임스탬프) → 아래 "전체 기록" 주석의 API 로 교체
      serverGet("marks").then((v) => v || JSON.parse(localStorage.getItem("yh:marks") || "[]")), // 확인필요/이상없음 표시 (감독관 화면과 같은 값)
    ]).then(([exams, codes, rosters, progress, scores, reports, events, marks]) => {
      const list = exams.map(enrichExam);
      // 서버가 없을 때만: 같은 브라우저에서 고친 감독관 명단이 있으면 그것으로 (서버가 있으면 서버 값이 기준)
      const saved = localStorage.getItem(CODES_KEY);
      if (!codesFromServer && saved) codes = JSON.parse(saved);
      DATA = { exams: list, byId: Object.fromEntries(list.map((x) => [x.examId, x])), rosters, codes, progress, scores, reports, events, marks };
      // [백엔드 연결] main/server.py 로 열었을 때: 감독관 화면이 실제로 남긴 행동 기록(main/logs)을
      //   더미와 따로 '실제 기록' 시험으로 추가 (12/17: 더미는 그대로 두고 우리 기록을 따로 봄)
      //   GET /api/exams/events → [{ examId, startedAt, endedAt, events: [{ time, behavior, seat, name, examNo, room }], files }]
      //   추가되는 시험 = 원래 시험을 복사하고 examId 에 '-live', 제목에 '· 실제 기록'. 명단·진행 현황도 원래 시험 것을 복사
      //   서버 없이 파일로 열면 실패 → 더미만
      return fetch("/api/exams/events", { cache: "no-store" })
        .then((res) => (res.ok ? res.json() : []))
        .catch(() => [])
        .then((live) => {
          if (!Array.isArray(live)) return;
          live.forEach((e) => {
            const base = DATA.byId[e.examId];
            if (!base || !(e.events || []).length) return;
            const id = `${e.examId}-live`;
            const exam = { ...base, examId: id, title: `${base.title} · 실제 기록`, live: true };
            DATA.exams.splice(DATA.exams.indexOf(base) + 1, 0, exam);
            DATA.byId[id] = exam;
            DATA.rosters = DATA.rosters.concat(DATA.rosters.filter((r) => r.examId === e.examId).map((r) => ({ ...r, examId: id })));
            DATA.progress = DATA.progress.concat(DATA.progress.filter((r) => r.examId === e.examId).map((r) => ({ ...r, examId: id })));
            DATA.events = DATA.events.concat([{ ...e, examId: id }]);
          });
        });
    });
  }

  // 지금 보고 있는 시험: 주소 ?exam= → 이전에 고른 시험 → 감독관 코드가 배정된 시험 → 첫 시험
  function pageExam() {
    const q = new URLSearchParams(location.search).get("exam");
    if (q && DATA.byId[q]) sessionStorage.setItem("exam", q);
    const id = (q && DATA.byId[q] && q) || sessionStorage.getItem("exam");
    return DATA.byId[id] || DATA.byId[(DATA.codes[0] || {}).examId] || DATA.exams[0] || null;
  }

  // 시험의 수험자 전체 (고사실별 명단을 합치고 각자 room 을 붙임): examinee/student1~5.json
  function studentsOf(x) {
    if (!x) return [];
    const all = DATA.rosters.filter((o) => o.examId === x.examId).flatMap((r) => r.examinees.map((s) => ({ ...s, room: r.room })));
    // '실제 기록' 시험: 감독관이 입실 체크한 수험생만 (기록 파일의 '입실' 줄)
    const present = x.live && (forExam(DATA.events, x) || {}).present;
    if (present && present.length) {
      const nos = new Set(present.map((p) => p.examNo));
      return all.filter((s) => nos.has(s.examNo));
    }
    return all;
  }

  // 시험 상세·명단 화면에서 보고 있는 고사실 (고사실 드롭다운에서 고른 값, 기본은 시험의 고사실)
  const roomOfPage = (x) => sessionStorage.getItem("room:" + x.examId) || x.room;
  const studentsInRoom = (x) => (x ? studentsOf(x).filter((s) => roomKey(s.room) === roomKey(roomOfPage(x))) : []);

  // 고사실 → 좌석 순
  const seatSort = (a, b) =>
    String(a.room || "").localeCompare(String(b.room || ""), "ko", { numeric: true }) ||
    a.seat[0].localeCompare(b.seat[0]) ||
    Number(a.seat.slice(1)) - Number(b.seat.slice(1));

  /* 시험 관리: 요약 카드 · 목록 · 개수 · 검색 */
  const LIST_BADGE = { "예정": "badge--gray", "진행 중": "badge--blue", "진행 완료": "badge--green" };
  function renderExamList() {
    const table = document.querySelector(".exam-table");
    if (!table) return;
    const exams = [...DATA.exams].sort((a, b) => (a.date < b.date ? 1 : -1));
    table.insertAdjacentHTML(
      "beforeend",
      exams
        .map(
          (x) => `
            <div class="divider"></div>
            <div class="tr" data-search="${esc(`${x.title} ${x.site}`.toLowerCase())}">
              <div class="tr__inner">
                <p class="exam-name">${esc(x.title)}</p>
                <div class="exam-when"><b>${esc(x.date)}</b><span class="muted-12">${esc(x.time)}</span></div>
                <p class="exam-site">${esc(x.siteShort)}</p>
                <span class="badge ${LIST_BADGE[x.status]}">${x.status}</span>
                <a class="btn btn--muted exam-open" href="exam-detail.html?exam=${encodeURIComponent(x.examId)}">시험 관리</a>
              </div>
            </div>`
        )
        .join("")
    );
    const count = (st) => DATA.exams.filter((x) => x.status === st).length;
    document.querySelectorAll("[data-stat]").forEach((el) => {
      const k = el.dataset.stat;
      el.textContent = `${k === "total" ? DATA.exams.length : count(k)}개`;
    });
    const total = document.querySelector("[data-exam-count]");
    if (total) total.textContent = `총 ${DATA.exams.length}개 시험`;

    const search = document.querySelector(".exam-search input");
    if (search)
      search.addEventListener("input", () => {
        const q = search.value.trim().toLowerCase();
        table.querySelectorAll(".tr").forEach((row) => {
          const out = !!q && !row.dataset.search.includes(q);
          row.classList.toggle("is-search-out", out);
          row.previousElementSibling.classList.toggle("is-search-out", out);
        });
      });
  }

  /* 시험 상세 · 명단 · 감독관 · 시험 등록: 시험 정보 채우기 */
  const SEATS = 20; // 수험실 좌석 배치 5행 4열

  function renderExamInfo() {
    const fields = document.querySelectorAll("[data-exam-field]");
    const form = document.querySelector("[data-exam-form]");
    if (!fields.length && !form) return;
    const x = pageExam();
    if (!x) return;
    const n = studentsInRoom(x).length;
    const room = roomOfPage(x);
    const sv = DATA.codes.filter((c) => c.examId === x.examId);
    const values = {
      title: x.title,
      datetime: x.datetime,
      site: x.site,
      room,
      summary: `${x.site} · ${x.date} ${x.time}`,
      roomSeats: `${room} · ${n || SEATS}석`, // 명단이 없으면 좌석 배치(5행 4열) 기준
      roomCount: `${room} · 등록 수험자 ${n}명`,
      rosterFile: n ? `${room}_수험자명단.xlsx` : "업로드한 명단 파일이 없습니다.",
      svFile: `${x.siteShort}_감독관명단.xlsx`,
      checked: n ? `${n}명 확인 · 오류 0건` : null, // 명단이 없으면 배지 숨김
      target: `대상 수험실: ${room}`,
      svSummary: `총 ${sv.length}명 · 발급 완료 ${sv.length}명 · 미발급 0명`,
    };
    fields.forEach((el) => {
      const v = values[el.dataset.examField];
      if (v === undefined) return;
      el.style.display = v === null ? "none" : "";
      if (v === null) return;
      if (el.classList.contains("select")) setLabel(el, v); // 드롭다운 버튼은 화살표 유지
      else el.textContent = v;
    });
    document.querySelectorAll("[data-seat-chart]").forEach((el) => el.setAttribute("aria-label", `${room} 좌석 배치도`));

    // 수험실 설정: 고사장의 1고사실 ~ N고사실
    document.querySelectorAll("[data-room-options]").forEach((menu) => {
      if (menu.childElementCount) return; // 다시 그릴 때는 만들어 둔 드롭다운을 유지
      const n = x.rooms || parseInt(x.room, 10) || 1;
      menu.innerHTML = Array.from({ length: n }, (_, i) => `<button class="dd__opt">${i + 1}고사실</button>`).join("");
    });

    if (form && !new URLSearchParams(location.search).has("new")) { // 새로 등록할 때는 비워 두지 않고 화면 기본값 그대로
      const set = (name, v) => form.elements[name] && (form.elements[name].value = v);
      set("title", x.title);
      set("site", x.site);
      set("date", x.date);
      set("start", x.time);
      set("room", x.room);
      const picker = form.querySelector(".date-field__picker");
      const m = x.date.match(/^(\d{4})\.(\d{2})\.(\d{2})/);
      if (picker && m) picker.value = `${m[1]}-${m[2]}-${m[3]}`;
    }
  }

  /* 수험자 명단 표 (시험 상세 · 명단 등록) + "+ 눌렀을 때" 정보 */
  function renderRoster() {
    const list = studentsInRoom(pageExam());
    // 명단이 있으면 "명단 수정"만, 없으면 "명단 등록"만
    document.querySelectorAll("[data-roster-action]").forEach((btn) => {
      btn.hidden = (btn.dataset.rosterAction === "edit") !== list.length > 0;
    });
    document.querySelectorAll(".roster-table").forEach((table) => {
      if (!list.length) {
        const msg = table.closest(".preview-list") ? "명단 파일을 업로드하면 미리보기가 표시됩니다." : "등록된 수험자 명단이 없습니다.";
        table.insertAdjacentHTML("beforeend", `<p class="roster-empty">${msg}</p>`);
        return;
      }
      table.insertAdjacentHTML(
        "beforeend",
        [...list]
          .sort(seatSort)
          .map(
            (s) => `
                <div class="divider"></div>
                <div class="tr">
                  <span class="cell w35">${esc(s.seat)}</span><span class="cell-c w150">${esc(s.examNo)}</span><span class="cell-c w70">${esc(s.name)}</span><span class="cell-c w110">${esc(s.phone)}</span>
                  <span class="cell-c w25 roster-add"><button class="add" type="button" aria-label="수험자 정보 보기" aria-expanded="false"><img src="../icon/plus.svg" alt="" /></button></span>
                </div>
                <div class="roster-more" hidden>
                  <img class="roster-more__photo" src="../icon/student-photo.png" alt="${esc(s.name)} 증명사진" />
                  <div class="roster-more__info">
                    <div class="roster-more__row"><span>${esc(s.birth)}</span><span>${esc(s.gender)}</span></div>
                    <p>${esc(s.school)}</p>
                    <p>${esc(s.phone)}</p>
                  </div>
                </div>`
          )
          .join("")
      );
    });
  }

  // 고사실을 고르면 그 고사실의 명단·좌석 배치도로 다시 그림
  function bindRoomSelect() {
    const menu = document.querySelector("[data-room-options]");
    if (!menu) return;
    menu.closest(".dd").addEventListener("dd-change", (e) => {
      const x = pageExam();
      sessionStorage.setItem("room:" + x.examId, e.detail.value);
      renderExamInfo();
      document.querySelectorAll(".roster-table").forEach(clearRows);
      renderRoster();
      bindSeatCharts();
      bindRosterMore();
    });
  }

  /* 감독관 명단 (감독관 코드)
     명단 수정 → 배정 수험실·이름·휴대전화는 입력칸, 성별은 누르면 남↔여 / 수정 완료 → 저장
     + 감독관 추가 → 맨 아래 새 행(코드 자동 발급), 바로 입력할 수 있게 수정 상태로
     수정 상태에서는 관리 칸이 "삭제" (수정 완료를 눌러야 저장) */
  let svEditing = false;
  const svList = () => {
    const x = pageExam();
    return x ? DATA.codes.filter((c) => c.examId === x.examId) : [];
  };

  function renderSupervisors() {
    const table = document.querySelector(".sv-table");
    if (!table) return;
    const list = svList();
    const cell = (c, key, w, ph) =>
      svEditing
        ? `<input class="sv-input ${w}" data-key="${key}" value="${esc(c[key] || "")}" placeholder="${ph}" aria-label="${ph}" />`
        : `<span class="cell-c ${w}">${esc(c[key] || "-")}</span>`;
    clearRows(table);
    table.insertAdjacentHTML(
      "beforeend",
      list.length
        ? list
            .map(
              (c, i) => `
                <div class="tr" data-code-of="${esc(c.code)}">
                  <span class="cell w48">${i + 1}</span>${cell(c, "room", "w90", "수험실")}${cell(c, "name", "w90", "이름")}${cell(c, "phone", "w160", "010-0000-0000")}${
                svEditing
                  ? `<button class="sv-input sv-gender w90" type="button" data-key="gender" title="누르면 성별이 바뀝니다">${esc(c.gender || "남")}</button>`
                  : `<span class="cell-c w90">${esc(c.gender || "-")}</span>`
              }
                  <div class="code"><span class="cell-c w92 code-text">••••••</span><button type="button" data-code="${esc(c.code)}" aria-label="인증코드 보기"><img src="../icon/eye-off.svg" alt="" /></button></div>
                  <div class="center w112"><span class="badge badge--mint">발급 완료</span></div>
                  <div class="center w100">${
                svEditing
                  ? `<button class="btn btn--muted sv-delete" type="button" aria-label="${esc(c.name || "새 감독관")} 삭제">삭제</button>`
                  : `<button class="btn btn--muted reissue" type="button">재발급</button>`
              }</div>
                </div>`
            )
            .join("")
        : `<p class="picker__empty">이 시험에 배정된 감독관이 없습니다.</p>`
    );
    const n = list.length;
    document.querySelectorAll('[data-exam-field="svSummary"]').forEach((el) => (el.textContent = `총 ${n}명 · 발급 완료 ${n}명 · 미발급 0명`));
    const edit = document.querySelector("[data-sv-edit]");
    if (edit) {
      edit.textContent = svEditing ? "수정 완료" : "명단 수정";
      edit.classList.toggle("btn--primary", svEditing);
      edit.classList.toggle("btn--muted", !svEditing);
    }
  }

  // 입력칸 값을 명단에 반영 (다시 그리기 전에)
  function collectSupervisors() {
    document.querySelectorAll(".sv-table .tr[data-code-of]").forEach((row) => {
      const c = DATA.codes.find((o) => o.code === row.dataset.codeOf);
      if (!c) return;
      row.querySelectorAll("[data-key]").forEach((el) => {
        c[el.dataset.key] = (el.tagName === "INPUT" ? el.value : el.textContent).trim();
      });
    });
  }

  function bindSupervisors() {
    const table = document.querySelector(".sv-table");
    if (!table) return;
    const edit = document.querySelector("[data-sv-edit]");
    const add = document.querySelector("[data-sv-add]");

    table.addEventListener("click", (e) => {
      const row = e.target.closest(".tr[data-code-of]");
      if (!row) return;
      const eye = row.querySelector("[data-code]");
      const text = row.querySelector(".code-text");
      // 성별: 누르면 다른 성별로
      const g = e.target.closest(".sv-gender");
      if (g) g.textContent = g.textContent.trim() === "남" ? "여" : "남";
      // 인증코드 보기/숨기기
      if (e.target.closest("[data-code]")) showCode(eye, text, eye.dataset.shown !== "true");
      // 삭제 (수정 상태에서만, 수정 완료 때 저장)
      if (e.target.closest(".sv-delete")) {
        collectSupervisors();
        DATA.codes = DATA.codes.filter((o) => o.code !== row.dataset.codeOf);
        renderSupervisors();
        return;
      }
      // 재발급: 새 코드로 바꾸고 바로 보여줌
      if (e.target.closest(".reissue")) {
        const c = DATA.codes.find((o) => o.code === row.dataset.codeOf);
        if (!c) return;
        collectSupervisors();
        c.code = newCode();
        saveCodes();
        row.dataset.codeOf = eye.dataset.code = c.code;
        showCode(eye, text, true);
        row.classList.remove("is-reissued");
        void row.offsetWidth; // 연속으로 눌러도 강조가 다시 시작되게
        row.classList.add("is-reissued");
      }
    });

    if (edit)
      edit.addEventListener("click", () => {
        if (svEditing) {
          collectSupervisors();
          // 고사실·이름이 빈 행이 있으면 저장하지 않고 그 칸으로
          const empty = [...table.querySelectorAll('.sv-input[data-key="room"], .sv-input[data-key="name"]')].find((el) => !el.value.trim());
          if (empty) {
            empty.focus();
            empty.classList.add("is-invalid");
            return;
          }
          // 한 고사실에는 감독관 한 명만: 같은 고사실이 두 번 이상이면 저장하지 않음
          const dup = duplicateRooms(pageExam());
          if (dup.length) {
            const inputs = [...table.querySelectorAll('.sv-input[data-key="room"]')].filter((el) => dup.includes(roomKey(el.value)));
            inputs.forEach((el) => el.classList.add("is-invalid"));
            svError(`한 고사실에는 감독관 한 명만 배정할 수 있습니다. (${dup.map((d) => d + "고사실").join(", ")} 중복)`);
            inputs[inputs.length - 1].focus();
            return;
          }
          saveCodes();
        }
        svEditing = !svEditing;
        renderSupervisors();
      });

    if (add)
      add.addEventListener("click", () => {
        const x = pageExam();
        if (!x) return;
        if (svEditing) collectSupervisors();
        // 새 감독관은 아직 감독관이 없는 고사실 중 가장 앞 번호로 (모두 찼으면 빈칸)
        const taken = new Set(DATA.codes.filter((c) => c.examId === x.examId && c.role === "감독관").map((c) => roomKey(c.room)));
        const free = Array.from({ length: x.rooms || 0 }, (_, i) => String(i + 1)).find((n) => !taken.has(n));
        DATA.codes.push({ code: newCode(), role: "감독관", name: "", examId: x.examId, room: free ? `${free}고사실` : "", phone: "", gender: "남" });
        svEditing = true;
        renderSupervisors();
        const rows = table.querySelectorAll(".tr[data-code-of]");
        const last = rows[rows.length - 1];
        table.scrollTop = table.scrollHeight;
        last.classList.add("is-reissued");
        last.querySelector('[data-key="name"]').focus();
      });

    table.addEventListener("input", (e) => {
      e.target.classList.remove("is-invalid");
      svError("");
    });
  }

  // 고사실 비교용: "21고사실" / "21" / " 21 고사실" → "21"
  const roomKey = (v) => String(v || "").replace(/\s|고사실/g, "");
  function duplicateRooms(x) {
    if (!x) return [];
    const count = {};
    DATA.codes
      .filter((c) => c.examId === x.examId && c.role === "감독관" && roomKey(c.room))
      .forEach((c) => (count[roomKey(c.room)] = (count[roomKey(c.room)] || 0) + 1));
    return Object.keys(count).filter((k) => count[k] > 1);
  }
  function svError(msg) {
    const el = document.querySelector("[data-sv-error]");
    if (!el) return;
    el.textContent = msg;
    el.hidden = !msg;
  }

  /* ---------- 진행·성적·결과: 시험을 고를 때마다 다시 그림 ----------
     dummy/progress/progress.json · dummy/score/scores.json · dummy/report/reports.json
     각 함수는 그 시험의 데이터가 없으면 안내 문구를, 그렸으면 "" 를 돌려줌 */
  const forExam = (list, x) => list.find((d) => d.examId === x.examId);
  const setSum = (key, v) => document.querySelectorAll(`[data-sum="${key}"]`).forEach((el) => (el.textContent = v));

  // 표를 다시 그린 뒤에도 드롭다운에서 고른 상태 필터를 유지
  function refilter(selector) {
    const trigger = document.querySelector(`.dd[data-filter="${selector}"] > .select`);
    if (!trigger || !trigger.dataset.base) return; // 드롭다운 준비 전이면 필터 없음
    const label = getLabel(trigger);
    filterRows(selector, label === trigger.dataset.base ? "" : label);
  }

  // 표 머리(.thead)만 남기고 행 지우기
  const clearRows = (table) => [...table.children].forEach((el) => el.classList.contains("thead") || el.remove());

  const SEND_BADGE = { "전송 중": "badge--blue", "전송 완료": "badge--green", "전송 실패": "badge--red", "대기": "badge--gray" };
  const roomState = (r) =>
    [r.video, r.log].includes("전송 실패") ? "전송 실패" : [r.video, r.log].includes("전송 중") ? "전송 중" : "전송 완료";

  function renderProgress(x) {
    const table = document.querySelector(".pg-table");
    if (!table) return "";
    const data = forExam(DATA.progress, x);
    if (!data) return x.status === "예정" ? "시험이 시작되면 진행 현황이 표시됩니다." : "이 시험의 진행 기록이 없습니다.";
    const rooms = data.rooms;
    setSum("rooms", `${rooms.length}개`);
    ["전송 중", "전송 완료", "전송 실패"].forEach((st) => setSum(st, `${rooms.filter((r) => roomState(r) === st).length}개`));

    clearRows(table);
    table.insertAdjacentHTML(
      "beforeend",
      rooms
        .map(
          (r) => `
            <div class="divider"></div>
            <div class="tr">
              <span class="cell w72 room">${esc(r.room)}</span>
              <span class="badge badge--gray">${esc(r.capture)}</span>
              <span class="badge ${SEND_BADGE[r.video]}">${esc(r.video)}</span>
              <span class="badge ${SEND_BADGE[r.log]}">${esc(r.log)}</span>
              <span class="cell-c w65 time">${esc(r.updatedAt)}</span>
              <button class="cell-c w65 view" type="button" data-room-detail="${esc(r.room)}" aria-haspopup="dialog">보기</button>
            </div>`
        )
        .join("")
    );
    refilter(".pg-table");

    const box = document.querySelector(".fail-box");
    const failed = rooms.filter((r) => r.error);
    box.style.display = failed.length ? "" : "none";
    box.innerHTML = failed
      .map(
        (r) => `
          <div class="fail">
            <div class="fail__info">
              <div class="fail__state"><span class="badge badge--red">전송 실패</span>${esc(r.room)}</div>
              <div class="fail__detail"><span>${esc(r.error.time)}</span><span>${esc(r.error.message)}</span></div>
            </div>
            <button class="btn retry" type="button" data-room="${esc(r.room)}">전송 재시도 요청</button>
          </div>`
      )
      .join("");
    box.querySelectorAll(".retry").forEach((btn) => btn.addEventListener("click", () => retryRoom(x, btn.dataset.room)));
    table.querySelectorAll("[data-room-detail]").forEach((btn) =>
      btn.addEventListener("click", () => openRoomDetail(x, btn.dataset.roomDetail, btn))
    );
    return "";
  }

  // 재시도 요청: 실패한 항목을 "전송 중" 으로 바꾸고 다시 그림 (새로고침하면 더미 데이터로 돌아감)
  function retryRoom(x, room) {
    const r = forExam(DATA.progress, x).rooms.find((o) => o.room === room);
    if (r.video === "전송 실패") r.video = "전송 중";
    if (r.log === "전송 실패") r.log = "전송 중";
    delete r.error;
    r.updatedAt = new Date().toTimeString().slice(0, 8);
    renderProgress(x);
  }

  /* ---------- 수험실 상세 팝업 (진행·전송 현황 → 보기) ----------
     시험 선택 팝업과 같은 배경·카드. 감독관 / 진행 단계 / 전송 상태 / 오류 / 감독 요약 */
  const fmtSize = (mb) => (mb >= 1000 ? `${(mb / 1000).toFixed(2)}GB` : `${mb}MB`);
  const fmtKB = (kb) => `${kb}KB`;
  let rdModal = null;
  let rdOpener = null;

  function closeRoomDetail() {
    if (!rdModal || rdModal.hidden) return;
    rdModal.hidden = true;
    if (rdOpener && document.contains(rdOpener)) rdOpener.focus();
  }

  function openRoomDetail(x, room, opener) {
    const r = forExam(DATA.progress, x).rooms.find((o) => o.room === room);
    if (!r) return;
    rdOpener = opener;
    if (!rdModal) {
      rdModal = document.createElement("div");
      rdModal.className = "picker";
      rdModal.hidden = true;
      rdModal.innerHTML = `<div class="picker__card rd" role="dialog" aria-modal="true" aria-labelledby="rd-title" tabindex="-1"></div>`;
      document.body.appendChild(rdModal);
      rdModal.addEventListener("mousedown", (e) => {
        if (e.target === rdModal) closeRoomDetail();
      });
      rdModal.addEventListener("keydown", (e) => {
        if (e.key === "Escape") closeRoomDetail();
        if (e.key !== "Tab") return;
        const items = [...rdModal.querySelectorAll("button, a[href]")];
        const [first, last] = [items[0], items[items.length - 1]];
        if (e.shiftKey && document.activeElement === first) (e.preventDefault(), last.focus());
        else if (!e.shiftKey && document.activeElement === last) (e.preventDefault(), first.focus());
      });
    }
    const card = rdModal.querySelector(".rd");
    const state = roomState(r);
    const sups = DATA.codes.filter((c) => c.examId === x.examId && c.room === r.room);
    // 행동 감지: 행동 기록(events.json) 중 이 수험실 것 (수험실 값이 없는 기록은 시험의 기본 수험실)
    const alerts = forExam(DATA.events, x) ? logEvents(x).filter((e) => (e.room || x.room) === r.room).length : null;
    const steps = r.steps || {};
    const STEP = [
      ["captureStart", "촬영 시작"],
      ["examStart", "시험 시작"],
      ["examEnd", "시험 종료"],
      ["captureEnd", "촬영 종료"],
    ];
    const sendRow = (label, st, size, fmt) => {
      const pct = size ? Math.round((size.sent / size.total) * 100) : st === "전송 완료" ? 100 : 0;
      return `<div class="rd-send">
          <span class="rd-send__label">${label}</span>
          <div class="rd-bar ${st === "전송 실패" ? "is-fail" : ""}" role="progressbar" aria-label="${label} 진행률" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><div style="width:${pct}%"></div></div>
          <span class="rd-send__size">${size ? `${fmt(size.sent)} / ${fmt(size.total)}` : "-"}</span>
          <span class="badge ${SEND_BADGE[st]}">${esc(st)}</span>
        </div>`;
    };
    const webcam = new URLSearchParams({ room: `${x.siteShort} ${r.room}` });
    if (r.students) webcam.set("total", String(r.students.total));
    card.innerHTML = `
      <button class="rd-x" type="button" aria-label="닫기" data-rd-close><img src="../icon/x-dark.svg" alt="" /></button>
      <div class="rd-head">
        <div class="rd-head__title">
          <h2 class="picker__title rd-title" id="rd-title">${esc(r.room)}</h2>
          <span class="badge ${SEND_BADGE[state]}">${esc(state)}</span>
        </div>
        <p class="rd-sub">${esc(x.siteShort)} · ${esc(x.title.split(" ")[0])} · 최종 갱신 ${esc(r.updatedAt)}</p>
      </div>

      <section class="rd-sec">
        <h3 class="rd-sec__title">담당 감독관</h3>
        ${
          sups.length
            ? `<ul class="rd-people">${sups
                .map((c) => `<li><b>${esc(c.name)}</b><span class="badge badge--gray">${esc(c.role)}</span><span class="rd-muted">${esc(c.phone || "-")}</span></li>`)
                .join("")}</ul>`
            : `<p class="rd-muted">배정된 감독관이 없습니다.</p>`
        }
      </section>

      <section class="rd-sec">
        <h3 class="rd-sec__title">진행 단계</h3>
        <ol class="rd-steps">${STEP.map(
          ([k, label]) => `<li class="${steps[k] ? "is-done" : ""}"><span class="rd-steps__dot"></span><span class="rd-steps__label">${label}</span><span class="rd-steps__time">${esc(steps[k] || "-")}</span></li>`
        ).join("")}</ol>
      </section>

      <section class="rd-sec">
        <h3 class="rd-sec__title">전송 상태</h3>
        ${sendRow("영상", r.video, r.videoMB, fmtSize)}
        ${sendRow("운영 기록", r.log, r.logKB, fmtKB)}
        ${
          r.error
            ? `<div class="rd-error"><div><b>${esc(r.error.time)}</b><span>${esc(r.error.message)}</span></div><button class="btn retry" type="button" data-rd-retry>전송 재시도 요청</button></div>`
            : ""
        }
      </section>

      <section class="rd-sec">
        <h3 class="rd-sec__title">감독 요약</h3>
        <div class="rd-sum">
          <div><span>입실 인원</span><b>${r.students ? `${r.students.present}/${r.students.total}명` : "-"}</b></div>
          <div><span>행동 감지</span><b>${alerts == null ? "-" : `${alerts}건`}</b></div>
        </div>
      </section>

      <div class="rd-actions">
        <a class="btn btn--h36" href="webcam-full.html?${webcam}">영상 전체보기</a>
        <a class="btn btn--h36" href="report.html?${new URLSearchParams({ exam: x.examId })}">결과 리포트 보기</a>
      </div>`;
    card.querySelector("[data-rd-close]").addEventListener("click", closeRoomDetail);
    const retry = card.querySelector("[data-rd-retry]");
    if (retry)
      retry.addEventListener("click", () => {
        retryRoom(x, r.room);
        const again = document.querySelector(`[data-room-detail="${CSS.escape(r.room)}"]`);
        openRoomDetail(x, r.room, again);
      });
    rdModal.hidden = false;
    card.scrollTop = 0;
    card.focus();
  }

  // 성적: 수험번호로 명단(dummy/examinee)과 매칭, 합격선 이상이면 검토 대상
  // 합격선은 시험마다 sessionStorage 에 저장 → 결과 리포트도 같은 기준을 씀
  const cutlineOf = (x, data) => Number(sessionStorage.getItem("cutline:" + x.examId) || data.cutline);
  // 검토 대상 포함/제외를 직접 바꾼 것 (수험번호 → true/false), 합격선을 바꾸면 초기화
  const targetKey = (x) => "target:" + x.examId;
  const targetEdits = (x) => JSON.parse(sessionStorage.getItem(targetKey(x)) || "{}");
  function scoreRows(x, data) {
    const roster = Object.fromEntries(studentsOf(x).map((s) => [s.examNo, s]));
    const cut = cutlineOf(x, data);
    const edits = targetEdits(x);
    return data.results.map((r) => {
      const s = roster[r.examNo];
      const target = !!s && (r.examNo in edits ? edits[r.examNo] : r.score >= cut);
      return { ...r, seat: s ? s.seat : "-", matched: !!s, target };
    });
  }

  function renderScores(x) {
    const table = document.querySelector(".sc-table");
    if (!table) return "";
    const data = forExam(DATA.scores, x);
    if (!data)
      return x.scoreReleaseAt
        ? `아직 확정 성적이 수신되지 않았습니다. (성적 발표 예정 ${x.scoreReleaseAt})`
        : "아직 확정 성적이 수신되지 않았습니다.";

    const cut = document.querySelector(".cutline input");
    if (cut && !cut.dataset.exam) {
      // 합격선 바꾸면 검토 대상 다시 계산
      cut.addEventListener("input", () => {
        const id = cut.dataset.exam;
        if (cut.value) sessionStorage.setItem("cutline:" + id, cut.value);
        sessionStorage.removeItem(targetKey(DATA.byId[id]));
        renderScores(DATA.byId[id]);
      });
    }
    if (!table.dataset.bound) {
      // 포함/제외 배지를 누르면 반대로 (명단과 매칭된 사람만)
      table.dataset.bound = "1";
      table.addEventListener("click", (e) => {
        const btn = e.target.closest(".sc-target");
        if (!btn) return;
        const ex = DATA.byId[table.dataset.exam];
        const edits = targetEdits(ex);
        edits[btn.dataset.examNo] = btn.getAttribute("aria-pressed") !== "true";
        sessionStorage.setItem(targetKey(ex), JSON.stringify(edits));
        const keep = table.scrollTop;
        renderScores(ex);
        table.scrollTop = keep;
        const again = table.querySelector(`.sc-target[data-exam-no="${CSS.escape(btn.dataset.examNo)}"]`);
        if (again) again.focus();
      });
    }
    if (!document.documentElement.dataset.basisBound) {
      // 합격선 기준 ↔ 합격자 명단 기준을 바꾸면 표 다시 그림 (scores.html 이 basis-change 를 보냄)
      document.documentElement.dataset.basisBound = "1";
      document.addEventListener("basis-change", () => renderScores(DATA.byId[table.dataset.exam]));
    }
    table.dataset.exam = x.examId;
    if (cut && cut.dataset.exam !== x.examId) {
      cut.dataset.exam = x.examId;
      cut.value = cutlineOf(x, data);
      cut.dispatchEvent(new Event("compositionend")); // 자릿수에 맞춰 폭 다시 재기
    }

    const rows = scoreRows(x, data);
    const matched = rows.filter((r) => r.matched).length;
    const miss = rows.length - matched;
    const targets = rows.filter((r) => r.target).length;
    setSum("matched", `${matched}명`);
    setSum("mismatch", `${miss}명`);
    setSum("received", `${rows.length}명`);
    setSum("targets", `${targets}명`);
    setSum("receivedAt", data.receivedAt);
    setSum("matchInfo", `수신 ${rows.length}건 / 매칭 ${matched}건`);
    setSum("excludeNote", miss ? `매칭되지 않은 ${miss}건은 검토 대상에서 제외됩니다.` : "모든 성적이 명단과 매칭되었습니다.");
    setSum("confirm", `검토 대상 ${targets}명 확정`);

    // 합격선 기준이면 합격선 이상인 수험생만 표에 보임 (합격선 칸이 비어 있으면 전부)
    const byCutline = !!document.querySelector('[data-basis="cutline"].mode-on');
    const cutNow = cut && cut.value ? Number(cut.value) : null;
    const visible = byCutline && cutNow != null ? rows.filter((r) => r.score >= cutNow) : rows;
    const sorted = [...visible.filter((r) => r.matched).sort(seatSort), ...visible.filter((r) => !r.matched)];
    clearRows(table);
    if (!sorted.length) table.insertAdjacentHTML("beforeend", `<p class="roster-empty">합격선 ${cutNow}점 이상인 수험생이 없습니다.</p>`);
    table.insertAdjacentHTML(
      "beforeend",
      sorted
        .map(
          (r) => `
              <div class="divider"></div>
              <div class="tr"><div>
                <span class="cell w40 seat">${esc(r.seat)}</span><span class="cell-c w110">${esc(r.examNo)}</span><span class="cell-c w70">${esc(r.name)}</span><span class="cell-c w65">${esc(r.room)}</span><span class="cell-c w65">${r.score}점</span>
                ${r.matched ? '<span class="badge badge--green">매칭 완료</span>' : '<span class="badge badge--red">명단 불일치</span>'}${
            !r.matched
              ? '<span class="badge badge--gray">제외</span>'
              : `<button type="button" class="badge sc-target ${r.target ? "badge--blue" : "badge--gray"}" data-exam-no="${esc(r.examNo)}" aria-pressed="${r.target}" aria-label="${esc(r.name)} 검토 대상 ${r.target ? "포함 (누르면 제외)" : "제외 (누르면 포함)"}">${r.target ? "포함" : "제외"}</button>`
          }
              </div></div>`
        )
        .join("")
    );
    refilter(".sc-table");
    return "";
  }

  // 결과 리포트: 행동 감지(감독관 앱 알림과 같은 모양) + 검토 대상 중 검토 끝난 사람
  // 검토 완료한 수험번호: 관리자가 바꾼 것은 localStorage, 없으면 더미(reports.json)의 reviewed
  // [백엔드] localStorage 대신 서버에 저장 — 검토 완료: POST /api/exams/{examId}/reviews/{examNo}, 검토 취소: DELETE 같은 주소
  //          처음 불러올 때 reviewed 목록도 서버(GET /api/exams/{examId}/reviews)에서 받음
  const reviewKey = (x) => "yh:reviewed:" + x.examId;
  const reviewedOf = (x, data) => {
    const saved = localStorage.getItem(reviewKey(x));
    return saved ? JSON.parse(saved) : [...data.reviewed];
  };

  /* 결과 리포트가 생기는 조건 = 감독관 앱에서 영상·행동 기록 전송이 끝난 고사실이 있음 (성적과는 무관)
     흐름: 관리자 코드 발급 → 감독관 인증 → 시험 정보 확인 → 수험생 정보 수정 → 시험 시작(촬영 + 고정 좌석 수험생 행동 기록)
           → 영상·기록 전송 완료 → 관리자가 받아 결과 리포트
     성적은 나중에 와도 됨: 성적 전에는 전체 수험생을 영상 검토 목록에 두고, 성적이 오면 검토 대상(합격선 이상 등)만 */
  const reportReady = (x) =>
    !!(forExam(DATA.reports, x) || forExam(DATA.events, x) || forExam(DATA.scores, x)) ||
    ((forExam(DATA.progress, x) || { rooms: [] }).rooms.some((r) => r.video === "전송 완료"));

  function renderReport(x) {
    if (!document.querySelector(".screen__body--report")) return "";
    const score = forExam(DATA.scores, x);
    if (!reportReady(x)) {
      if (x.status === "예정") return "시험이 끝나면 결과 리포트가 표시됩니다.";
      return forExam(DATA.progress, x) ? "영상 전송이 끝나면 결과 리포트가 표시됩니다." : "이 시험의 결과 리포트가 없습니다.";
    }
    // 검토 상태가 아직 없어도 빈 값으로 리포트를 띄움
    const data = forExam(DATA.reports, x) || { examId: x.examId, reviewed: [] };
    const roomSort = (a, b) => a.room.localeCompare(b.room, "ko", { numeric: true }) || seatSort(a, b);
    // 성적이 있으면 검토 대상(성적·검토 대상에서 정한 사람), 없으면 전체 수험생
    const targets = (score ? scoreRows(x, score).filter((r) => r.target) : studentsOf(x)).sort(roomSort);
    const note = document.querySelector("[data-report-note]");
    if (note) note.hidden = !!score;
    const reviewed = reviewedOf(x, data);
    const done = targets.filter((r) => reviewed.includes(r.examNo)).length;
    setSum("alerts", `${logEvents(x).length}건`);
    setSum("targets", `${targets.length}명`);
    setSum("waiting", `${targets.length - done}명`);
    setSum("done", `${done}명`);
    if (document.querySelector("[data-rv-people]")) renderReview(x, data, targets, reviewed);
    if (document.querySelector(".log-table")) renderLog(x);
    return "";
  }

  /* ---------- 전체 기록: 수험생별 행동 누적 횟수 표 ----------
     감독관 앱이 감지한 행동은 하나하나 타임스탬프로 기록됨(원본 = dummy/report/events.json)
     → 수험생별로 행동마다 몇 번 했는지 세고, 아래 규칙으로 누적 점수를 더함

     행동(behavior)        점수
     look   두리번거리기     1회마다 +1
     away   자리비움         1번이라도 있으면 +10 (이후 횟수 세지 않음)
     glasses 안경유무        1번이라도 있으면 +10 (이후 횟수 세지 않음)
     earL   왼쪽 귀          1회마다 +1
     earR   오른쪽 귀        1회마다 +1
     tilt   몸 기울기 변화   1회마다 +1
     wrist  손목 책상 위 X   1회마다 +2

     ┌─ [백엔드 연결 메모] ───────────────────────────────────────────────────────────
     │ 원본 기록: 감독관 앱이 시험 중 감지할 때마다 한 줄씩 파일에 쌓고(끊겨도 보존), 끝나면 영상과 함께 전송
     │ GET /api/exams/{examId}/events → { startedAt, endedAt, events: [{ time, behavior, seat, name, examNo, room }] }
     │   - 지금 더미와 같은 모양 → logEvents() 만 바꾸면 됨
     │   - 횟수·점수는 서버에서 계산해 줘도 되지만, 화면은 원본으로 다시 셀 수 있게 원본도 받음
     │ 원본 파일 내려받기(CSV): GET /api/exams/{examId}/events.csv
     └──────────────────────────────────────────────────────────────────────────────── */
  const BEHAVIORS = [
    { key: "look", label: "두리번거리기", per: 1 },
    { key: "away", label: "자리비움", once: 10 },
    { key: "glasses", label: "안경유무", once: 10 },
    { key: "earL", label: "왼쪽 귀", per: 1 },
    { key: "earR", label: "오른쪽 귀", per: 1 },
    { key: "tilt", label: "몸 기울기 변화", per: 1 },
    { key: "wrist", label: "손목 책상 위 X", per: 2 },
    // 12/17 백엔드 연결로 추가 (더미 기록에는 없는 행동 → 더미 점수는 그대로)
    { key: "note", label: "쪽지", once: 10 },
    { key: "pass", label: "물건 건네기", once: 10 },
    { key: "phone", label: "휴대폰", once: 10 },
    { key: "write", label: "종료 후 작성", once: 10 },
    { key: "posture", label: "손 내리고 숙임", per: 2 },
  ];
  const behaviorPoints = (b, n) => (b.once ? (n > 0 ? b.once : 0) : n * b.per);
  // [백엔드] 원본 기록 → GET /api/exams/{examId}/events 결과로 교체
  const logEvents = (x) => (forExam(DATA.events, x) || { events: [] }).events;

  const LOG_SORTS = {
    "누적 점수 높은 순": (a, b) => b.total - a.total || seatSort(a, b),
    "누적 점수 낮은 순": (a, b) => a.total - b.total || seatSort(a, b),
    "좌석번호 순": seatSort,
    "이름 순": (a, b) => a.name.localeCompare(b.name, "ko"),
    "수험번호 순": (a, b) => a.examNo.localeCompare(b.examNo),
  };
  let logSort = "누적 점수 높은 순";

  function logRows(x) {
    const events = logEvents(x);
    return studentsOf(x).map((s) => {
      const mine = events.filter((e) => e.examNo === s.examNo);
      const counts = Object.fromEntries(BEHAVIORS.map((b) => [b.key, mine.filter((e) => e.behavior === b.key).length]));
      const total = BEHAVIORS.reduce((sum, b) => sum + behaviorPoints(b, counts[b.key]), 0);
      return { room: s.room, seat: s.seat, name: s.name, examNo: s.examNo, counts, total };
    });
  }

  // 확인필요/이상없음 표시: 시험(실제 기록 복사본 '-live' 는 원래 시험)·수험번호별. 감독관 화면에서 누른 것도 같은 서버 값
  const baseId = (x) => String(x.examId).replace(/-live$/, "");
  const markOf = (x, examNo) => ((DATA.marks || []).find((m) => m.examId === baseId(x) && m.examNo === examNo) || {}).status || "";
  let markQueue = Promise.resolve(); // 저장은 눌린 순서대로 하나씩 (연달아 눌러도 서로 덮어쓰지 않게)
  function setMark(x, examNo, status) {
    markQueue = markQueue.then(async () => {
      const latest = (await serverGet("marks")) || DATA.marks || []; // 최신 목록에 덮어쓰기 (감독관이 방금 누른 것을 지우지 않게)
      DATA.marks = latest.filter((m) => !(m.examId === baseId(x) && m.examNo === examNo));
      if (status) DATA.marks.push({ examId: baseId(x), examNo, status });
      localStorage.setItem("yh:marks", JSON.stringify(DATA.marks));
      await serverSave("marks", DATA.marks);
    });
    return markQueue;
  }

  const LOG_COLUMNS = 7; // 행동 누적 표에 보이는 행동 칸 수 (report.html 머리글과 같아야 함)
  let logExam = null;
  function renderLog(x) {
    logExam = x;
    const table = document.querySelector(".log-table");
    const box = table.querySelector("[data-log-rows]");
    const rows = logRows(x).sort(LOG_SORTS[logSort] || LOG_SORTS["누적 점수 높은 순"]);
    box.innerHTML = rows.length ? "" : `<p class="roster-empty">이 시험의 행동 기록이 없습니다.</p>`;
    box.insertAdjacentHTML(
      "beforeend",
      rows
        .map((r) => {
          // 12/17: 이 학생 점수에 많이 기여한 행동 순서대로 진하게 (1위 검정·굵게 → 낮은 순위일수록 연하게)
          // 같은 점수는 같은 순위
          // 표에는 앞의 7개 행동만 칸으로 보임 (나머지는 누적 점수에는 그대로 더해짐)
          const shown = BEHAVIORS.slice(0, LOG_COLUMNS);
          const pts = shown.map((b) => behaviorPoints(b, r.counts[b.key]));
          const ranks = [...new Set(pts.filter((p) => p > 0))].sort((a, c) => c - a);
          const cells = shown.map((b, bi) => {
            const n = r.counts[b.key];
            if (!n) return `<span class="log-zero">0</span>`;
            const p = pts[bi];
            const idx = ranks.indexOf(p);
            const k = ranks.length === 1 ? 1 : 1 - (idx / (ranks.length - 1)) * 0.85;
            const mix = (a, z) => Math.round(a + (z - a) * k);
            const color = `rgb(${mix(150, 17)},${mix(157, 17)},${mix(166, 17)})`;
            const weight = idx === 0 ? 700 : idx === 1 ? 600 : 400;
            return `<span style="color:${color};font-weight:${weight}" title="${esc(b.label)} ${n}회 → ${p}점 (기여 ${idx + 1}위)">${n}</span>`;
          }).join("");
          const st = markOf(x, r.examNo);
          return `<div class="divider"></div><div class="tr"><div>
              <span>${esc(r.room)}</span><span class="seat">${esc(r.seat)}</span><span>${esc(r.name)}</span><span>${esc(r.examNo)}</span>${cells}<span class="log-total">${r.total}점</span>
              <button type="button" class="badge log-flag ${st === "check" ? "badge--red" : "badge--gray"}" data-no="${esc(r.examNo)}" aria-pressed="${st === "check"}" aria-label="${esc(r.name)} ${st === "check" ? "확인필요 (누르면 이상없음)" : "이상없음 (누르면 확인필요)"}">${st === "check" ? "확인필요" : "이상없음"}</button>
            </div></div>`;
        })
        .join("")
    );
    // 머리글은 스크롤 밖 → 행 목록 세로 스크롤바 폭(--sb)만큼 머리글 칸을 맞추고,
    // 가로 스크롤바 높이(--sbh)만큼 행 목록을 늘려 8행이 그대로 보이게 함
    const head = table.querySelector(".thead");
    const fitHead = () => {
      table.style.setProperty("--sb", box.offsetWidth - box.clientWidth + "px");
      table.style.setProperty("--sbh", box.offsetHeight - box.clientHeight + "px");
      head.scrollLeft = box.scrollLeft;
    };
    if (!box.dataset.markBound) {
      box.dataset.markBound = "1";
      box.addEventListener("click", (e) => {
        const btn = e.target.closest(".log-flag");
        if (!btn || !logExam) return;
        const check = btn.getAttribute("aria-pressed") !== "true"; // 누를 때마다 확인필요 ↔ 이상없음
        btn.setAttribute("aria-pressed", String(check));
        btn.classList.toggle("badge--red", check);
        btn.classList.toggle("badge--gray", !check);
        btn.textContent = check ? "확인필요" : "이상없음";
        setMark(logExam, btn.dataset.no, check ? "check" : null);
      });
    }
    fitHead();
    requestAnimationFrame(fitHead); // --sbh 반영 후 한 번 더
    if (!table.dataset.fit) {
      table.dataset.fit = "1";
      window.addEventListener("resize", fitHead);
      // 탭이 숨겨져 있다가 보이면 그때 다시 잼
      new ResizeObserver(fitHead).observe(box);
      // 가로 위치 맞추기: 행 목록을 밀면 머리글도, 머리글 위에서 (터치패드로) 밀면 행 목록도
      box.addEventListener("scroll", () => {
        if (head.scrollLeft !== box.scrollLeft) head.scrollLeft = box.scrollLeft;
      });
      head.addEventListener("scroll", () => {
        if (box.scrollLeft !== head.scrollLeft) box.scrollLeft = head.scrollLeft;
      });
    }
    const dd = document.querySelector("[data-log-sort]");
    if (dd && !dd.dataset.bound) {
      dd.dataset.bound = "1";
      dd.addEventListener("dd-change", (e) => {
        logSort = e.detail.value;
        renderLog(logExam);
      });
    }
  }

  /* ---------- 수험생별 영상 검토 ----------
     왼쪽: 검토 대상 4명씩(검색·페이지), 오른쪽: 고른 사람의 감지 구간 영상과 검토 완료
     영상은 아직 없어서 감지 구간마다 15초짜리 구간이 이어진 것으로 보고 재생 위치만 움직임

     ┌─ [백엔드 연결 메모] ───────────────────────────────────────────────────────────
     │ 흐름: 감독관 앱이 고사실 웹캠을 녹화 → 시험이 끝나면 영상과 행동 감지 기록을 서버로 전송
     │       → 관리자 결과 리포트에서 그 영상을 재생하고, 수험생별 감지 구간을 눌러 그 시각으로 이동
     │
     │ 1) 영상 (고사실 단위 — 한 고사실 영상 안에 그 고사실 수험생 모두가 찍힘)
     │    GET /api/exams/{examId}/rooms/{room}/video
     │    → { url, startedAt: "09:53:31"(촬영 시작 시각), duration: 초, status: "전송 완료" | "전송 중" | "전송 실패" }
     │    - report.html 의 <video data-rv-player> 에 url 을 넣고 hidden 을 풂 (검은 화면 대신 영상)
     │    - 전송 중·실패면 영상 자리에 상태 안내 (진행·전송 현황의 상태와 같음)
     │
     │ 2) 행동 감지 기록 (수험생 단위 — 감독관 앱이 감지한 행동이 전부 기록됨)
     │    전체 기록과 같은 원본을 씀: GET /api/exams/{examId}/events (위 "전체 기록" 메모)
     │    → events: [{ time: "10:20:26", behavior: "look", seat, name, examNo, room }]
     │    - 지금 더미(dummy/report/events.json)와 같은 모양 → logEvents() 만 바꾸면 됨
     │    - 감지 구간 한 줄 = 기록 하나. 누르면 영상의 (time - startedAt) 초로 이동
     │
     │ 3) 재생: 지금의 가짜 타이머(RV.t, setInterval) 대신 <video> 를 씀
     │    - 재생/일시정지 → video.play() / video.pause()
     │    - 시간·진행 막대 → video.currentTime / video.duration (timeupdate 이벤트로 drawTime)
     │    - 감지 구간·막대 클릭 → video.currentTime = 초
     │    - 지금 재생 위치가 어느 감지 구간인지 → 각 기록의 (time - startedAt) 로 계산
     │
     │ 4) 전체보기(웹캠 전체화면) → webcam-full.html 에 같은 영상 url 과 지금 재생 위치를 넘김
     └──────────────────────────────────────────────────────────────────────────────── */
  const RV_PAGE = 4;
  const RV_CLIP = 15; // [백엔드] 실제 영상이 오면 필요 없음 (가짜 재생용 구간 길이)
  const RV = { exam: null, sel: null, page: 0, q: "", t: 0, timer: null, ctx: null };
  const mmss = (sec) => `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;

  function renderReview(x, data, targets, reviewed) {
    if (RV.exam !== x.examId) {
      // 시험이 바뀌면 처음부터: 검토 대기 중 첫 사람
      RV.exam = x.examId;
      RV.q = "";
      const search = document.querySelector("[data-rv-search]");
      if (search) search.value = "";
      // 웹캠 전체화면에서 돌아오면(?no=) 보던 수험자, 아니면 검토 대기 중 첫 사람
      const back = new URLSearchParams(location.search).get("no");
      const first = targets.find((r) => r.examNo === back) || targets.find((r) => !reviewed.includes(r.examNo)) || targets[0];
      selectPerson(first ? first.examNo : null, false);
      RV.page = first ? Math.floor(targets.indexOf(first) / RV_PAGE) : 0;
    }
    RV.ctx = { x, data, targets, reviewed };
    bindReview();
    drawPeople();
    drawMain();
  }

  function selectPerson(examNo, redraw = true) {
    stopPlay();
    RV.sel = examNo;
    RV.t = 0;
    if (redraw) {
      drawPeople();
      drawMain();
    }
  }

  function drawPeople() {
    const { targets, reviewed } = RV.ctx;
    const q = RV.q.trim();
    const list = q ? targets.filter((r) => r.name.includes(q) || r.examNo.includes(q)) : targets;
    const pages = Math.max(1, Math.ceil(list.length / RV_PAGE));
    RV.page = Math.min(RV.page, pages - 1);
    document.querySelector("[data-rv-count]").textContent = `${targets.length}명`;
    document.querySelector("[data-rv-page]").textContent = `${RV.page + 1} / ${pages}`;
    document.querySelector('[data-page="prev"]').disabled = RV.page === 0;
    document.querySelector('[data-page="next"]').disabled = RV.page >= pages - 1;
    const box = document.querySelector("[data-rv-people]");
    box.innerHTML = list.length
      ? list
          .slice(RV.page * RV_PAGE, RV.page * RV_PAGE + RV_PAGE)
          .map((r) => {
            const ok = reviewed.includes(r.examNo);
            return `<button class="rv-person" type="button" data-no="${esc(r.examNo)}" aria-current="${r.examNo === RV.sel}">
                <span class="rv-person__who"><span class="rv-person__name">${esc(r.name)}</span><span class="rv-person__meta">${esc(r.examNo)} · ${esc(r.room)}</span></span>
                <span class="badge ${ok ? "badge--green" : "badge--blue"}">${ok ? "검토 완료" : "검토 대기"}</span>
              </button>`;
          })
          .join("")
      : `<p class="rv-empty">${q ? "검색 결과가 없습니다." : "검토 대상이 없습니다."}</p>`;
  }

  const rvPerson = () => RV.ctx.targets.find((r) => r.examNo === RV.sel);
  // 수험생의 감지 구간 = 전체 기록 표와 같은 행동 기록(events.json), 행동 이름은 BEHAVIORS 의 label
  const behaviorLabel = (key) => (BEHAVIORS.find((b) => b.key === key) || { label: key }).label;
  const rvAlerts = (p) =>
    p
      ? logEvents(RV.ctx.x)
          .filter((e) => e.examNo === p.examNo)
          .sort((a, b) => a.time.localeCompare(b.time))
          .map((e) => ({ ...e, action: behaviorLabel(e.behavior) }))
      : [];
  // [백엔드] 영상 길이 → video.duration
  // [백엔드 연결 12/17] '실제 기록' 시험: 기록에 영상 이름(video)·영상 시각(t)이 있으면 실제 녹화 영상으로 검토
  //   영상 = GET /api/videos/{영상 이름} (main/server.py), 감지 구간을 누르면 그 장면 2초 전으로 이동. 더미 시험은 예전처럼 가짜 타이머
  const rvLive = () => {
    const ev = RV.ctx && forExam(DATA.events, RV.ctx.x);
    return ev && ev.video ? ev : null;
  };
  const rvPlayer = () => document.querySelector("[data-rv-player]");
  const rvDur = (p) => (rvLive() ? rvPlayer().duration || 0 : Math.max(1, rvAlerts(p).length) * RV_CLIP);

  function drawMain() {
    const p = rvPerson();
    const alerts = rvAlerts(p);
    const ok = !!p && RV.ctx.reviewed.includes(p.examNo);
    const q = (sel) => document.querySelector(sel);
    q("[data-rv-name]").textContent = p ? `${p.name} · ${p.examNo}` : "검토할 수험자가 없습니다";
    q("[data-rv-room]").textContent = p ? p.room : "";
    q("[data-rv-seat]").textContent = p ? `좌석번호 ${p.seat}` : "";
    const state = q("[data-rv-state]");
    state.hidden = !p;
    state.className = `badge ${ok ? "badge--green" : "badge--blue"}`;
    state.textContent = ok ? "검토 완료" : "검토 대기";
    q("[data-rv-marks-title]").textContent = `감지 구간 · ${alerts.length}건`;
    q("[data-rv-marks]").innerHTML = alerts.length
      ? alerts
          .map(
            (a, i) => `<button class="rv-mark" type="button" data-mark="${i}"><span class="rv-mark__time">${esc(a.time)}</span><span class="rv-mark__what">${esc(a.action)}</span></button>`
          )
          .join("")
      : `<p class="rv-empty">${p ? "자동 감지된 구간이 없습니다." : ""}</p>`;
    q("[data-rv-note]").textContent = !p
      ? "성적·검토 대상에서 검토 대상을 확정하세요."
      : ok
      ? "검토를 완료했습니다. 다시 보려면 검토 취소를 누르세요."
      : "자동 감지 구간을 확인한 뒤 검토를 완료하세요.";
    const doneBtn = q("[data-rv-done]");
    doneBtn.disabled = !p;
    doneBtn.textContent = ok ? "검토 취소" : "검토 완료";
    doneBtn.classList.toggle("btn--primary", !ok);
    doneBtn.style.color = ok ? "" : "#fefefe";
    q("[data-rv-play]").disabled = !p;
    // 전체보기 → 웹캠 전체화면 (고사실 전체를 찍어 전송받은 영상), 닫으면 이 수험자로 돌아옴
    const full = q("[data-rv-full]");
    full.href = p
      ? "webcam-full.html?" +
        new URLSearchParams({
          exam: RV.ctx.x.examId,
          no: p.examNo, // 닫고 돌아올 때 다시 고를 수험자
          room: `${RV.ctx.x.siteShort} ${p.room}`,
          // 영상은 고사실 전체를 찍은 것 → 그 고사실 수험자 수
          total: String(studentsOf(RV.ctx.x).filter((st) => !st.room || st.room === p.room).length),
          // 실제 기록: 같은 녹화 영상과 지금 재생 위치 (누르는 순간 위치로 바꿈 — bindReview)
          ...(rvLive() ? { video: `/api/videos/${encodeURIComponent(rvLive().video)}`, t: "0" } : {}),
        })
      : "webcam-full.html";
    const live = rvLive();
    const player = rvPlayer();
    if (player) {
      player.hidden = !live;
      const src = live ? `/api/videos/${encodeURIComponent(live.video)}` : "";
      if ((player.dataset.src || "") !== src) {
        player.pause();
        player.dataset.src = src;
        if (src) player.src = src;
        else player.removeAttribute("src");
        player.load();
        // 브라우저가 녹화한 webm 은 길이 정보가 없어 duration 이 Infinity → 끝까지 한 번 건너뛰어 길이를 알아냄
        player.addEventListener(
          "loadedmetadata",
          () => {
            if (player.duration !== Infinity) return;
            player.currentTime = 1e101;
            player.addEventListener("timeupdate", () => ((player.currentTime = 0), drawTime()), { once: true });
          },
          { once: true }
        );
      }
    }
    drawTime();
  }

  function drawTime() {
    const p = rvPerson();
    const dur = p ? rvDur(p) : 0;
    const live = rvLive();
    const t = live ? rvPlayer().currentTime || 0 : Math.min(RV.t, dur);
    document.querySelector("[data-rv-time]").textContent = `${mmss(t)} / ${mmss(dur)}`;
    document.querySelector("[data-rv-bar]").style.width = dur ? `${(t / dur) * 100}%` : "0";
    const track = document.querySelector("[data-rv-track]");
    track.setAttribute("aria-valuemax", String(dur));
    track.setAttribute("aria-valuenow", String(Math.floor(t)));
    track.setAttribute("aria-valuetext", `${mmss(t)} / ${mmss(dur)}`);
    const cur = live
      ? rvAlerts(p).reduce((k, a, i) => (a.t != null && a.t - 2 <= t + 0.3 ? i : k), -1)   // 지금 영상 위치 직전의 감지 구간
      : Math.min(Math.floor(t / RV_CLIP), rvAlerts(p).length - 1);
    document.querySelectorAll("[data-mark]").forEach((m) => m.setAttribute("aria-current", String(Number(m.dataset.mark) === cur)));
    // 재생 중이면 일시정지(pause) 아이콘, 멈춰 있으면 재생 아이콘
    const play = document.querySelector("[data-rv-play]");
    const icon = play.querySelector("img");
    const playing = live ? !rvPlayer().paused : !!RV.timer;
    play.setAttribute("aria-label", playing ? "일시정지" : "재생");
    icon.src = `../icon/${playing ? "pause.svg" : "play-filled.svg"}`;
    icon.width = icon.height = playing ? 14 : 16;
  }

  function stopPlay() {
    clearInterval(RV.timer);
    RV.timer = null;
    const pl = rvPlayer();
    if (pl && !pl.paused) pl.pause();
  }

  // [백엔드] 실제 영상이면 여기서 video.currentTime = sec
  function seek(sec) {
    const p = rvPerson();
    if (!p) return;
    if (rvLive()) {
      rvPlayer().currentTime = Math.max(0, sec);
      return drawTime();
    }
    RV.t = Math.max(0, Math.min(sec, rvDur(p)));
    drawTime();
  }

  function bindReview() {
    const main = document.querySelector("[data-rv-main]");
    if (main.dataset.bound) return;
    main.dataset.bound = "1";
    const full = document.querySelector("[data-rv-full]");
    full.addEventListener("click", () => {
      if (!rvLive() || !full.href.includes("video=")) return;
      const u = new URL(full.href);
      u.searchParams.set("t", String(Math.floor(rvPlayer().currentTime || 0)));
      full.href = u.toString();
    });
    const pl = rvPlayer();
    if (pl) ["timeupdate", "play", "pause", "loadedmetadata", "seeked"].forEach((ev) => pl.addEventListener(ev, () => RV.ctx && drawTime()));
    document.querySelector("[data-rv-people]").addEventListener("click", (e) => {
      const b = e.target.closest(".rv-person");
      if (b) selectPerson(b.dataset.no);
    });
    document.querySelector("[data-rv-search]").addEventListener("input", (e) => {
      RV.q = e.target.value;
      RV.page = 0;
      drawPeople();
    });
    document.querySelectorAll("[data-page]").forEach((b) =>
      b.addEventListener("click", () => {
        RV.page += b.dataset.page === "next" ? 1 : -1;
        drawPeople();
      })
    );
    // [백엔드] 가짜 타이머 대신 video.play() / video.pause(), 시간은 timeupdate 이벤트로
    document.querySelector("[data-rv-play]").addEventListener("click", () => {
      const p = rvPerson();
      if (!p) return;
      if (rvLive()) {
        const v = rvPlayer();
        if (v.paused) v.play().catch(() => {});
        else v.pause();
        return drawTime();
      }
      if (RV.timer) {
        stopPlay();
        return drawTime();
      }
      if (RV.t >= rvDur(p)) RV.t = 0; // 끝까지 봤으면 처음부터
      RV.timer = setInterval(() => {
        RV.t += 0.25;
        if (RV.t >= rvDur(p)) {
          RV.t = rvDur(p);
          stopPlay();
        }
        drawTime();
      }, 250);
      drawTime();
    });
    document.querySelector("[data-rv-marks]").addEventListener("click", (e) => {
      const m = e.target.closest("[data-mark]");
      if (!m) return;
      const a = rvAlerts(rvPerson())[Number(m.dataset.mark)];
      if (rvLive() && a && a.t != null) seek(Math.max(0, a.t - 2));   // 실제 영상: 경고 2초 전부터
      else seek(Number(m.dataset.mark) * RV_CLIP);
    });
    const track = document.querySelector("[data-rv-track]");
    track.addEventListener("click", (e) => {
      const p = rvPerson();
      if (!p) return;
      const r = track.getBoundingClientRect();
      seek(((e.clientX - r.left) / r.width) * rvDur(p));
    });
    track.addEventListener("keydown", (e) => {
      const step = { ArrowRight: 5, ArrowLeft: -5 }[e.key];
      if (!step) return;
      e.preventDefault();
      seek(RV.t + step);
    });
    // 검토 완료 / 검토 취소 → 저장만 하고 보던 수험자·목록 페이지는 그대로
    document.querySelector("[data-rv-done]").addEventListener("click", () => {
      const { x, data } = RV.ctx;
      const p = rvPerson();
      if (!p) return;
      let list = reviewedOf(x, data);
      list = list.includes(p.examNo) ? list.filter((n) => n !== p.examNo) : [...list, p.examNo];
      localStorage.setItem(reviewKey(x), JSON.stringify(list));
      renderReport(x);
    });
  }

  // 지금 페이지의 시험별 내용 그리기 → 보여줄 게 없으면 안내 문구
  const renderExamPage = (x) => renderProgress(x) || renderScores(x) || renderReport(x);

  /* 상태 새로고침: 아이콘이 한 바퀴 돌고, 진행 현황 데이터만 다시 받아 표를 새로 그림 (페이지는 그대로) */
  function bindRefresh() {
    document.querySelectorAll("[data-refresh]").forEach((btn) => {
      const icon = btn.querySelector("img");
      btn.addEventListener("click", () => {
        if (btn.classList.contains("is-spinning")) return; // 도는 중에는 한 번만
        btn.classList.add("is-spinning");
        const spun = new Promise((r) => {
          icon.addEventListener("animationend", r, { once: true });
          setTimeout(r, 800); // 애니메이션을 끈 환경(동작 줄이기)에서도 끝나게
        });
        const fresh = fetch("../dummy/progress/progress.json", { cache: "no-store" })
          .then((res) => res.json())
          .then((list) => (DATA.progress = list.concat(DATA.progress.filter((r) => String(r.examId).endsWith("-live")))))   // 실제 기록 시험 유지
          .catch(() => {});
        Promise.all([spun, fresh]).then(() => {
          btn.classList.remove("is-spinning");
          const x = DATA.byId[sessionStorage.getItem("exam")];
          if (x) renderProgress(x);
        });
      });
    });
  }

  /* ---------- 시험 선택 모달 ----------
     <button class="select" data-exam-picker>시험 선택<img></button>
     선택한 시험은 sessionStorage 에 저장되어 진행·성적·리포트 화면이 함께 씀 */
  const EXAM_BADGE = { "예정": "badge--gray", "진행 중": "badge--green", "진행 완료": "badge--blue" };
  const examLabel = (x) => `${x.title} · ${x.siteShort}`;

  function bindExamPicker() {
    const triggers = [...document.querySelectorAll("[data-exam-picker]")];
    const app = document.querySelector(".app");
    if (!triggers.length || !app) return;
    // 주소에 ?exam= 이 있으면 그 시험을 고른 상태로 시작
    const q = new URLSearchParams(location.search).get("exam");
    if (q && DATA.byId[q]) sessionStorage.setItem("exam", q);

    const picker = document.createElement("div");
    picker.className = "picker";
    picker.hidden = true;
    picker.innerHTML = `
      <div class="picker__card" tabindex="-1" role="dialog" aria-modal="true" aria-labelledby="picker-title">
        <div class="picker__head">
          <h2 class="picker__title" id="picker-title">시험 목록</h2>
          <div class="picker__tools">
            <input class="picker__search" type="search" placeholder="시험명 검색" aria-label="시험명 검색" />
            <div class="dd">
              <button class="select" type="button">전체 상태<img src="../icon/chevron-down-gray.svg" alt="" /></button>
              <div class="dd__menu" hidden>
                <button class="dd__opt badge badge--gray">예정</button>
                <button class="dd__opt badge badge--blue">진행 중</button>
                <button class="dd__opt badge badge--green">진행 완료</button>
              </div>
            </div>
          </div>
        </div>
        <div class="picker__table">
          <div class="picker__thead">
            <span class="picker__c1">시험명</span>
            <span class="picker__c2">시험 일시</span>
            <span class="picker__c3">시험장</span>
            <span class="picker__c4">상태</span>
          </div>
          ${DATA.exams
            .map(
              (x) => `
          <button class="picker__row" type="button" data-id="${esc(x.examId)}">
            <span class="picker__c1 picker__name">${esc(x.title)}</span>
            <span class="picker__c2 picker__when"><b>${esc(x.date)}</b><span>${esc(x.time)}</span></span>
            <span class="picker__c3 picker__site">${esc(x.siteShort)}</span>
            <span class="picker__c4"><span class="badge ${EXAM_BADGE[x.status]}">${x.status}</span></span>
          </button>`
            )
            .join("")}
          <p class="picker__empty" hidden>조건에 맞는 시험이 없습니다.</p>
        </div>
      </div>`;
    // 캔버스(.app) 밖 body 에 붙여 창 전체를 덮음 (캔버스 가장자리 이음새 방지), 배율은 --s
    document.body.appendChild(picker);

    const search = picker.querySelector(".picker__search");
    const statusDd = picker.querySelector(".dd");
    const statusBtn = statusDd.querySelector(".select");
    const rows = [...picker.querySelectorAll(".picker__row")];
    const empty = picker.querySelector(".picker__empty");
    let lastTrigger = null;

    function apply() {
      const q = search.value.trim().toLowerCase();
      const st = getLabel(statusBtn);
      let shown = 0;
      rows.forEach((row) => {
        const x = DATA.byId[row.dataset.id];
        const ok = (!q || `${x.title} ${x.site}`.toLowerCase().includes(q)) && (st === "전체 상태" || x.status === st);
        row.hidden = !ok;
        if (ok) shown++;
      });
      empty.hidden = shown > 0;
    }

    // 시험을 고르기 전에는 제목줄 아래 내용을 숨기고 안내 문구만 가운데에
    const body = document.querySelector(".screen__body");
    if (body && !body.querySelector(".exam-empty")) {
      const empty = document.createElement("p");
      empty.className = "exam-empty";
      empty.textContent = "시험을 선택해주세요.";
      body.appendChild(empty);
    }

    function paint() {
      const saved = sessionStorage.getItem("exam");
      const selected = !!DATA.byId[saved];
      rows.forEach((row) => row.classList.toggle("is-selected", row.dataset.id === saved));
      triggers.forEach((t) => {
        const x = selected ? DATA.byId[saved] : null;
        // 상자 폭(107)은 그대로: 회차("제583회")만 보이고 전체 이름은 title 로
        setLabel(t, x ? (x.title.match(/^제\d+회/) || [x.title])[0] : "시험 선택");
        t.title = x ? examLabel(x) : "";
        t.setAttribute("aria-label", x ? `시험 선택: ${examLabel(x)}` : "시험 선택");
      });
      const msg = selected ? renderExamPage(DATA.byId[saved]) : "시험을 선택해주세요.";
      const emptyEl = document.querySelector(".exam-empty");
      if (emptyEl) emptyEl.textContent = msg;
      document.documentElement.toggleAttribute("data-no-exam", !!msg);
    }

    function open(trigger) {
      lastTrigger = trigger;
      picker.hidden = false;
      apply();
      picker.querySelector(".picker__card").focus();
    }

    function close(focus) {
      closeDd();
      picker.hidden = true;
      if (focus && lastTrigger) lastTrigger.focus();
    }

    initDropdown(statusDd);
    statusDd.querySelectorAll(".dd__opt").forEach((o) => o.addEventListener("click", apply));
    search.addEventListener("input", apply);
    rows.forEach((row) =>
      row.addEventListener("click", () => {
        sessionStorage.setItem("exam", row.dataset.id);
        paint();
        close();
      })
    );
    picker.addEventListener("click", (e) => {
      if (e.target === picker) close();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !picker.hidden && !openDd) close(true);
    });
    triggers.forEach((t) => {
      t.setAttribute("aria-haspopup", "dialog");
      t.addEventListener("click", () => open(t));
    });
    paint();
  }

  /* 수험자 명단 + : 행 아래에 수험자 정보 펼치기 (+ 가 × 로 회전) */
  function bindRosterMore() {
    document.querySelectorAll(".roster-table .add").forEach((btn) => {
      const more = btn.closest(".tr").nextElementSibling;
      if (!more || !more.classList.contains("roster-more")) return;
      btn.addEventListener("click", () => {
        const open = more.hidden;
        more.hidden = !open;
        btn.classList.toggle("is-open", open);
        btn.setAttribute("aria-expanded", String(open));
        btn.setAttribute("aria-label", open ? "수험자 정보 닫기" : "수험자 정보 보기");
      });
    });
  }

  /* 명단 파일을 고르면 읽어서 미리보기에 보여주고, '등록'을 누르면 서버에 저장 (감독관 화면이 이 명단·좌석 배치를 씀) */
  const ROSTER_HEAD = {
    seat: ["좌석", "좌석번호", "seat"],
    examNo: ["수험번호", "수험 번호", "examno", "번호"],
    name: ["이름", "성명", "name"],
    phone: ["휴대전화", "휴대폰", "전화", "전화번호", "연락처", "phone"],
    gender: ["성별", "gender"],
    birth: ["생년월일", "생일", "birth"],
    school: ["학교", "소속", "school"],
  };
  let pendingRoster = null; // 올린 파일에서 읽은 명단 (아직 저장 전)

  // CSV·TSV 한 줄씩 → 칸 배열 (따옴표 안의 쉼표·줄바꿈 처리)
  function parseDelimited(text) {
    const delim = text.split("\n", 1)[0].includes("\t") ? "\t" : ",";
    const rows = [];
    let row = [], cell = "", q = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (q) {
        if (c === '"' && text[i + 1] === '"') (cell += '"'), i++;
        else if (c === '"') q = false;
        else cell += c;
      } else if (c === '"') q = true;
      else if (c === delim) (row.push(cell), (cell = ""));
      else if (c === "\n" || c === "\r") {
        if (c === "\r" && text[i + 1] === "\n") i++;
        row.push(cell);
        rows.push(row);
        (row = []), (cell = "");
      } else cell += c;
    }
    if (cell || row.length) (row.push(cell), rows.push(row));
    return rows;
  }

  async function readTable(file) {
    if (/\.(xlsx|xls)$/i.test(file.name)) {
      const XLSX = await import("https://cdn.sheetjs.com/xlsx-0.20.3/package/xlsx.mjs");
      const wb = XLSX.read(await file.arrayBuffer());
      return XLSX.utils.sheet_to_json(wb.Sheets[wb.SheetNames[0]], { header: 1, raw: false, defval: "" });
    }
    const buf = await file.arrayBuffer();
    let text = new TextDecoder("utf-8").decode(buf);
    if (text.includes("\ufffd")) text = new TextDecoder("euc-kr").decode(buf); // 엑셀에서 저장한 한글 CSV
    return parseDelimited(text.replace(/^\ufeff/, ""));
  }

  function rosterFromTable(rows) {
    const head = (rows[0] || []).map((h) => String(h).trim().toLowerCase());
    const col = {};
    for (const [key, names] of Object.entries(ROSTER_HEAD)) col[key] = head.findIndex((h) => names.includes(h));
    if (col.seat < 0 || col.name < 0) throw new Error("첫 줄에 '좌석', '이름' 칸이 있어야 합니다. (수험번호·휴대전화·성별·생년월일·학교는 선택)");
    const get = (r, k) => (col[k] >= 0 ? String(r[col[k]] ?? "").trim() : "");
    const seen = new Set();
    const examinees = [];
    for (const r of rows.slice(1)) {
      const seat = get(r, "seat").toUpperCase();
      if (!/^[A-Z]\d+$/.test(seat) || !get(r, "name") || seen.has(seat)) continue; // 좌석 형식(A1)이 아니거나 이름이 없거나 좌석이 겹치는 줄은 건너뜀
      seen.add(seat);
      examinees.push({ seat, name: get(r, "name"), examNo: get(r, "examNo"), gender: get(r, "gender") || "남", birth: get(r, "birth"), school: get(r, "school"), phone: get(r, "phone") });
    }
    if (!examinees.length) throw new Error("읽을 수 있는 수험자가 없습니다. (좌석은 A1 형식)");
    return examinees;
  }

  function bindRosterFile() {
    document.querySelectorAll("input[data-roster-file]").forEach((input) =>
      input.addEventListener("table-file", async (e) => {
        const file = e.detail;
        const x = pageExam();
        try {
          const examinees = rosterFromTable(await readTable(file));
          pendingRoster = { examId: x.examId, room: roomOfPage(x), examinees };
          DATA.rosters = DATA.rosters.filter((r) => !(r.examId === x.examId && roomKey(r.room) === roomKey(pendingRoster.room))).concat(pendingRoster);
          const name = document.querySelector('[data-exam-field="rosterFile"]');
          if (name) name.textContent = file.name;
          renderExamInfo();
          document.querySelectorAll(".roster-table").forEach(clearRows);
          renderRoster();
          bindSeatCharts();
          bindRosterMore();
        } catch (err) {
          pendingRoster = null;
          alert(err.message || "명단 파일을 읽지 못했습니다.");
        }
      })
    );
    // '등록': 올린 명단을 서버에 저장한 뒤 시험 상세로
    document.querySelectorAll('a.btn--primary[href="exam-detail.html"]').forEach((a) => {
      if (!document.querySelector("input[data-roster-file]")) return;
      a.addEventListener("click", async (e) => {
        e.preventDefault();
        if (pendingRoster) {
          const raw = ((await serverGet("rosters")) || DATA.rosters.filter((r) => !String(r.examId).endsWith("-live"))).filter(
            (r) => !(r.examId === pendingRoster.examId && roomKey(r.room) === roomKey(pendingRoster.room))
          );
          if (!(await serverSave("rosters", raw.concat(pendingRoster)))) {
            alert("서버에 저장하지 못했습니다. main/server.py 로 열었는지 확인하세요.");
            return;
          }
        }
        location.href = "exam-detail.html";
      });
    });
  }

  /* 시험 등록 · 시험 정보 수정: 서버에 저장 → 감독관 화면이 이 시험 정보를 씀 */
  function bindExamForm() {
    const form = document.querySelector("[data-exam-form]");
    if (!form) return;
    const isNew = new URLSearchParams(location.search).has("new");
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const v = (n) => (form.elements[n] ? form.elements[n].value.trim() : "");
      const m = v("date").match(/(\d{4})\.(\d{1,2})\.(\d{1,2})\((.)\)/);
      if (!m) {
        alert("날짜를 2026.12.27(일) 형식으로 입력하세요.");
        return;
      }
      const datetime = `${m[1]}년 ${+m[2]}월 ${+m[3]}일(${m[4]}) ${v("start")}`;
      const raw = (await serverGet("exams")) || DATA.exams.filter((x) => !x.live).map(({ date, time, status, live, ...r }) => r);
      const old = isNew ? null : raw.find((x) => x.examId === (pageExam() || {}).examId);
      const site = v("site");
      const next = {
        ...(old || { rooms: 30, scoreReleaseAt: "" }),
        examId: old ? old.examId : `exam-${Date.now().toString(36)}`,
        title: v("title"),
        datetime,
        site,
        siteShort: old && old.site === site ? old.siteShort : site.replace(/\s*고사장$/, ""),
        room: v("room"),
        region: v("region"),
        duration: v("duration"),
        rows: Number(v("rows")) || undefined,
        cols: Number(v("cols")) || undefined,
      };
      const list = old ? raw.map((x) => (x.examId === next.examId ? next : x)) : [next, ...raw];
      if (!(await serverSave("exams", list))) {
        alert("서버에 저장하지 못했습니다. main/server.py 로 열었는지 확인하세요.");
        return;
      }
      sessionStorage.setItem("exam", next.examId);
      location.href = "exam-detail.html";
    });
  }

  /* 표 파일만 업로드: <input type="file" data-table-file>
     CSV·TSV·XLSX·XLS 가 아니면 알리고 선택 취소, 맞으면 "table-file" 이벤트(detail = File) */
  const TABLE_EXT = /\.(csv|tsv|xlsx|xls)$/i;
  function bindTableFiles() {
    document.querySelectorAll("input[type=file][data-table-file]").forEach((input) => {
      input.addEventListener("change", () => {
        const file = input.files[0];
        if (!file) return;
        if (!TABLE_EXT.test(file.name)) {
          alert("CSV, XLSX 등 표 파일만 업로드할 수 있습니다.");
          input.value = "";
          return;
        }
        input.dispatchEvent(new CustomEvent("table-file", { detail: file }));
      });
    });
  }

  /* 날짜 입력: 캘린더 아이콘 → 달력, 고른 날짜를 "2026.11.19(목)" 형식으로 표시 */
  const WEEK = "일월화수목금토";
  function bindDateFields() {
    document.querySelectorAll(".date-field").forEach((field) => {
      const text = field.querySelector("input:not([type=date])");
      const picker = field.querySelector(".date-field__picker");
      const btn = field.querySelector(".date-field__btn");
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        try {
          picker.showPicker();
        } catch {
          picker.focus();
          picker.click();
        }
      });
      picker.addEventListener("change", () => {
        if (!picker.value) return;
        const [y, m, d] = picker.value.split("-");
        const day = WEEK[new Date(+y, +m - 1, +d).getDay()];
        text.value = `${y}.${m}.${d}(${day})`;
        text.dispatchEvent(new Event("input", { bubbles: true }));
      });
    });
  }

  /* 좌석 배치도: 감독관 앱(script.js SV_SEATS.render)과 같은 방식
     수험생 명단(dummy/examinee/student1~5.json)으로 교탁 + 열(A~) x 번호(1~) 칸을 그림 */
  const esc = (v) =>
    String(v).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  function renderSeatChart(el, students) {
    const cols = [...new Set(students.map((s) => s.seat[0]))].sort();
    const rows = Math.max(...students.map((s) => Number(s.seat.slice(1))));
    const bySeat = Object.fromEntries(students.map((s) => [s.seat, s]));
    let cells = "";
    for (let r = 1; r <= rows; r++) {
      for (const c of cols) {
        const st = bySeat[c + r];
        cells += st
          ? `<div class="seat" data-seat="${esc(st.seat)}" title="${esc(st.seat)} ${esc(st.name)}">
               <span class="seat__name">${esc(st.name)}</span><span class="seat__no">${esc(st.seat)}</span>
               <span class="seat__exam">${esc(st.examNo)}</span>
             </div>`
          : `<div class="seat seat--none"></div>`;
      }
    }
    el.style.setProperty("--seat-cols", cols.length);
    el.innerHTML = `
      <div class="seat-chart__front">교탁</div>
      <div class="seat-chart__cols">${cols.map((c) => `<span>${esc(c)}</span>`).join("")}</div>
      <div class="seat-chart__grid">${cells}</div>`;
  }

  function bindSeatCharts() {
    document.querySelectorAll("[data-seat-chart]").forEach((el) => {
      const list = studentsInRoom(pageExam());
      // 명단이 없으면 좌석 배치도 자리를 통째로 숨김 (안내 문구 없이, 그 영역만큼 줄어듦)
      const box = el.closest(".seatmap") || el;
      box.hidden = !list.length;
      if (list.length) renderSeatChart(el, list);
    });
  }

  /* "< 시험 목록": 방문했던 이전 화면으로 (같은 사이트에서 왔을 때만, 아니면 href = 시험 목록) */
  function bindBackLinks() {
    document.querySelectorAll("a.back").forEach((a) => {
      a.addEventListener("click", (e) => {
        let fromHere = false;
        try {
          fromHere = !!document.referrer && new URL(document.referrer).origin === location.origin;
        } catch {}
        if (fromHere && history.length > 1) {
          e.preventDefault();
          history.back();
        }
      });
    });
  }

  fit();
  window.addEventListener("resize", fit);
  // 로그인·회원가입처럼 시험 데이터가 필요 없는 페이지
  const needsData = () =>
    document.querySelector(".exam-table, [data-exam-field], [data-exam-form], .roster-table, .sv-table, [data-seat-chart], [data-exam-picker]");

  document.addEventListener("DOMContentLoaded", () => {
    renderSidebar();
    bindLogin();
    bindLogout();
    bindPasswordRule();
    bindTableFiles();
    bindDateFields();
    bindBackLinks();
    fit();

    // dummy 데이터로 화면을 채운 뒤에 드롭다운·토글·펼치기를 연결 (새로 그린 행에도 적용되도록)
    (needsData() ? loadData() : Promise.resolve())
      .catch((err) => console.error("더미 데이터를 불러오지 못했습니다:", err))
      .then(() => {
        if (DATA.exams.length) {
          renderExamList();
          renderExamInfo();
          renderRoster();
          renderSupervisors();
        }
        bindToggles();
        bindExamPicker();
        bindDropdowns();
        bindRoomSelect();
        bindRosterMore();
        bindRefresh();
        bindSupervisors();
        bindRosterFile();
        bindExamForm();
        bindSeatCharts();
        fit();
      });
  });
})();

/**
 * 모든 페이지 공통 보호 스크립트 (<head> 맨 앞에서 불러옴)
 *
 * 주의: 여기 있는 것은 전부 "브라우저 안의 방지책"이라 아는 사람은 우회할 수 있음.
 * HTML·CSS·JS 는 브라우저로 내려가는 순간 볼 수 있으므로, 진짜 보호는 서버(인증·권한·해시)와 비공개 저장소가 해야 함.
 */
(function () {
  /* ---------- 1. 관리자 화면: 로그인하지 않았으면 인증 화면으로 ---------- */
  // [백엔드] 서버 세션 확인으로 교체 (지금은 브라우저 저장값이라 조작 가능)
  const path = location.pathname;
  const isAdminPage = /\/admin\//.test(path) && !/\/admin\/(login|signup|index)(\.html)?$|\/admin\/$/.test(path);
  const guard = () => {
    if (isAdminPage && !sessionStorage.getItem("admin")) location.replace("../auth.html");
  };
  guard();
  window.addEventListener("pageshow", guard); // 로그아웃 뒤 '뒤로 가기'로 돌아오는 경우

  /* ---------- 2. 복사·붙여넣기·이미지 저장·개발자 도구 단축키 막기 ---------- */
  const style = document.createElement("style");
  style.textContent = `
    body { -webkit-user-select: none; user-select: none; -webkit-touch-callout: none; }
    input, textarea { -webkit-user-select: text; user-select: text; }
    img, video, svg { -webkit-user-drag: none; }
    @media print { body { display: none !important; } }
  `;
  document.head.appendChild(style);

  const block = (e) => e.preventDefault();
  ["contextmenu", "dragstart", "drop", "copy", "cut", "paste"].forEach((type) =>
    document.addEventListener(type, block, true)
  );

  document.addEventListener(
    "keydown",
    (e) => {
      const mod = e.ctrlKey || e.metaKey;
      const devTools = e.key === "F12" || (mod && (e.shiftKey || e.altKey) && ["KeyI", "KeyJ", "KeyC", "KeyU"].includes(e.code));
      const save = mod && ["KeyS", "KeyU", "KeyP"].includes(e.code); // 저장 · 소스 보기 · 인쇄
      if (devTools || save) e.preventDefault();
    },
    true
  );

  /* ---------- 3. 로그인 시도 제한: 5번 틀리면 1분 잠금 ---------- */
  // [백엔드] 서버에서도 반드시 제한할 것 (여기 값은 브라우저에서 지울 수 있음)
  const MAX_FAILS = 5;
  const LOCK_MS = 60 * 1000;
  const read = (name) => JSON.parse(localStorage.getItem("yh:limit:" + name) || "null") || { fails: 0, until: 0 };
  const write = (name, v) => localStorage.setItem("yh:limit:" + name, JSON.stringify(v));
  window.YH_LIMIT = {
    // 남은 잠금 시간(초). 0 이면 시도 가능
    wait: (name) => Math.max(0, Math.ceil((read(name).until - Date.now()) / 1000)),
    fail(name) {
      const v = read(name);
      v.fails += 1;
      if (v.fails >= MAX_FAILS) {
        v.fails = 0;
        v.until = Date.now() + LOCK_MS;
      }
      write(name, v);
    },
    ok: (name) => localStorage.removeItem("yh:limit:" + name),
  };

  /* ---------- 4. 비밀번호는 평문 대신 해시(PBKDF2-SHA256, salt 별도)로 저장·비교 ---------- */
  // 저장 형식: pbkdf2$반복횟수$salt(base64)$hash(base64)
  // [백엔드] 비밀번호 확인·저장은 서버에서 bcrypt/argon2 로
  const ITER = 210000;
  const b64 = (buf) => btoa(String.fromCharCode(...new Uint8Array(buf)));
  const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  async function derive(password, salt, iter) {
    const key = await crypto.subtle.importKey("raw", new TextEncoder().encode(password), "PBKDF2", false, ["deriveBits"]);
    return b64(await crypto.subtle.deriveBits({ name: "PBKDF2", hash: "SHA-256", salt, iterations: iter }, key, 256));
  }
  window.YH_PW = {
    async hash(password) {
      const salt = crypto.getRandomValues(new Uint8Array(16));
      return `pbkdf2$${ITER}$${b64(salt)}$${await derive(password, salt, ITER)}`;
    },
    async verify(password, stored) {
      const [kind, iter, salt, hash] = String(stored).split("$");
      if (kind !== "pbkdf2") return password === stored; // 해시 적용 전에 이 브라우저에 저장된 값
      return (await derive(password, unb64(salt), Number(iter))) === hash;
    },
  };
})();

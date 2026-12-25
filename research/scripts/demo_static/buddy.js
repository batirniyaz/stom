/* Мини-аватар Actis: сидит справа снизу и следит глазами за курсором.
 *
 * РИСУЕТСЯ ПО СОБЫТИЮ, А НЕ ПО КАДРАМ. Пока мышь стоит, работы нет вовсе:
 * постоянный цикл requestAnimationFrame на каждом экране уже один раз
 * грузил машину врача. Живость даёт редкий таймер: моргнуть и глянуть в
 * сторону раз в несколько секунд.
 *
 * Клики проходят сквозь него: под ним бывает кнопка строки. На разборе КЛКТ
 * он, наоборот, нажимается и открывает вкладку Actis.
 *
 * ОТВЕЧАТЬ САМ ОН ПОКА НЕ УМЕЕТ. Модель подключается через
 * `actinaBuddy.onClick(fn)`: появится обработчик, появится и нажатие.
 */
(function () {
  if (window.actinaBuddy) return;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  let el, eyes, head, lids, handler = null, frame = 0, timer = 0, last = 0;

  const CSS = `
    .buddy { position: fixed; right: 18px; bottom: 18px; z-index: 30; width: 64px; height: 64px;
      padding: 0; border: 0; border-radius: 50%; background: none; pointer-events: none;
      filter: drop-shadow(0 4px 12px rgba(0,0,0,.28)); }
    .buddy.on { pointer-events: auto; cursor: pointer; }
    .buddy.on:hover { transform: scale(1.06); }
    .buddy.on:focus-visible { outline: 2px solid currentColor; outline-offset: 3px; }
    .buddy svg { display: block; width: 100%; height: 100%; border-radius: 50%; }
    /* Взгляд прыгает, а не плывёт: так двигаются настоящие глаза. */
    .buddy .eyes { transition: transform .09s ease-out; }
    .buddy .head { transition: transform .28s ease-out; }
    .buddy .lids { transform: scaleY(0); transform-origin: 50px 42px; transition: transform .07s; }
    .buddy .lids.shut { transform: scaleY(1); }
    @media (max-width: 640px) { .buddy { width: 52px; height: 52px; right: 12px; bottom: 12px; } }
    @media print { .buddy { display: none; } }`;

  const SVG = `<svg viewBox="0 0 100 100" aria-hidden="true">
    <defs><linearGradient id="bd-bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#8fd3ff"/><stop offset="1" stop-color="#5a63d8"/></linearGradient></defs>
    <rect width="100" height="100" fill="url(#bd-bg)"/>
    <path d="M10 100Q13 80 38 76L62 76Q87 80 90 100Z" fill="#fff"/>
    <path d="M41 75L50 89L59 75Z" fill="#e6b48c"/>
    <g class="head">
      <rect x="43" y="60" width="14" height="18" rx="6" fill="#dba67d"/>
      <ellipse cx="26.5" cy="46" rx="4" ry="6" fill="#e6b48c"/><ellipse cx="73.5" cy="46" rx="4" ry="6" fill="#e6b48c"/>
      <ellipse cx="50" cy="44" rx="23.5" ry="25" fill="#f0c49e"/>
      <path d="M25 42Q23 14 50 13Q77 14 75 42Q71 27 56 26Q36 27 25 42Z" fill="#2c1e17"/>
      <ellipse cx="40" cy="43" rx="7.6" ry="8.2" fill="#fff"/><ellipse cx="60" cy="43" rx="7.6" ry="8.2" fill="#fff"/>
      <g class="eyes"><circle cx="40" cy="43" r="4.2" fill="#1a1210"/><circle cx="60" cy="43" r="4.2" fill="#1a1210"/>
        <circle cx="41.5" cy="41.4" r="1.3" fill="#fff"/><circle cx="61.5" cy="41.4" r="1.3" fill="#fff"/></g>
      <g class="lids" fill="#f0c49e"><ellipse cx="40" cy="43" rx="8.2" ry="8.8"/><ellipse cx="60" cy="43" rx="8.2" ry="8.8"/></g>
      <path d="M33 32Q40 28.5 46 31.5M54 31.5Q60 28.5 67 32" stroke="#2c1e17" stroke-width="2" fill="none" stroke-linecap="round"/>
      <path d="M43 58Q50 63.5 57 58" stroke="#9a4a44" stroke-width="2.2" fill="none" stroke-linecap="round"/>
    </g></svg>`;

  function gaze(dx, dy) {                       // -1..1 по каждой оси
    eyes.style.transform = `translate(${(dx * 3.2).toFixed(2)}px, ${(dy * 3.6).toFixed(2)}px)`;
    head.style.transform = `translate(${(dx * 1.8).toFixed(2)}px, ${(dy * 1.5).toFixed(2)}px)`;
  }

  /* На экранах с колонкой справа аватар встаёт левее неё: иначе он закрыл
     бы строку ввода или находку. На телефоне колонка идёт под сценой. */
  function place() {
    let off = 0;
    for (const a of document.querySelectorAll("#cbct-col, aside.side, main > aside, body > aside")) {
      const r = a.getBoundingClientRect();
      if (r.width && r.width < innerWidth * .6 && r.right > innerWidth - 30 && r.left > innerWidth * .3)
        off = Math.max(off, innerWidth - r.left);
    }
    el.style.right = off ? off + 14 + "px" : "";
    const chat = document.body.classList.contains("case-mode")
      && document.querySelector('[data-pane="chat"]');
    // На телефоне открытый чат держит внизу строку ввода — поднимаемся над ней.
    const chart = document.getElementById("tooth-chart");
    // Открыта панель сцены — снимок уже, и аватар лёг бы на зубную формулу.
    const over = chart && chart.offsetWidth && document.querySelector(".cmain.sc-open");
    el.style.bottom = over && innerWidth > 900 ? chart.offsetHeight + 28 + "px"
      : !off && chat && chat.classList.contains("on") ? "92px" : "";
    el.classList.toggle("on", !!(handler || chat));
    el.tabIndex = handler || chat ? 0 : -1;
  }

  function look(e) {
    last = Date.now();
    if (frame) return;
    const x = e.clientX, y = e.clientY;
    frame = requestAnimationFrame(() => {
      frame = 0;
      const r = el.getBoundingClientRect();
      const dx = x - (r.left + r.width / 2), dy = y - (r.top + r.height * .43);
      const d = Math.hypot(dx, dy) || 1, k = Math.min(1, d / 90);
      gaze(dx / d * k, dy / d * k);
    });
  }

  function idle() {
    timer = setTimeout(() => {
      lids.classList.add("shut");
      setTimeout(() => lids.classList.remove("shut"), 110);
      if (Date.now() - last > 5000) gaze(Math.random() * 1.6 - .8, Math.random() - .5);
      place();                                  // колонка могла открыться
      idle();
    }, 2600 + Math.random() * 3200);
  }
  function run() {
    clearTimeout(timer);
    if (!document.hidden && !calm.matches) idle();
  }

  function mount() {
    const st = document.createElement("style");
    st.textContent = CSS;
    document.head.append(st);
    el = document.createElement("button");
    el.type = "button";
    el.className = "buddy";
    el.setAttribute("aria-label", "Actis");
    el.innerHTML = SVG;
    document.body.append(el);
    eyes = el.querySelector(".eyes"); head = el.querySelector(".head"); lids = el.querySelector(".lids");
    el.onclick = () => {
      if (handler) handler(); else document.querySelector('[data-pane="chat"]')?.click();
      place();
    };
    addEventListener("pointermove", look, { passive: true });
    addEventListener("pointerdown", look, { passive: true });
    addEventListener("resize", place);
    document.addEventListener("visibilitychange", run);
    place(); setTimeout(place, 1200); run();
  }

  window.actinaBuddy = { onClick(fn) { handler = fn; if (el) place(); } };
  if (document.body && document.readyState !== "loading") mount();
  else addEventListener("DOMContentLoaded", mount);
})();

/* Живой фон: волна из точек, которая отвечает на курсор.
 *
 * Точки у курсора расступаются, растут и светлеют, а каждое движение
 * пускает по полю круг. Нажатие пускает круг сильнее.
 *
 * ДЕШЕВИЗНА ЗДЕСЬ ВАЖНЕЕ КРАСОТЫ. Обычный 2D-холст, плотность пикселей 1,
 * без размытий и WebGL. Полная частота кадров — только пока мышь движется и
 * круги не затихли. В покое 20 кадров в секунду, а в тихом режиме (главная)
 * ноль. Вкладка скрыта, холст убран или две минуты никто не трогал мышь —
 * рисование останавливается. При отключённой в системе анимации рисунок
 * неподвижен. */
(function () {
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const STEP = 50, SLEEP = 120000;
  const NEAR = 170;                    // радиус отклика вокруг курсора, px
  const LIFE = 1100, REACH = 340;      // круг: сколько живёт и докуда доходит
  let cv, cx, quiet = false, color = "#fff", timer = 0, raf = 0, t = 0, prev = 0, touched = Date.now();
  let to = null, at = null, power = 0, aim = 0, rings = [], mark = null;

  const paint = () => {
    color = getComputedStyle(document.documentElement).getPropertyValue("--text").trim() || "#fff";
  };

  function draw(now) {
    const w = cv.width, h = cv.height, ROWS = 26, gap = Math.max(20, w / 44), dim = quiet ? .5 : 1;
    cx.clearRect(0, 0, w, h);
    cx.fillStyle = color;
    const live = rings.map(r => {
      const age = (now - r.at) / LIFE;
      return { x: r.x, y: r.y, d: REACH * (1 - (1 - age) * (1 - age)), k: r.k * (1 - age) };
    });
    for (let i = 0; i < ROWS; i++) {
      const u = i / (ROWS - 1), k = .55 + u * 1.15, half = Math.ceil(w / 2 / gap / k);
      for (let x = -half; x <= half; x++) {
        const wave = Math.sin(x * .3 + t) + Math.sin(i * .5 - t * .8) + Math.sin((x + i) * .2 + t * .5);
        let px = w / 2 + x * gap * k, py = h * (.12 + .92 * Math.pow(u, 1.35)) - wave * (5 + u * 15);
        const lift = (wave + 3) / 6;                      // гребень ярче и крупнее
        let glow = 0, ox = 0, oy = 0;
        if (power > .01) {
          const dx = px - at.x, dy = py - at.y, d = Math.sqrt(dx * dx + dy * dy);
          if (d < NEAR) {
            const f = (1 - d / NEAR) * (1 - d / NEAR) * power;
            glow += f * 1.5; ox += dx / (d || 1) * f * 46; oy += dy / (d || 1) * f * 46;
          }
        }
        for (const r of live) {
          const dx = px - r.x, dy = py - r.y, d = Math.sqrt(dx * dx + dy * dy), off = Math.abs(d - r.d);
          if (off < 46) {
            const f = (1 - off / 46) * r.k;
            glow += f * .55; ox += dx / (d || 1) * f * 12; oy += dy / (d || 1) * f * 12;
          }
        }
        px += ox; py += oy;
        cx.globalAlpha = Math.min(1, (.12 + u * .3) * (.25 + lift * 1.3) * dim + glow * .8);
        const s = 1 + u * 1.6 + lift * 1.4 * dim + Math.min(glow, 1.4) * 2.6;
        // Мелкая точка и квадратом выглядит точкой, крупная — уже нет.
        if (s < 2.8) cx.fillRect(px - s / 2, py - s / 2, s, s);
        else { cx.beginPath(); cx.arc(px, py, s / 2, 0, 6.3); cx.fill(); }
      }
    }
  }

  function frame(now) {
    raf = timer = 0;
    if (!cv || document.hidden) return;
    const dt = Math.min(60, now - prev || 16); prev = now;
    t += dt * .0007;
    rings = rings.filter(r => now - r.at < LIFE);
    let moving = rings.length > 0;
    if (at) {
      const e = 1 - Math.exp(-dt / 70);                   // курсор догоняем плавно
      at.x += (to.x - at.x) * e; at.y += (to.y - at.y) * e; power += (aim - power) * e;
      moving = moving || Math.abs(to.x - at.x) + Math.abs(to.y - at.y) > .5 || Math.abs(aim - power) > .02;
    }
    draw(now);
    if (moving) raf = requestAnimationFrame(frame);
    else if (!quiet && Date.now() - touched < SLEEP)
      timer = setTimeout(() => { timer = 0; raf = requestAnimationFrame(frame); }, STEP);
  }

  function wake() {
    touched = Date.now();
    if (!cv || raf || calm.matches || document.hidden) return;
    clearTimeout(timer); timer = 0;
    raf = requestAnimationFrame(frame);
  }

  function ring(p, k) {
    rings.push({ ...p, k, at: performance.now() });
    if (rings.length > 7) rings.shift();
  }

  function move(e) {
    if (!cv) return;
    to = { x: e.clientX, y: e.clientY }; aim = 1;
    if (!at) at = { ...to };
    if (!mark) mark = to;
    if (Math.hypot(to.x - mark.x, to.y - mark.y) > 90) { ring(to, quiet ? .3 : .5); mark = to; }
    wake();
  }

  addEventListener("pointermove", move, { passive: true });
  addEventListener("pointerdown", e => { if (cv) { move(e); ring(to, 1.3); } }, { passive: true });
  // Палец убрали или мышь ушла из окна — поле затягивается.
  const leave = () => { aim = 0; wake(); };
  addEventListener("pointerup", e => { if (e.pointerType !== "mouse") leave(); });
  addEventListener("pointercancel", leave);
  document.documentElement.addEventListener("pointerleave", leave);
  document.addEventListener("visibilitychange", wake);
  document.addEventListener("themechange", () => { if (cv) { paint(); draw(performance.now()); } });
  function size() {
    if (!cv) return;
    cv.width = innerWidth; cv.height = innerHeight; draw(performance.now());
  }
  addEventListener("resize", size);

  window.actinaBackdrop = {
    /* host — куда положить холст, quiet — бледнее и без движения в покое. */
    show(on, opts = {}) {
      if (on && !cv) {
        quiet = !!opts.quiet;
        cv = document.createElement("canvas");
        cv.setAttribute("aria-hidden", "true");
        cv.style.cssText = "position:fixed;inset:0;pointer-events:none;z-index:" + (opts.host ? 0 : -1);
        (opts.host || document.body).prepend(cv);
        cx = cv.getContext("2d");
        paint(); size(); wake();
      } else if (!on && cv) {
        clearTimeout(timer); cancelAnimationFrame(raf); timer = raf = 0;
        rings = []; at = null; power = 0; cv.remove(); cv = null;
      }
    },
  };
})();

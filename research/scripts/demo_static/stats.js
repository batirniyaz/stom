/* Рабочий стол страницами вправо: блоки (слот), дальше графики.
 *
 * ВСЁ СЧИТАЕТСЯ ИЗ ТЕХ ЖЕ ЗАПИСЕЙ, что в календаре и карточках: своих чисел
 * здесь нет. Общего списка приёмов у сервера нет, он собирается обходом
 * карточек (desk.html, fill), и до ответа здесь пустые карточки.
 *
 * Анимация одноразовая и целиком на CSS: карточка въехала в экран — график
 * вырос и замер. Постоянного цикла нет, процессор свободен.
 *
 * Оттенки одного цвета, а не радуга: в продукте цвет означает уровень
 * находки. Поэтому у каждого столбца рядом стоит число, а у долей —
 * подпись: различать их по оттенку не требуется. */
(function () {
  const { computed, reactive, ref, onMounted, onBeforeUnmount, watch, nextTick } = Vue;
  const DAY = 86400000;
  const TONES = [100, 62, 38, 20];
  const day0 = d => { d = new Date(d); return new Date(d.getFullYear(), d.getMonth(), d.getDate()); };
  const add = (d, n) => new Date(d.getFullYear(), d.getMonth(), d.getDate() + n);
  const monday = d => add(day0(d), -((new Date(d).getDay() + 6) % 7));
  const same = (a, b) => +day0(a) === +day0(b);
  const count = (rows, of) => {
    const m = new Map();
    for (const r of rows) {
      // Регистр при счёте не важен, а показываем как написал врач: «КЛКТ».
      const name = String(of(r) || "").trim(), k = name.toLowerCase();
      if (k) m.set(k, { name: m.has(k) ? m.get(k).name : name, n: (m.has(k) ? m.get(k).n : 0) + 1 });
    }
    return [...m.values()].sort((a, b) => b.n - a.n || a.name.localeCompare(b.name));
  };
  const capital = s => s.charAt(0).toUpperCase() + s.slice(1);

  /* Число, которое набегает до своего значения. */
  const Num = {
    props: { v: Number, on: Boolean },
    setup(p) {
      const shown = ref(0);
      let raf = 0;
      const run = () => {
        cancelAnimationFrame(raf);
        if (!p.on) return;
        if (document.hidden || matchMedia("(prefers-reduced-motion: reduce)").matches) { shown.value = p.v; return; }
        const from = shown.value, t0 = performance.now();
        const step = now => {
          const k = Math.min(1, (now - t0) / 900);
          shown.value = from + (p.v - from) * (1 - Math.pow(1 - k, 3));
          if (k < 1) raf = requestAnimationFrame(step);
        };
        raf = requestAnimationFrame(step);
      };
      watch(() => [p.v, p.on], run, { immediate: true });
      onBeforeUnmount(() => cancelAnimationFrame(raf));
      return { text: computed(() => String(Math.round(shown.value * 10) / 10 % 1 && p.v % 1
        ? shown.value.toFixed(1) : Math.round(shown.value)).replace(".", ",")) };
    },
    template: "<span>{{ text }}</span>",
  };

  /* Приёмы за последние 7 дней на каждый день периода. */
  function roll(appts, span, today) {
    const by = new Map(), pts = [];
    for (const r of appts) { const k = +day0(r.at); by.set(k, (by.get(k) || 0) + 1); }
    if (!by.size) return pts;
    const first = new Date(Math.min(...by.keys())), last = new Date(Math.max(...by.keys()));
    const reach = { week: 7, month: 30 }[span] || 60;
    for (let i = -reach; i <= reach; i++) {
      const d = add(today, i);
      // Неполное окно по краям базы выглядело бы как рост с нуля и обвал.
      if (add(d, -6) < first || (d > last && i > 0)) continue;
      let n = 0;
      for (let k = 0; k < 7; k++) n += by.get(+add(d, -k)) || 0;
      pts.push({ d, n, now: i === 0, ahead: i > 0 });
    }
    return pts;
  }

  const Stock = {
    props: ["appts", "span", "phone", "t", "fmt"],
    setup(p) {
      const today = day0(new Date());
      /* ---- главный график, как на бирже ----
         Точка — сколько приёмов за последние 7 дней, а не за один день: в
         воскресенье клиника закрыта, и дневная линия билась бы в ноль каждую
         неделю. После сегодняшнего дня идут уже сделанные записи, пунктиром. */
      const pick = ref(null);
      const stock = computed(() => {
        const pts = roll(p.appts, p.span, today);
        const cur = pts.findIndex(x => x.now);
        if (pts.length < 2 || cur < 0) return null;
        const lo = Math.min(...pts.map(x => x.n)), hi = Math.max(...pts.map(x => x.n));
        const gap = Math.max(1, Math.ceil((hi - lo) / 3)), a = Math.floor(lo / gap) * gap - (lo % gap ? 0 : gap);
        const b = Math.ceil((hi + 1) / gap) * gap, y = n => 100 - (n - a) / (b - a) * 100;
        const xy = pts.map((x, i) => ({ ...x, x: i / (pts.length - 1) * 100, y: y(x.n) }));
        const path = l => l.map((x, i) => (i ? "L" : "M") + x.x + " " + x.y).join("");
        const ticks = [];
        for (let n = a + gap; n <= b; n += gap) ticks.push({ n, y: y(n) });
        const past = xy.slice(0, cur + 1), every = Math.ceil(pts.length / (p.phone ? 3 : 5));
        return { pts: xy, cur, past: path(past), ahead: path(xy.slice(cur)), hasAhead: cur < xy.length - 1,
          fill: path(past) + `L${xy[cur].x} 100L0 100Z`, ticks,
          dates: xy.filter((x, i) => i % every === 0 && x.x < 92) };
      });
      const shown = computed(() => {
        const s = stock.value, i = pick.value ?? s.cur, x = s.pts[i] || s.pts[s.cur], from = s.pts[0].n;
        return { ...x, diff: x.n - from, pct: from ? Math.abs((x.n - from) / from * 100).toFixed(1).replace(".", ",") : null };
      });
      function trace(e) {
        const r = e.currentTarget.getBoundingClientRect(), n = stock.value.pts.length - 1;
        pick.value = Math.max(0, Math.min(n, Math.round((e.clientX - r.left) / r.width * n)));
      }
      watch(() => p.span, () => { pick.value = null; });
      return { stock, shown, pick, trace, dm: d => p.fmt(d, { day: "numeric", month: "long" }) };
    },
    template: `
    <article class="st stock">
      <template v-if="stock">
      <div class="sk-h"><h3>{{ t("Приёмы за 7 дней") }}</h3>
        <b>{{ shown.n }}</b>
        <em v-if="shown.pct !== null" :class="{ up: shown.diff > 0, down: shown.diff < 0 }"
          >{{ shown.diff > 0 ? "▲" : shown.diff < 0 ? "▼" : "" }} {{ shown.pct }}%</em>
        <small>{{ shown.now ? t("Сегодня") : dm(shown.d) }}</small></div>
      <div class="sk" :class="stock.pts[stock.cur].n < stock.pts[0].n ? 'down' : 'up'" role="img"
           :aria-label="t('Приёмы за 7 дней') + ': ' + stock.pts[stock.cur].n">
        <div class="sk-p" @pointermove="trace" @pointerdown="trace" @pointerleave="pick = null">
          <u v-for="k in stock.ticks" :key="k.n" :style="{ top: k.y + '%' }"><small>{{ k.n }}</small></u>
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" :key="span">
            <defs><linearGradient id="sk-g" x1="0" y1="0" x2="0" y2="1"><stop class="g1" offset="0"/><stop class="g2" offset="1"/></linearGradient></defs>
            <path class="sk-f" :d="stock.fill" fill="url(#sk-g)"/><path class="sk-a" :d="stock.ahead"/><path class="sk-l" :d="stock.past"/></svg>
          <s v-if="pick !== null" :style="{ left: shown.x + '%' }"></s>
          <i :class="{ ahead: shown.ahead }" :style="{ left: shown.x + '%', top: shown.y + '%' }"></i></div>
        <div class="sk-x"><small v-for="x in stock.dates" :key="+x.d" :style="{ left: x.x + '%' }">{{ fmt(x.d, { day: "numeric", month: "short" }) }}</small></div>
      </div>
      <p class="sk-n" v-if="stock.hasAhead"><i></i>{{ t("уже записаны") }}</p>
      </template>
      <template v-else><h3>{{ t("Приёмы за 7 дней") }}</h3><p class="st-0">{{ t("Пока пусто") }}</p></template>
    </article>`,
  };

  window.actinaCharts = { Num, Stock, roll, count, capital, day0, add, monday, same, DAY };
  window.actinaStats = {
    components: { Num, Stock },
    props: ["appts", "studies", "full", "t", "fmt", "kinds"],
    setup(p) {
      const { t, fmt } = p;
      const root = ref(null), span = ref("month"), seen = reactive({}), tip = ref(null);
      const today = day0(new Date());

      /* ---- период: неделя или месяц ---- */
      const range = computed(() => {
        if (span.value === "week") { const a = monday(today); return { a, b: add(a, 7), pa: add(a, -7) }; }
        const y = today.getFullYear(), m = today.getMonth();
        return { a: new Date(y, m, 1), b: new Date(y, m + 1, 1), pa: new Date(y, m - 1, 1) };
      });
      const between = (a, b) => p.appts.filter(x => { const d = new Date(x.at); return d >= a && d < b; });
      const rows = computed(() => between(range.value.a, range.value.b));

      const days = computed(() => {
        const out = [], { a, b } = range.value;
        for (let d = a; d < b; d = add(d, 1)) out.push({ d, n: 0 });
        for (const r of rows.value) out[Math.round((day0(r.at) - a) / DAY)].n++;
        const max = Math.max(1, ...out.map(x => x.n));
        return out.map(x => ({ ...x, h: x.n / max * 88, now: same(x.d, today),
          label: span.value === "week" ? fmt(x.d, { weekday: "short" }) : x.d.getDate() }));
      });
      const kpi = computed(() => {
        const n = rows.value.length, work = days.value.filter(x => x.n).length;
        const prev = between(range.value.pa, range.value.a).length;
        return [
          { k: "Приёмов", v: n, d: prev ? n - prev : null },
          { k: "Сегодня", v: rows.value.filter(r => same(r.at, today)).length },
          { k: "В среднем за день", v: work ? Math.round(n / work * 10) / 10 : 0 },
          { k: "Пациентов записано", v: new Set(rows.value.map(r => r.p.id)).size },
        ];
      });

      const bars = (list, top) => {
        const head = list.slice(0, top), rest = list.slice(top).reduce((s, x) => s + x.n, 0);
        const max = Math.max(1, ...head.map(x => x.n));
        // «Другое» — сумма многих причин: своей полосой она сплющила бы остальные.
        if (rest) head.push({ name: "Другое", n: rest, rest: true });
        return head.map(x => ({ ...x, name: capital(t(x.name)), w: x.n / max * 100 }));
      };
      const reasons = computed(() => bars(count(rows.value, r => r.reason), 6));
      /* ---- доли ---- */
      const ring = computed(() => {
        const list = count(p.studies, s => s.kind), all = list.reduce((s, x) => s + x.n, 0) || 1;
        let from = 0;
        return list.slice(0, 4).map((x, i) => {
          const len = x.n / all * 100, one = { ...x, name: t(p.kinds[x.name] || x.name), tone: TONES[i],
            len: Math.max(.5, len - (list.length > 1 ? 1.2 : 0)), from };
          from += len;
          return one;
        });
      });
      /* ---- страницы: свайп, тачпад, стрелки, точки, колесо ---- */
      const deck = ref(null), page = ref(0);
      /* На телефоне каждый график — своя страница, иначе две карточки не влезают по высоте. */
      const small = matchMedia("(max-width: 639px)"), phone = ref(small.matches);
      const PAGES = computed(() => phone.value ? 5 : 4);
      const onSize = () => { phone.value = small.matches; nextTick(() => { if (deck.value) onScroll(); }); };
      const step = () => deck.value.clientWidth + parseFloat(getComputedStyle(deck.value).columnGap || 0);
      const onScroll = () => { page.value = Math.min(PAGES.value - 1, Math.round(deck.value.scrollLeft / step())); tip.value = null; };
      function to(i) {
        i = Math.max(0, Math.min(PAGES.value - 1, i));
        deck.value.scrollTo({ left: i * step(),
          behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
      }
      const key = e => {
        if (e.metaKey || e.ctrlKey || e.altKey || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
        if (e.key === "ArrowRight") { e.preventDefault(); to(page.value + 1); }
        if (e.key === "ArrowLeft") { e.preventDefault(); to(page.value - 1); }
      };
      /* У обычной мыши вбок колеса нет. Пока странице некуда ехать вниз,
         колесо листает страницы; щелчок — одна страница. */
      let locked = 0;
      const wheel = e => {
        if (e.ctrlKey || Math.abs(e.deltaY) <= Math.abs(e.deltaX) || Math.abs(e.deltaY) < 12) return;
        if (document.documentElement.scrollHeight > innerHeight + 4) return;
        e.preventDefault();
        if (e.timeStamp - locked > 120) to(page.value + Math.sign(e.deltaY));
        locked = e.timeStamp;                       // инерция тачпада — один жест
      };
      onMounted(() => { addEventListener("keydown", key); small.addEventListener("change", onSize); deck.value.addEventListener("wheel", wheel, { passive: false }); });
      onBeforeUnmount(() => { removeEventListener("keydown", key); small.removeEventListener("change", onSize); });

      /* ---- появление ---- */
      let io;
      const watchCards = () => root.value && root.value.querySelectorAll("[data-card]").forEach(c => io.observe(c));
      onMounted(() => {
        io = new IntersectionObserver(es => es.forEach(e => {
          if (e.isIntersecting) { seen[e.target.dataset.card] = true; io.unobserve(e.target); }
        }), { threshold: .2 });
        if (p.full) nextTick(watchCards);
      });
      watch(() => p.full, v => v && nextTick(watchCards));
      onBeforeUnmount(() => { io.disconnect(); });

      /* ---- подсказка под курсором и пальцем ---- */
      function over(e) {
        const el = e.target.closest("[data-tip]");
        if (!el) { tip.value = null; return; }
        const r = el.getBoundingClientRect();
        tip.value = { text: el.dataset.tip, x: Math.min(innerWidth - 90, Math.max(90, r.left + r.width / 2)), y: r.top - 8 };
      }
      const dm = d => fmt(d, { day: "numeric", month: "long" });
      const say = list => list.map(x => `${x.name || x.label}: ${x.n}`).join(", ");
      return { deck, page, phone, PAGES, to, onScroll, root, span, seen, tip, over, kpi, days, reasons, ring, dm, say,
               visits: n => `${t("приёмов")}: ${n}`, all: computed(() => p.studies.length) };
    },
    template: `
<section class="stats" ref="root" @pointerover="over" @pointerleave="tip = null">
  <div class="st-h">
    <slot name="day" v-if="page === 0"></slot>
    <template v-else><h2>{{ t("Статистика") }}</h2>
      <div class="st-seg" role="group" v-if="page < 4">
        <button v-for="s in [['week', 'Неделя'], ['month', 'Месяц']]" :key="s[0]" type="button"
                :aria-pressed="span === s[0]" @click="span = s[0]; tip = null">{{ t(s[1]) }}</button></div></template>
    <div class="st-nav">
      <button v-for="n in [-1, 1]" :key="n" class="icon-btn" type="button" @click="to(page + n)"
              :disabled="n < 0 ? !page : page === PAGES - 1" :aria-label="t(n < 0 ? 'Назад' : 'Дальше')">
        <svg width="22" height="22" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"
          ><path :d="n < 0 ? 'M12 4l-6 6 6 6' : 'M8 4l6 6-6 6'"/></svg></button></div></div>

  <div class="deck" ref="deck" @scroll.passive="onScroll">
  <div class="slide" :inert="page !== 0"><slot></slot></div>
  <template v-if="full">
  <div class="slide">
    <stock data-card="stock" :class="{ in: seen.stock }" :appts="appts" :span="span" :phone="phone" :t="t" :fmt="fmt"></stock>

  </div><div class="slide s1">
    <div class="st-kpi" data-card="kpi" :class="{ in: seen.kpi }">
      <div v-for="(x, i) in kpi" :key="x.k" :style="{ '--i': i }">
        <b><num :v="x.v" :on="!!seen.kpi"></num><i v-if="x.d">{{ x.d > 0 ? "+" : "−" }}{{ Math.abs(x.d) }}</i></b>
        <span>{{ t(x.k) }}</span></div></div>

    <article class="st" data-card="days" :class="{ in: seen.days }">
      <h3>{{ t("Приёмы по дням") }}</h3>
      <div class="cols" :class="span" role="img" :aria-label="say(days)">
        <div v-for="(d, i) in days" :key="span + i" :class="{ now: d.now }" :style="{ '--i': i }"
             :data-tip="dm(d.d) + ' · ' + visits(d.n)">
          <u><em v-if="d.n && (d.now || span === 'week')">{{ d.n }}</em><i :style="{ height: d.h + '%' }"></i></u><small>{{ d.label }}</small></div></div>
    </article>

  </div><div class="slide s2">
    <article class="st" data-card="why" :class="{ in: seen.why }">
      <h3>{{ t("Причины визита") }}</h3>
      <ul class="hb"><li v-for="(x, i) in reasons" :key="span + x.name" :class="{ rest: x.rest }" :style="{ '--i': i }">
        <span>{{ x.name }}</span><b>{{ x.n }}</b><u v-if="!x.rest"><i :style="{ width: x.w + '%' }"></i></u></li></ul>
      <p class="st-0" v-if="!reasons.length">{{ t("Пока пусто") }}</p>
    </article>

    <article class="st" data-card="ring" :class="{ in: seen.ring }">
      <h3>{{ t("Снимки") }}</h3>
      <div class="ringbox"><div class="ring" role="img" :aria-label="say(ring)">
        <svg viewBox="0 0 120 120" aria-hidden="true"><circle v-for="(x, i) in ring" :key="x.name" cx="60" cy="60" r="50" pathLength="100"
          :style="{ '--len': x.len, '--from': -x.from, '--tone': x.tone + '%', '--i': i }" :data-tip="x.name + ' · ' + x.n"/></svg>
        <b><num :v="all" :on="!!seen.ring"></num></b></div>
        <ul class="lg"><li v-for="x in ring" :key="x.name"><i :style="{ '--tone': x.tone + '%' }"></i>{{ x.name }}<b>{{ x.n }}</b></li></ul></div>
    </article>

  </div>
  </template>
  <template v-else><div class="slide st-wait" v-for="n in PAGES - 1" :key="n" aria-hidden="true"></div></template>
  </div>
  <div class="dots"><button v-for="n in PAGES" :key="n" type="button" @click="to(n - 1)"
    :aria-current="page === n - 1" :aria-label="n + ' / ' + PAGES"></button></div>
  <div class="st-tip" v-if="tip" :style="{ left: tip.x + 'px', top: tip.y + 'px' }">{{ tip.text }}</div>
</section>`,
  };
})();

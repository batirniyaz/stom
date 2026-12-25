/* База зубов: история каждого зуба по датам.
 *
 * Отдельной таблицы зубов на сервере нет. История СОБИРАЕТСЯ из того, что в
 * карточке уже есть, и каждая строка помнит, откуда она:
 *   — «Зуб: …»     — запись врача из этого экрана (patient-note.js);
 *   — «Диагноз: …» — если у диагноза указаны зубы;
 *   — «Заметка: …» — предложения, где назван номер зуба;
 *   — КЛКТ         — критичные и важные находки, кроме отклонённых врачом.
 *
 * Состояние зуба на дату — последняя запись с состоянием не позже этой даты.
 * Находка КЛКТ состояние НЕ меняет: решает врач, программа только измеряет.
 * Зуб без записей — «нет записей», а не «здоров»: этого никто не проверял.
 */
(function () {
  /* bad — зубу нужна помощь. Цвет дублируется рисунком внутри зуба. */
  const STATES = [
    { k: "caries", name: "Кариес", bad: true }, { k: "pulp", name: "Воспаление", bad: true },
    { k: "crack", name: "Скол", bad: true }, { k: "watch", name: "Наблюдение" },
    { k: "filled", name: "Пломба" }, { k: "endo", name: "Каналы пролечены" },
    { k: "crown", name: "Коронка" }, { k: "implant", name: "Имплант" },
    { k: "gone", name: "Удалён" }, { k: "impacted", name: "Не прорезался" },
    { k: "ok", name: "Здоров" },
  ];
  const BY = Object.fromEntries(STATES.map(x => [x.k, x])), BY_NAME = Object.fromEntries(STATES.map(x => [x.name, x.k]));
  const FROM_DX = { caries: "caries", wear: "watch", pulp: "pulp", apex: "pulp", gum: "watch", root: "pulp",
    gone: "gone", impacted: "impacted", bite: "watch", crack: "crack" };
  const QUADS = [[18, 17, 16, 15, 14, 13, 12, 11], [21, 22, 23, 24, 25, 26, 27, 28],
    [48, 47, 46, 45, 44, 43, 42, 41], [31, 32, 33, 34, 35, 36, 37, 38]];
  const SHAPE = "M16 12C22 5 28 11 32 11S42 5 48 12C55 19 52 30 49 38C47 46 49 73 43 74C38 75 38 53 32 53S26 75 21 74C15 73 17 46 15 38C12 30 9 19 16 12Z";

  const z = n => String(n).padStart(2, "0");
  const key = d => d.getFullYear() * 1e4 + (d.getMonth() + 1) * 100 + d.getDate();
  const show = k => z(k % 100) + "." + z(Math.floor(k / 100) % 100) + "." + Math.floor(k / 1e4);
  /* «24.12.2026» → 20261224. Несуществующая дата — 0. */
  function day(s) {
    const m = /^(\d{1,2})\.(\d{1,2})\.(\d{4})/.exec(String(s || "").trim());
    if (!m) return 0;
    const d = new Date(+m[3], m[2] - 1, +m[1]);
    return d.getMonth() === m[2] - 1 && d.getDate() === +m[1] ? key(d) : 0;
  }
  const numbers = s => [...new Set((String(s || "").match(/(?<!\d)[1-4][1-8](?!\d)/g) || []).map(Number))];

  /* finds — находки КЛКТ, scanAt — когда сделан снимок. */
  function events(note, finds, scanAt) {
    const n = actinaNote.split(note), out = [];
    for (const r of n.teeth) if (day(r.date)) out.push({ d: day(r.date), n: +r.tooth, st: BY_NAME[r.state] || "", title: r.state, text: r.text, by: r.by, src: "", o: 3, rec: r });
    for (const r of n.dx) {
      const m = /^([A-ZА-Я]\d\d(?:\.\d+)?)\s+(.+)$/.exec(r.name), st = m && FROM_DX[actinaPaper.family(m[1])];
      if (day(r.date)) for (const t of numbers(r.teeth)) out.push({ d: day(r.date), n: t, st: st || "", title: m ? m[2] : r.name, text: r.text, src: "Диагноз", o: 1 });
    }
    for (const r of n.notes) for (const s of r.text.split(/\n+|(?<=[.!?])\s+/)) {
      const m = /зуб[а-я]*\s+(?:мудрости\s+)?([1-4][1-8])(?!\d)/i.exec(s);
      if (!m || !day(r.at)) continue;
      const clean = s.replace(/^(?:Жалобы|Осмотр|Сделано|Дальше):\s*/, "").replace(/^Зуб \d\d:\s*/, "").replace(/\.$/, "");
      out.push({ d: day(r.at), n: +m[1], title: clean[0].toUpperCase() + clean.slice(1), text: "", src: "Заметка", o: 2,
        st: /каналы обработаны/i.test(s) ? "endo" : /поставлена[^.]*пломба/i.test(s) ? "filled" : "" });
    }
    const at = scanAt && key(new Date(scanAt));
    if (at) for (const f of finds || []) {
      if (f.review === "rejected" || f.severity === "info") continue;
      for (const t of f.teeth && f.teeth.length ? f.teeth : f.tooth ? [f.tooth] : [])
        out.push({ d: at, n: +t, st: "", title: f.title || f.text, text: "", src: "КЛКТ", o: 0, lv: f.severity === "alert" ? "k" : "v" });
    }
    return out.sort((a, b) => a.d - b.d || a.o - b.o);
  }
  function stateAt(list, d) {
    const m = {};
    for (const e of list) if (e.st && e.d <= d) m[e.n] = e.st;
    return m;
  }

  const Mini = {
    props: { st: String, up: Boolean },
    setup: () => ({ SHAPE }),
    template: `<svg class="tz" :class="[st, { up }]" viewBox="4 4 56 74" fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <template v-if="st === 'implant'"><path class="cap" d="M16 12C22 5 28 11 32 11S42 5 48 12C54 19 52 28 49 35H15C12 28 10 19 16 12Z"/><path class="mk" d="M32 38V73M23 44H41M24 52H40M26 60H38M28 68H36"/></template>
      <template v-else><path class="b" :d="SHAPE"/>
        <path v-if="st === 'crown'" class="cap" d="M16 12C22 5 28 11 32 11S42 5 48 12C54 19 52 30 49 37H15C12 30 10 19 16 12Z"/>
        <path v-if="st === 'endo'" class="mk" d="M27 26L22 65M37 26L42 65M27 26H37"/>
        <path v-if="st === 'filled'" class="dot" d="M24 15C28 12 36 12 40 15C42 21 38 26 32 25S22 21 24 15Z"/>
        <circle v-if="st === 'caries'" class="dot" cx="38" cy="21" r="7"/>
        <path v-if="st === 'pulp'" class="mk" d="M32 20V34M32 34L22 66M32 34L42 66"/>
        <path v-if="st === 'crack'" class="mk" d="M34 10L28 20L36 26L30 36"/>
        <path v-if="st === 'gone'" class="mk" d="M20 24L44 50M44 24L20 50"/>
        <path v-if="st === 'impacted'" class="mk" d="M10 22H54"/>
        <circle v-if="st === 'watch'" class="mk" cx="32" cy="24" r="7"/></template></svg>`,
  };

  /* Вся челюсть двумя рядами: для списка, без номеров и кнопок. */
  const Line = {
    components: { Mini }, props: { map: Object }, setup: () => ({ QUADS }),
    template: `<span class="tln" aria-hidden="true"><span v-for="(q, i) in QUADS" :key="i"><mini v-for="n in q" :key="n" :st="map[n] || ''" :up="i < 2"></mini></span></span>`,
  };

  const History = {
    components: { Mini },
    /* save(fn) — правка заметки; без неё экран только показывает. */
    props: { note: String, finds: Array, scanAt: String, t: Function, by: String, save: Function },
    setup(p) {
      const { ref, computed, watch, nextTick } = Vue;
      const tooth = ref(+new URLSearchParams(location.search).get("tooth") || 0), at = ref(0), form = ref(null), arm = Vue.shallowRef(null), rail = ref(null);
      const all = computed(() => events(p.note, p.finds, p.scanAt));
      const dates = computed(() => [...new Set(all.value.map(e => e.d))]);
      const now = computed(() => at.value || Infinity);
      const map = computed(() => stateAt(all.value, now.value));
      const seen = computed(() => all.value.filter(e => e.d <= now.value));
      const marks = computed(() => { const m = {}; for (const e of seen.value) if (e.lv) m[e.n] = m[e.n] === "k" ? "k" : e.lv; return m; });
      const fresh = computed(() => new Set(at.value ? all.value.filter(e => e.d === at.value).map(e => e.n) : []));
      const feed = computed(() => seen.value.filter(e => !tooth.value || e.n === tooth.value).reverse());
      const legend = computed(() => STATES.map(s => ({ ...s, n: Object.values(map.value).filter(k => k === s.k).length })).filter(s => s.n));
      const label = n => n + " · " + p.t(map.value[n] ? BY[map.value[n]].name : "Нет записей");
      const end = () => nextTick(() => { if (rail.value) rail.value.scrollLeft = 1e6; });
      watch(dates, end, { immediate: true });
      function pick(n) { tooth.value = tooth.value === n ? 0 : n; form.value = null; }
      function add() { form.value = { state: "", date: show(key(new Date())), text: "", error: "", busy: false }; }
      async function store() {
        const f = form.value, d = day(f.date);
        if (!f.state) { f.error = "Выберите, что с зубом"; return; }
        if (!d || d > key(new Date())) { f.error = "Проверьте дату"; return; }
        f.busy = true; f.error = "";
        const rec = { date: show(d), tooth: String(tooth.value), state: f.state, text: f.text, by: p.by || "" };
        try { await p.save(n => { n.teeth.push(rec); }); form.value = null; at.value = 0; }
        catch (e) { console.warn("история зубов:", e); f.error = "Не сохранилось"; f.busy = false; }
      }
      let timer = 0;
      async function drop(e) {
        clearTimeout(timer);
        if (arm.value !== e.rec) { arm.value = e.rec; timer = setTimeout(() => { arm.value = null; }, 3000); return; }
        arm.value = null;
        const s = JSON.stringify(e.rec);
        try { await p.save(n => { const i = n.teeth.findIndex(x => JSON.stringify(x) === s); if (i >= 0) n.teeth.splice(i, 1); }); }
        catch (x) { console.warn("история зубов:", x); }
      }
      // Состояние — подпись из словаря, остальное — слова врача, их не меняем.
      return { QUADS, STATES, BY, tooth, at, form, arm, rail, dates, map, marks, fresh, feed, legend, label, show, pick, add, store, drop };
    },
    template: `<div class="tb">
      <div class="tb-l">
        <div class="tb-map"><div v-for="(q, i) in QUADS" :key="i"><button v-for="n in q" :key="n" type="button" @click="pick(n)"
          :class="{ on: tooth === n, fresh: fresh.has(n) }" :aria-pressed="String(tooth === n)" :aria-label="label(n)" :title="label(n)">
          <mini :st="map[n] || ''" :up="i < 2"></mini><small>{{ n }}</small><i v-if="marks[n]" :class="marks[n]"></i></button></div></div>
        <ul class="tb-lg" v-if="legend.length"><li v-for="s in legend" :key="s.k"><mini :st="s.k"></mini>{{ t(s.name) }}<b>{{ s.n }}</b></li></ul>
        <div class="tb-rail" ref="rail" v-if="dates.length"><button v-for="d in dates" :key="d" type="button" :aria-pressed="String(at === d)" @click="at = at === d ? 0 : d">{{ show(d) }}</button>
          <button type="button" :aria-pressed="String(!at)" @click="at = 0">{{ t("Сейчас") }}</button></div>
      </div>
      <div class="tb-r">
        <header><h4>{{ tooth ? t("Зуб") + " " + tooth : t("Все зубы") }}<small v-if="tooth">{{ t(map[tooth] ? BY[map[tooth]].name : "Нет записей") }}</small></h4>
          <button class="btn-ghost" type="button" v-if="tooth && save && !form" @click="add">{{ t("Добавить") }}</button>
          <button class="icon-btn" type="button" v-if="tooth" @click="pick(tooth)" :aria-label="t('Все зубы')">✕</button></header>
        <form class="tb-f" v-if="form" @submit.prevent="store">
          <div class="tb-s"><button v-for="s in STATES" :key="s.k" type="button" :aria-pressed="String(form.state === s.name)" @click="form.state = s.name; form.error = ''"><mini :st="s.k"></mini>{{ t(s.name) }}</button></div>
          <div class="tb-i"><input class="field" v-model="form.date" inputmode="decimal" maxlength="10" :aria-label="t('Дата')"><input class="field" v-model="form.text" maxlength="200" :placeholder="t('Комментарий')" :aria-label="t('Комментарий')"></div>
          <p class="err" role="alert" v-if="form.error">{{ t(form.error) }}</p>
          <div class="tb-b"><button class="btn-ghost" type="button" @click="form = null">{{ t("Отмена") }}</button><button class="btn" :disabled="form.busy">{{ t("Сохранить") }}</button></div>
        </form>
        <ol class="tb-e" v-if="feed.length"><li v-for="(e, i) in feed" :key="e.d + '-' + e.n + '-' + i" :class="{ day: at && e.d === at }">
          <time>{{ show(e.d) }}</time>
          <button class="n" type="button" v-if="!tooth" @click="pick(e.n)">{{ e.n }}</button>
          <div><b>{{ t(e.title) }}</b><span v-if="e.text">{{ e.text }}</span><small>{{ [e.src && t(e.src), e.by].filter(Boolean).join(" · ") }}</small></div>
          <button class="pdel" type="button" v-if="e.rec && save" :class="{ armed: arm === e.rec }" @click="drop(e)" :aria-label="t('Удалить')">{{ arm === e.rec ? t("точно?") : "✕" }}</button></li></ol>
        <p class="tb-0" v-else>{{ t("Записей нет") }}</p>
      </div></div>`,
  };

  window.actinaTeeth = { History, Line, events, stateAt, show, STATES };
})();

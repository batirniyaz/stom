/* Графики кабинета главврача. Числа считает chief.html, здесь только рисунок.
 *
 * Правила те же, что в stats.js: оттенки одного цвета, а не радуга; у
 * каждого столбца и доли рядом число; анимация одноразовая. Цвет есть
 * только у уровней находок. */
(function () {
  const { Num, capital } = actinaCharts;
  const TONES = [100, 62, 38, 20, 12];

  /* Полосы: rows [{ name, n }]. Хвост складывается в «Другое». */
  const Bars = {
    props: { rows: Array, top: { type: Number, default: 7 }, t: Function },
    setup: p => ({ list: Vue.computed(() => {
      const head = p.rows.slice(0, p.top), rest = p.rows.slice(p.top).reduce((s, x) => s + x.n, 0);
      const max = Math.max(1, ...head.map(x => x.n)), all = head.map(x => ({ ...x, name: capital(p.t(x.name)), w: x.n / max * 100 }));
      return rest ? [...all, { name: p.t("Другое"), n: rest, rest: true }] : all;
    }) }),
    template: `<ul class="hb" v-if="list.length"><li v-for="(x, i) in list" :key="x.name" :class="{ rest: x.rest }" :style="{ '--i': i }">
      <span>{{ x.name }}</span><b>{{ x.n }}</b><u v-if="!x.rest"><i :style="{ width: x.w + '%', background: x.color }"></i></u></li></ul>
      <p class="st-0" v-else>{{ t("Пока пусто") }}</p>`,
  };

  /* Столбцы: rows [{ label, n, tip, now }]. */
  const Cols = {
    props: { rows: Array, nums: Boolean, dense: Boolean },
    setup: p => ({ list: Vue.computed(() => {
      const max = Math.max(1, ...p.rows.map(x => x.n));
      return p.rows.map(x => ({ ...x, h: x.n / max * 86 }));
    }) }),
    template: `<div class="cols" :class="dense ? 'month' : 'week'" role="img" :aria-label="rows.map(x => x.label + ': ' + x.n).join(', ')">
      <div v-for="(d, i) in list" :key="i" :class="{ now: d.now }" :style="{ '--i': i }" :title="(d.tip || d.label) + ' · ' + d.n">
        <u><em v-if="d.n && (nums || d.now)">{{ d.n }}</em><i :style="{ height: d.h + '%' }"></i></u><small>{{ d.label }}</small></div></div>`,
  };

  /* Кольцо: rows [{ name, n, color }]; в середине итог или процент. */
  const Ring = {
    components: { Num },
    props: { rows: Array, mid: Number, unit: String, t: Function },
    setup: p => ({ list: Vue.computed(() => {
      const rows = p.rows.filter(x => x.n), all = rows.reduce((s, x) => s + x.n, 0) || 1;
      let from = 0;
      return rows.map((x, i) => {
        const len = x.n / all * 100, one = { ...x, name: capital(p.t(x.name)), from, tone: TONES[i] || 8,
          len: Math.max(.5, len - (rows.length > 1 ? 1.2 : 0)) };
        from += len;
        return one;
      });
    }), all: Vue.computed(() => p.mid ?? p.rows.reduce((s, x) => s + x.n, 0)) }),
    template: `<div class="ringbox" v-if="list.length"><div class="ring" role="img" :aria-label="list.map(x => x.name + ': ' + x.n).join(', ')">
        <svg viewBox="0 0 120 120" aria-hidden="true"><circle v-for="(x, i) in list" :key="x.name" cx="60" cy="60" r="50" pathLength="100"
          :style="{ '--len': x.len, '--from': -x.from, '--tone': x.tone + '%', '--i': i, stroke: x.color }"><title>{{ x.name }} · {{ x.n }}</title></circle></svg>
        <b><span><num :v="all" :on="true"></num>{{ unit }}</span></b></div>
      <ul class="lg"><li v-for="x in list" :key="x.name"><i :style="{ '--tone': x.tone + '%', background: x.color }"></i>{{ x.name }}<b>{{ x.n }}</b></li></ul></div>
      <p class="st-0" v-else>{{ t("Пока пусто") }}</p>`,
  };

  /* Тепловая сетка: rows [{ label, cells: [n] }], heads — подписи столбцов. */
  const Heat = {
    props: { rows: Array, heads: Array },
    setup: p => ({ max: Vue.computed(() => Math.max(1, ...p.rows.flatMap(r => r.cells))) }),
    template: `<div class="heat" :style="{ '--n': heads.length }"><span></span><small v-for="h in heads" :key="h">{{ h }}</small>
      <template v-for="r in rows" :key="r.label"><small>{{ r.label }}</small>
        <i v-for="(n, i) in r.cells" :key="i" :class="{ hi: n / max > .55 }" :style="{ '--k': n / max * 100 + '%' }"
           :title="r.label + ', ' + heads[i] + ' · ' + n">{{ n || "" }}</i></template></div>`,
  };

  /* Зубная формула, где тон — сколько раз зуб встретился. */
  const TeethHeat = {
    props: { marks: Object },
    setup: p => ({ rows: [[18,17,16,15,14,13,12,11],[21,22,23,24,25,26,27,28],[48,47,46,45,44,43,42,41],[31,32,33,34,35,36,37,38]],
      max: Vue.computed(() => Math.max(1, ...Object.values(p.marks))) }),
    template: `<div class="th4"><div v-for="(r, q) in rows" :key="q"><i v-for="n in r" :key="n"
      :class="{ hi: (marks[n] || 0) / max > .55 }" :style="{ '--k': (marks[n] || 0) / max * 100 + '%' }"
      :title="n + ' · ' + (marks[n] || 0)"><small>{{ n }}</small>{{ marks[n] || "" }}</i></div></div>`,
  };

  /* Линия бумаги в списке: pts — ряд roll() до сегодняшнего дня. */
  const Spark = {
    props: { pts: Array },
    setup: p => ({ line: Vue.computed(() => {
      const l = p.pts;
      if (l.length < 2) return null;
      const lo = Math.min(...l.map(x => x.n)), hi = Math.max(...l.map(x => x.n)), k = hi - lo || 1;
      const d = l.map((x, i) => (i ? "L" : "M") + (i / (l.length - 1) * 100).toFixed(2) + " " + (94 - (x.n - lo) / k * 84).toFixed(2)).join("");
      return { d, down: l[l.length - 1].n < l[0].n };
    }) }),
    template: `<svg class="spark" :class="{ down: line && line.down }" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
      <template v-if="line"><path class="a" :d="line.d + 'L100 100L0 100Z'"/><path class="l" :d="line.d"/></template></svg>`,
  };

  window.actinaChief = { Spark, Bars, Cols, Ring, Heat, TeethHeat };
})();

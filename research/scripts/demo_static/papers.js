/* Бумаги и зубы рисунком: справка, заключение специалисту, план лечения.
 *
 * Одна бумага нужна в двух местах: крупно в окне и миниатюрой в списке.
 * Миниатюра — ТА ЖЕ бумага, ужатая через CSS, поэтому разойтись с
 * оригиналом она не может.
 *
 * Порядок реквизитов (угловой бланк, дата и номер, адресат, заголовок,
 * текст, подписи, место печати) и поля листа взяты из ГОСТ Р 7.0.97-2016.
 * Это оформление, а НЕ утверждённая медицинская форма: на бумаге так и не
 * пишем, номер формы не ставим.
 */
(function () {
  const t = s => (window.actinaPaperLang && window.actinaPaperLang.value, window.i18n ? window.i18n.t(s) : s);
  const UP = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28];
  const LOW = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38];
  const teethOf = s => (String(s || "").match(/\b[1-4][1-8]\b/g) || []).map(Number);

  /* Зубная формула в две строки. marks: { 36: "k" } — уровень находки или
     "x", если уровня нет; gone — отсутствующие. */
  const ToothMap = {
    props: { marks: Object, gone: { type: Array, default: () => [] }, nums: Boolean },
    setup: () => ({ rows: [UP, LOW] }),
    template: `<span class="tmap" :class="{ nums }"><span v-for="(r, i) in rows" :key="i"
      ><i v-for="n in r" :key="n" :class="[marks[n], { gone: gone.includes(n), mid: n % 10 === 1 && n % 20 === 1 }]"
        >{{ nums || marks[n] ? n : "" }}</i></span></span>`,
  };

  /* Рисунок по коду МКБ: ГДЕ болезнь, видно до чтения названия. Это схема
     диагноза, а не снимок пациента, поэтому зуб всегда один и тот же. */
  const TOOTH = "M16 12C22 5 28 11 32 11S42 5 48 12C55 19 52 30 49 38C47 46 49 73 43 74C38 75 38 53 32 53S26 75 21 74C15 73 17 46 15 38C12 30 9 19 16 12Z";
  const PULP = "M24 25C27 21 30 25 32 25S37 21 40 25C42 32 41 36 42 44L43 66M24 25C22 32 23 36 22 44L21 66M23.500 38H40.500";
  const GUM = "M2 42C9 34 13 36 15 40M49 40C51 36 55 34 62 42";
  function family(code) {
    const c = String(code || "").toUpperCase().replace("К", "K");
    if (/^K02/.test(c)) return "caries";
    if (/^K03/.test(c)) return "wear";
    if (/^K04\.[01]/.test(c)) return "pulp";
    if (/^K04/.test(c)) return "apex";
    if (/^K0[56]/.test(c)) return "gum";
    if (/^K08\.3/.test(c)) return "root";
    if (/^K08/.test(c)) return "gone";
    if (/^K0[01]/.test(c)) return "impacted";
    if (/^K07/.test(c)) return "bite";
    if (/^S02/.test(c)) return "crack";
    return "soft";
  }
  const GROUPS = [["Кариес и эмаль", ["caries", "wear", "crack"]], ["Пульпа и корень", ["pulp", "apex", "root"]],
    ["Дёсны и кость", ["gum"]], ["Нет зуба", ["gone"]], ["Прорезывание и прикус", ["impacted", "bite"]], ["Слизистая", ["soft"]]];
  const ToothPic = {
    props: { code: String },
    setup: p => ({ f: Vue.computed(() => family(p.code)), TOOTH, PULP, GUM }),
    template: `<svg class="tpic" viewBox="0 0 64 80" fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <g v-if="f === 'soft'"><path class="th" d="M6 40C16 22 26 26 32 30C38 26 48 22 58 40C48 60 40 62 32 62S16 60 6 40Z"/>
        <path class="ln" d="M10 40C22 36 42 36 54 40C44 48 20 48 10 40Z"/><circle class="bad" cx="42" cy="53" r="4.500"/></g>
      <g v-else-if="f === 'bite'"><path class="th" transform="translate(-2 14) rotate(-9 16 32) scale(.62)" :d="TOOTH"/>
        <path class="th hot" transform="translate(27 14) rotate(12 16 32) scale(.62)" :d="TOOTH"/></g>
      <g v-else-if="f === 'impacted'"><path class="th hot" transform="translate(5 14) rotate(-52 32 40) scale(.8)" :d="TOOTH"/><path class="gm" d="M2 16C20 10 44 10 62 16"/></g>
      <g v-else-if="f === 'gone'"><path class="th no" :d="TOOTH"/><path class="gm" d="M2 40C14 33 20 48 32 48S50 33 62 40"/></g>
      <g v-else-if="f === 'root'"><path class="th no" :d="TOOTH"/><path class="th hot" d="M15 38C17 46 15 73 21 74C26 75 26 53 32 53S38 75 43 74C49 73 47 46 49 38L42 42L33 37L24 42Z"/></g>
      <g v-else><path class="th" :d="TOOTH"/>
        <path v-if="f !== 'gum'" class="gm" :d="GUM"/>
        <path :class="f === 'pulp' ? 'badl' : 'ln'" :d="PULP"/>
        <path v-if="f === 'caries'" class="bad" d="M45 13C51 17 52 23 50 29C44 28 42 22 41 17C41 14 43 12 45 13Z"/>
        <path v-if="f === 'wear'" class="badl w" d="M15 33C20 37 24 37 28 35M17 11C23 8 41 8 47 11"/>
        <path v-if="f === 'crack'" class="badl w" d="M42 8L38 17L45 22L39 31"/>
        <g v-if="f === 'apex'"><circle class="bad" cx="43" cy="71" r="7"/></g>
        <path v-if="f === 'gum'" class="badl w" d="M2 56C10 48 14 50 16 54M48 54C50 50 54 48 62 56"/></g></svg>`,
  };

  /* Кому адресован лист. Полное заключение и памятку пациенту собирает
     сервер (PDF), остальное складываем здесь из тех же находок. */
  const KINDS = {
    full: { label: "Полное", title: "Полное заключение", pdf: "doctor" },
    pat: { label: "Пациенту", title: "Памятка пациенту", pdf: "patient" },
    plan: { label: "План", title: "План лечения" },
    surgery: { label: "Хирургу", title: "Заключение для хирурга" },
    prostho: { label: "Ортопеду", title: "Заключение для ортопеда" },
    hygiene: { label: "Пародонтологу", title: "Заключение для пародонтолога" },
    therapy: { label: "Терапевту", title: "Заключение для терапевта" },
    ortho: { label: "Ортодонту", title: "Заключение для ортодонта" },
  };
  /* Какой лист главный: по последнему диагнозу врача. */
  function leadOf(dx) {
    const f = dx ? family(dx.name) : "";
    return { gum: "hygiene", gone: "prostho", wear: "prostho", impacted: "surgery", crack: "surgery",
             root: "surgery", bite: "plan", caries: "plan", pulp: "full", apex: "pat" }[f] || "pat";
  }
  const LV = { alert: "k", warning: "v", info: "n" };
  const listTeeth = f => (f.teeth && f.teeth.length ? f.teeth : f.tooth ? [f.tooth] : []).map(Number);

  const Paper = {
    components: { ToothMap },
    props: { d: Object },
    setup(props) {
      const finds = Vue.computed(() => (props.d.finds || []).slice()
        .sort((a, b) => "avi".indexOf(a.severity[0] === "w" ? "v" : a.severity[0]) - "avi".indexOf(b.severity[0] === "w" ? "v" : b.severity[0])));
      const marks = Vue.computed(() => {
        const m = {};
        for (const f of finds.value.slice().reverse()) for (const n of listTeeth(f)) m[n] = LV[f.severity] || "n";
        for (const x of props.d.dx || []) for (const n of teethOf(x.teeth)) m[n] = "x";
        return m;
      });
      /* Уровень кости по участкам — столбиками: врачу важно, где хуже. */
      const SITE = /(\d\d) (мезиально|дистально) ([\d.]+) мм \((\d+)% корня\)/g;
      const sites = f => f.code === "bone_loss" ? [...f.text.matchAll(SITE)] : [];
      const bone = Vue.computed(() => finds.value.flatMap(f => sites(f)
          .map(m => ({ n: +m[1], side: m[2], mm: +m[3], pct: +m[4], k: LV[f.severity] }))).sort((a, b) => b.mm - a.mm));
      const rows = Vue.computed(() => finds.value.filter(f => !sites(f).length));
      return { t, finds, marks, bone, rows, LV, listTeeth, blank: v => !String(v || "").trim() };
    },
    template: `<article class="paper" :class="'p-' + d.type">
      <header class="gost">
        <div class="corner"><b>{{ d.clinic.name }}</b><span>{{ t("Стоматологическая клиника") }}</span>
          <span>{{ [d.clinic.city, d.clinic.address].filter(Boolean).join(", ") }}</span>
          <span v-if="d.clinic.phone">{{ t("тел.") }} {{ d.clinic.phone }}</span>
          <span v-if="d.type === 'cert'" class="lic">{{ t("Лицензия №") }}<u></u></span>
          <p><u>{{ d.date }}</u> № <u>{{ d.no }}</u></p></div>
        <div class="addr">{{ d.to }}</div>
      </header>
      <h3>{{ d.title }}<small v-if="d.sub">{{ d.sub }}</small></h3>
      <dl class="pwho"><div v-for="f in d.who" :key="f[0]" :class="{ half: f[2] }"><dt>{{ t(f[0]) }}</dt><dd>{{ f[1] }}</dd></div></dl>

      <template v-if="d.type === 'cert'">
        <template v-for="(l, i) in d.body" :key="i">
          <template v-if="l.dx">
            <table class="ptab"><thead><tr><th>{{ t("Код МКБ-10") }}</th><th>{{ t("Диагноз") }}</th><th>{{ t("Зубы") }}</th></tr></thead>
              <tbody><tr v-for="x in l.dx" :key="x.name"><td>{{ x.code || "—" }}</td><td>{{ x.name }}</td><td>{{ x.teeth || "—" }}</td></tr></tbody></table>
          </template>
          <dl v-else-if="l.k"><div><dt>{{ l.k }}</dt><dd :class="{ blank: blank(l.v) }">{{ l.v }}</dd></div></dl>
          <p v-else>{{ l.v }}</p>
        </template>
        <div class="pmap" v-if="d.dx && d.dx.length && Object.keys(marks).length"><span>{{ t("Зубная формула") }}</span><tooth-map :marks="marks" nums/></div>
      </template>

      <template v-else-if="d.type === 'plan'">
        <section class="pst" v-for="(s, i) in d.stages" :key="s.key"><b>{{ i + 1 }}</b><div>
          <h4>{{ t(s.label) }}</h4>
          <p v-for="x in s.procedures" :key="x.name"><span>{{ t(x.name) }}</span><i>{{ (x.teeth || []).join(", ") }}</i></p></div></section>
        <p v-if="!d.stages.length">{{ t("Этапов лечения по находкам нет.") }}</p>
      </template>

      <template v-else>
        <div class="pmap"><tooth-map :marks="marks" :gone="d.gone" nums/></div>
        <div class="pbars" v-if="bone.length"><h4>{{ t("Уровень кости от шейки, мм") }}</h4>
          <div v-for="b in bone" :key="b.n + b.side"><span>{{ b.n }} {{ t(b.side) }}</span><i><u :class="b.k" :style="{ width: Math.min(100, b.mm * 9) + '%' }"></u></i><b>{{ b.mm }}</b><small>{{ b.pct }}%</small></div>
          <p class="rem">{{ t("Справа доля длины корня. Медиана нашей выборки 3.9 мм, это не клиническая норма.") }}</p></div>
        <table class="ptab" v-if="rows.length"><thead><tr><th></th><th>{{ t("Зубы") }}</th><th>{{ t("Находка") }}</th></tr></thead>
          <tbody><tr v-for="(f, i) in rows" :key="i"><td><i class="dot" :class="LV[f.severity]"></i></td><td>{{ listTeeth(f).join(", ") || "—" }}</td>
            <td>{{ t(f.text) }}</td></tr></tbody></table>
      </template>

      <footer>
        <div><span>{{ t("Врач") }}<small>{{ d.doctor.spec }}</small></span><i><small>{{ t("подпись") }}</small></i><span>{{ d.doctor.name }}</span></div>
        <div v-if="d.type === 'cert'"><span>{{ t("Руководитель клиники") }}</span><i><small>{{ t("подпись") }}</small></i><span></span></div>
        <div class="seals" v-if="d.type === 'cert'"><em>{{ t("М.П.") }}</em><em>{{ t("Личная печать врача") }}</em></div>
        <p v-else class="rem">{{ t("Измерено программой по КЛКТ. Решение принимает врач.") }}</p>
      </footer>
      <div class="foot"><span>{{ t("Медицинская карта №") }} {{ d.card }}</span></div>
    </article>`,
  };

  window.actinaPaper = { Paper, ToothMap, ToothPic, KINDS, GROUPS, family, leadOf, teethOf, listTeeth, LV };
})();

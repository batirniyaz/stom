/* Врачи клиники и чей это приём.
 *
 * НА СЕРВЕРЕ СПИСКА ВРАЧЕЙ НЕТ, и в записи на приём врач не указан. Поэтому:
 *   — список живёт в браузере главврача и правится на его экране;
 *   — приём относится к врачу ПО СПЕЦИАЛЬНОСТИ: «установка импланта» — хирургу,
 *     «коррекция брекетов» — ортодонту. Консультацию и контроль ведёт лечащий
 *     врач, то есть тот, у кого у пациента больше всего приёмов.
 * Появится поле врача в записи — менять только assign().
 *
 * Люди ниже ВЫМЫШЛЕННЫЕ, для показа. Первый в списке — врач из профиля этого
 * браузера (doctor.js), второй копии его данных здесь нет.
 */
(function () {
  const KEY = "actina_staff";
  const SPECS = {
    therapy: { label: "Терапевт", re: /кариес|пломб|боль|разбор|КЛКТ/i },
    endo:    { label: "Эндодонт", re: /канал|пульп/i },
    surgery: { label: "Хирург-имплантолог", re: /удален|швов|имплант/i },
    prostho: { label: "Ортопед", re: /корон|протез|винир/i },
    ortho:   { label: "Ортодонт", re: /брекет|ортодонт|элайнер/i },
    hygiene: { label: "Пародонтолог", re: /гигиен|дёсн|десн|пародонт/i },
  };
  const DEMO = [
    { id: "d2", name: "Садыкова Азиза", sex: "Ж", spec: "endo", years: "8", room: "2", phone: "+998 61 222 14 11", hours: "09:00–18:00", langs: "русский, узбекский" },
    { id: "d3", name: "Юсупов Рустам", sex: "М", spec: "surgery", years: "16", room: "5", phone: "+998 61 222 14 12", hours: "09:00–18:00", langs: "русский, узбекский, каракалпакский" },
    { id: "d4", name: "Ибрагимов Тимур", sex: "М", spec: "prostho", years: "13", room: "4", phone: "+998 61 222 14 13", hours: "09:00–18:00", langs: "русский, узбекский" },
    { id: "d5", name: "Алимова Дилноза", sex: "Ж", spec: "ortho", years: "9", room: "6", phone: "+998 61 222 14 14", hours: "09:00–18:00", langs: "русский, узбекский, английский" },
    { id: "d6", name: "Назаров Бехзод", sex: "М", spec: "hygiene", years: "6", room: "1", phone: "+998 61 222 14 15", hours: "09:00–18:00", langs: "русский, каракалпакский" },
  ];
  const val = v => v == null || v === "—" ? "" : String(v);

  function me() {
    const d = actinaDoctor.read();
    return { room: "3", hours: "09:00–18:00", ...d, id: "me", spec: "therapy", full: val(d.spec),
             mail: val(d.mail), me: true };
  }
  function others() {
    try { const x = JSON.parse(localStorage.getItem(KEY)); if (Array.isArray(x)) return x; } catch (e) {}
    return DEMO.map(d => ({ ...d }));
  }
  const list = () => [me(), ...others()];
  function save(d) {
    if (d.id === "me") {
      const { id, me, full, spec, ...rest } = d;      // специальность профиля — свободный текст
      const old = actinaDoctor.read();
      const next = { ...old, ...rest };
      delete next.demo;
      actinaDoctor.save(next);
      return;
    }
    const all = others(), i = all.findIndex(x => x.id === d.id);
    if (i >= 0) all[i] = d; else all.push({ ...d, id: "d" + Date.now() });
    localStorage.setItem(KEY, JSON.stringify(all));
  }
  function remove(id) {
    localStorage.setItem(KEY, JSON.stringify(others().filter(x => x.id !== id)));
  }

  /* Раздаёт приёмы врачам. Двух врачей одной специальности разводит по
     пациентам: пациент всегда попадает к одному и тому же. */
  function assign(appts, staff) {
    const num = s => [...String(s)].reduce((n, c) => (n * 31 + c.charCodeAt(0)) >>> 0, 7);
    const by = {};
    for (const d of staff) (by[d.spec] ||= []).push(d.id);
    const spec = r => Object.keys(SPECS).find(k => SPECS[k].re.test(r) && !/^консультация$/i.test(r));
    const own = (k, pid) => by[k] ? by[k][num(pid) % by[k].length] : "";
    const tally = {}, out = appts.map(a => {
      const k = spec(a.reason || ""), doc = k ? own(k, a.p.id) : "";
      if (doc) { const m = tally[a.p.id] ||= {}; m[doc] = (m[doc] || 0) + 1; }
      return { ...a, doc, open: !k };
    });
    const lead = {};
    for (const pid in tally) lead[pid] = Object.entries(tally[pid]).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0][0];
    for (const a of out) if (a.open) a.doc = lead[a.p.id] || own("therapy", a.p.id);
    return { appts: out, lead };
  }
  window.actinaStaff = { SPECS, list, save, remove, assign };
})();

/* Вымышленные карточки для показа, когда на сервере их нет.
 *
 * ЗАЧЕМ. Пациенты живут в базе сервера, через репозиторий она не едет: на
 * одной машине демо-карточек двадцать одна, на другой семь. Здесь те же
 * карточки файлом (`mock/patients.json`), фронт дополняет ими ответ сервера.
 *
 * ГРАНИЦА. Только `is_example`, связь по номеру карты NK-20xx. Настоящие
 * карточки проходят насквозь. Если у демо-карточки на сервере есть готовый
 * разбор, снимки и план берём серверные, а из файла только пустую анкету.
 *
 * ПРАВКИ. Если карточка на сервере есть, запись идёт туда как обычно, а мы
 * дополняем только чтение. Если её нет, правка остаётся в этом браузере.
 */
(function () {
  const real = window.fetch.bind(window);
  const KEY = "actina.mockPatients";
  const PATH = /^\/api\/patients(?:\/([^/?]+)(?:\/([^?]+))?)?$/;
  const EDIT = ["last_name", "first_name", "middle_name", "birth_year", "sex", "card_no", "note", "phone"];

  let base;                 // карточки из файла, грузим один раз
  const byId = new Map();   // id, под которым карточку видит страница -> запись

  const load = () => base = base || real("/mock/patients.json").then(r => r.ok ? r.json() : [])
    .catch(() => []);
  const edits = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } };
  const json = (body, status = 200) => new Response(JSON.stringify(body),
    { status, headers: { "Content-Type": "application/json" } });

  /** Запись под нужным id: у семи карточек он серверный, у остальных свой. */
  function bind(m, id) {
    const old = m.row.id;
    const rec = JSON.parse(JSON.stringify(m).replaceAll(old, id));
    byId.set(id, rec);
    return rec;
  }
  function shown(rec, p) {
    let e = edits()[rec.row.card_no] || {};
    if (rec.srv) {
      // Пометка-заглушка сервера не важнее анкеты, а запись врача важнее.
      e = {};
      for (const k of EDIT) if (rec.srv[k] && !(k === "note" && /^пример для демонстрации/.test(rec.srv[k]))) e[k] = rec.srv[k];
    }
    const out = { ...p, ...e };
    out.display = [out.last_name, out.first_name, out.middle_name].filter(Boolean).join(" ");
    return out;
  }

  async function list(url) {
    const q = (url.searchParams.get("q") || "").trim().toLowerCase();
    // Сверяем с ПОЛНЫМ списком: иначе при поиске карточка, которая на сервере
    // есть, но под запрос не попала, выглядела бы отсутствующей.
    const [res, all, mock] = await Promise.all([real(url), q ? real("/api/patients?limit=1000") : null, load()]);
    if (!res.ok || all && !all.ok) return res;
    const d = await res.json(), full = all ? (await all.json()).patients : d.patients;
    const have = new Map(full.filter(p => p.is_example).map(p => [p.card_no, p]));
    const rows = new Map();
    for (const m of mock) {
      const p = have.get(m.row.card_no);
      const rec = bind(m, p ? p.id : m.row.id);
      rec.srv = p;
      rec.done = !!(p && p.last && p.last.status === "ready");
      if (rec.done && p.note) { byId.delete(p.id); continue; }
      rows.set(rec.row.id, shown(rec, rec.done ? { ...p, note: rec.row.note, appt: p.appt || rec.row.appt } : { ...rec.row, archived: !!(p && p.archived) }));
    }
    const out = d.patients.map(p => rows.get(p.id) || p);
    const seen = new Set(out.map(p => p.id));
    for (const p of rows.values()) {
      if (!seen.has(p.id) && (!q || [p.display, p.card_no, p.phone].join(" ").toLowerCase().includes(q))) out.push(p);
    }
    return json({ ...d, patients: out });
  }

  async function one(url, id, sub, init) {
    // Карточку могли открыть сразу по ссылке, без списка.
    if (!byId.size) await list(new URL("/api/patients?limit=1000", location.origin)).catch(() => {});
    const rec = byId.get(id);
    if (!rec) return null;
    const method = (init.method || "GET").toUpperCase();
    if (rec.srv) {
      if (method !== "GET" || sub && sub !== "appointments" && !rec[sub] || sub === "photos") return null;
      if (rec.done && sub && sub !== "appointments") return null;
      if (!sub || sub === "appointments") {
        const r = await real(url);
        if (!r.ok) return r;
        const d = await r.json();
        if (sub) return json({ ...d, appointments: [...rec.appointments.appointments, ...d.appointments] });
        rec.srv = d.patient;
        if (rec.done) return json({ ...d, patient: shown(rec, { ...d.patient, note: rec.row.note }) });
        // Загруженное на сервере показываем первым; пустые строки ростера заменяет файл.
        const own = d.studies.filter(s => !["archived", "uploaded"].includes(s.status));
        return json({ ...d, patient: shown(rec, rec.card.patient), studies: [...own, ...rec.card.studies] });
      }
    }
    if (method === "GET") {
      if (!sub) return json({ ...rec.card, patient: shown(rec, rec.card.patient) });
      return rec[sub] ? json(rec[sub]) : null;
    }
    if (method === "PUT" && !sub) {
      const body = JSON.parse(init.body || "{}"), all = edits(), e = all[rec.row.card_no] || {};
      for (const k of EDIT) if (k in body) e[k] = body[k];
      all[rec.row.card_no] = e;
      try { localStorage.setItem(KEY, JSON.stringify(all)); } catch { /* память браузера закрыта */ }
      return json({ patient: shown(rec, rec.card.patient) });
    }
    return json({ error: "Это демо-карточка: добавить сюда ничего нельзя. Заведите нового пациента" }, 409);
  }

  window.fetch = async function (input, init = {}) {
    const url = typeof input === "string" ? new URL(input, location.origin) : null;
    const m = url && url.origin === location.origin && PATH.exec(url.pathname);
    if (!m) return real(input, init);
    if (!m[1]) return (init.method || "GET").toUpperCase() === "GET" ? list(url) : real(input, init);
    return await one(url, m[1], m[2], init) || real(input, init);
  };
})();

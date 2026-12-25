/* Заметка пациента как хранилище анкеты, диагнозов и справок.
 *
 * Сервер хранит о пациенте имя, год, пол, телефон, номер карты и заметку.
 * Аллергии, диагнозов и справок в базе нет. Поэтому они лежат В ЗАМЕТКЕ
 * строками: человек читает их и без этих экранов, а здесь они
 * раскладываются по местам:
 *
 *     Аллергия: лидокаин
 *     Диагноз: 24.12.2026 | K02.1 Кариес дентина | 36 | комментарий
 *     Справка: 24.12.2026 | Справка о посещении | текст¶вторая строка
 *     Заметка: 24.12.2026 14:05 | текст¶вторая строка
 *     Зуб: 24.12.2026 | 36 | Пломба | комментарий | врач
 *
 * Появятся таблицы на сервере — менять придётся только этот файл.
 *
 * Ключи русские и НЕ переводятся: это данные, а не подписи.
 */
(function () {
  const HEALTH = ["Аллергия", "Хронические", "Принимает", "Группа крови"];
  const CONTACTS = ["Адрес", "Род занятий", "Экстренный контакт"];
  const EXTRA = ["Дата рождения", ...HEALTH, ...CONTACTS, "Как пришёл"];
  const DX = "Диагноз", DOC = "Справка", NOTE = "Заметка", TOOTH = "Зуб";

  const one = s => String(s == null ? "" : s).replace(/\s+/g, " ").trim();
  const cell = s => one(s).replace(/\|/g, "/");
  const cells = s => s.split("|").map(x => x.trim());

  function split(note) {
    const out = { extra: {}, dx: [], docs: [], notes: [], teeth: [], free: "" }, rest = [];
    for (const line of String(note || "").split("\n")) {
      if (line.startsWith(DX + ": ") && line.includes("|")) {
        const [date, name, teeth, text] = cells(line.slice(DX.length + 2));
        out.dx.push({ date, name, teeth: teeth || "", text: text || "" });
        continue;
      }
      if (line.startsWith(DOC + ": ") && line.includes("|")) {
        const [date, name, text] = cells(line.slice(DOC.length + 2));
        out.docs.push({ date, name, text: (text || "").replace(/¶/g, "\n") });
        continue;
      }
      if (line.startsWith(NOTE + ": ") && line.includes("|")) {
        const [at, text] = cells(line.slice(NOTE.length + 2));
        out.notes.push({ at, text: (text || "").replace(/¶/g, "\n") });
        continue;
      }
      if (line.startsWith(TOOTH + ": ") && line.includes("|")) {
        const [date, tooth, state, text, by] = cells(line.slice(TOOTH.length + 2));
        out.teeth.push({ date, tooth: tooth || "", state: state || "", text: text || "", by: by || "" });
        continue;
      }
      const k = EXTRA.find(x => line.startsWith(x + ": "));
      if (!k) { rest.push(line); continue; }
      const v = line.slice(k.length + 2).trim();
      if (v) out.extra[k] = out.extra[k] ? out.extra[k] + "; " + v : v;
    }
    out.free = rest.join("\n").replace(/^\n+/, "");
    return out;
  }

  function pack(p) {
    const head = EXTRA.map(k => [k, one(p.extra[k])]).filter(x => x[1])
      .map(x => x.join(": "));
    for (const d of p.dx)
      head.push(DX + ": " + [d.date, d.name, d.teeth, d.text].map(cell).join(" | "));
    for (const d of p.docs)
      head.push(DOC + ": " + [cell(d.date), cell(d.name),
        String(d.text || "").split("\n").map(cell).join("¶")].join(" | "));
    for (const d of p.notes || [])
      head.push(NOTE + ": " + [cell(d.at), String(d.text || "").split("\n").map(cell).join("¶")].join(" | "));
    for (const d of p.teeth || [])
      head.push(TOOTH + ": " + [d.date, d.tooth, d.state, d.text, d.by].map(cell).join(" | "));
    return [head.join("\n"), String(p.free || "")].filter(x => x.trim()).join("\n\n");
  }

  async function call(url, opts) {
    const r = await fetch(url, opts);
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.error || `Ошибка ${r.status}`);
    return d;
  }

  /* Правка карточки. `fn` получает разобранную заметку и меняет её на месте,
   * `fields` — остальные поля.
   *
   * Карточку перечитываем ПЕРЕД записью: PUT шлёт её целиком, и вкладка,
   * открытая час назад, стёрла бы диагноз, который добавили с другого экрана.
   * По той же причине записи идут строго по очереди. */
  let queue = Promise.resolve();
  function update(pid, fn, fields) {
    const job = queue.then(async () => {
      const { patient: p } = await call(`/api/patients/${pid}`);
      const parts = split(p.note);
      if (fn) fn(parts);
      const d = await call(`/api/patients/${pid}`, {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          last_name: p.last_name, first_name: p.first_name,
          middle_name: p.middle_name, birth_year: p.birth_year, sex: p.sex,
          card_no: p.card_no, phone: p.phone || "", ...fields,
          note: pack(parts) }),
      });
      return d.patient;
    });
    queue = job.catch(() => {});
    return job;
  }

  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  function remove(pid, kind, rec) {
    return update(pid, n => {
      const i = n[kind].findIndex(x => same(x, rec));
      if (i >= 0) n[kind].splice(i, 1);
    });
  }

  window.actinaNote = { HEALTH, CONTACTS, EXTRA, split, pack, update, remove };
})();

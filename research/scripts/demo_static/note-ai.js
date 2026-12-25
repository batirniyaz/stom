/* Помощник для заметок врача: готовые фразы, перевод и ИИ.
 *
 * ИИ — модель на ЭТОМ ЖЕ компьютере (Ollama), наружу заметка не уходит. На
 * сайте её нет, поэтому ищем её только когда страница открыта локально:
 * с чужого адреса браузер спросил бы врача про доступ к его сети.
 *
 * МОДЕЛЬ НЕ ПИШЕТ НИ СЛОВА В СВОДКУ. Проба показала, почему: из «корень 38 в
 * 1.2 мм от канала» и «пломба 16» она собрала «корень 38 закрыт пломбой».
 * Поэтому она возвращает только НОМЕРА строк, а сами строки берутся из
 * карточки дословно. Так же с рубриками: предложения врача лишь
 * раскладываются по местам.
 *
 * Перевод готовых фраз — по словарю ниже, три языка точно. Свой текст модель
 * переводит только на английский: узбекский у неё получался бессвязным.
 */
(function () {
  const HOST = "http://127.0.0.1:11434", MODEL = "qwen2.5:7b";
  const PHRASES = {
    "Жалобы": [
      ["Боль при накусывании, зуб {n}.", "Tishlaganda og‘riq, {n}-tish.", "Pain on biting, tooth {n}."],
      ["Ноющая боль, усиливается ночью.", "Simillovchi og‘riq, kechasi kuchayadi.", "Aching pain, worse at night."],
      ["Реакция на холодное, зуб {n}.", "Sovuqqa ta’sirchanlik, {n}-tish.", "Sensitivity to cold, tooth {n}."],
      ["Дёсны кровоточат при чистке.", "Tish tozalaganda milk qonaydi.", "Gums bleed when brushing."],
      ["Мешает зуб мудрости {n}.", "{n}-aql tishi bezovta qilmoqda.", "Wisdom tooth {n} is bothersome."],
      ["Жалоб нет.", "Shikoyat yo‘q.", "No complaints."]],
    "Осмотр": [
      ["Зуб {n}: перкуссия болезненна.", "{n}-tish: perkussiya og‘riqli.", "Tooth {n}: tender to percussion."],
      ["Зуб {n}: перкуссия безболезненна.", "{n}-tish: perkussiya og‘riqsiz.", "Tooth {n}: not tender to percussion."],
      ["Зуб {n}: глубокая кариозная полость.", "{n}-tish: chuqur karioz bo‘shliq.", "Tooth {n}: deep carious cavity."],
      ["Зуб {n}: подвижность I степени.", "{n}-tish: I darajali qimirlash.", "Tooth {n}: grade I mobility."],
      ["Отёк десны у зуба {n}.", "{n}-tish sohasida milk shishgan.", "Gum swelling at tooth {n}."],
      ["Слизистая без изменений.", "Shilliq qavat o‘zgarishsiz.", "Mucosa unremarkable."]],
    "Сделано": [
      ["Анестезия артикаином, без реакции.", "Artikain bilan anesteziya, reaksiyasiz.", "Articaine anaesthesia, no adverse reaction."],
      ["Зуб {n}: поставлена пломба.", "{n}-tish: plomba qo‘yildi.", "Tooth {n}: filling placed."],
      ["Зуб {n}: каналы обработаны, временная пломба.", "{n}-tish: kanallarga ishlov berildi, vaqtinchalik plomba.", "Tooth {n}: canals treated, temporary filling."],
      ["Зуб {n} удалён.", "{n}-tish olib tashlandi.", "Tooth {n} extracted."],
      ["Проведена профессиональная гигиена.", "Professional gigiyena o‘tkazildi.", "Professional cleaning done."],
      ["Сделан КЛКТ.", "KLKT qilindi.", "CBCT taken."]],
    "Дальше": [
      ["Повторный приём через неделю.", "Bir haftadan keyin qayta qabul.", "Follow-up in one week."],
      ["Контрольный снимок через 6 месяцев.", "6 oydan keyin nazorat surati.", "Follow-up image in 6 months."],
      ["План лечения согласован.", "Davolash rejasi kelishildi.", "Treatment plan agreed."],
      ["Направление к хирургу.", "Jarrohga yo‘llanma.", "Referral to a surgeon."],
      ["Направление к ортодонту.", "Ortodontga yo‘llanma.", "Referral to an orthodontist."],
      ["Позвонить пациенту завтра.", "Bemorga ertaga qo‘ng‘iroq qilish.", "Call the patient tomorrow."]],
  };
  const HEADS = [["Жалобы", "Shikoyatlar", "Complaints"], ["Осмотр", "Ko‘rik", "Examination"],
    ["Сделано", "Bajarildi", "Done"], ["Дальше", "Keyingi qadam", "Next"]];
  const L = { ru: 0, uz: 1, en: 2 };
  const RULES = Object.values(PHRASES).flat().flatMap(p => p.map(s => ({
    re: new RegExp("^" + s.replace(/[.*+?^$()|[\]\\]/g, "\\$&").replace("{n}", "(\\d\\d)") + "$", "i"), p })));

  const sentences = s => String(s || "").split(/\n+|(?<=[.!?])\s+/).map(x => x.trim()).filter(Boolean);
  function phrase(s, to) {
    for (const r of RULES) { const m = r.re.exec(s); if (m) return r.p[L[to]].replace("{n}", m[1] || ""); }
    return null;
  }

  let probe = null;
  function ready() {
    if (!["127.0.0.1", "localhost"].includes(location.hostname)) return Promise.resolve(false);
    return probe ||= fetch(HOST + "/api/tags", { signal: AbortSignal.timeout(2500) }).then(r => r.json())
      .then(d => (d.models || []).some(m => m.name === MODEL)).catch(() => false);
  }
  async function ask(system, user, format) {
    const r = await fetch(HOST + "/api/chat", { method: "POST", signal: AbortSignal.timeout(90000),
      body: JSON.stringify({ model: MODEL, stream: false, format, keep_alive: "2m",
        options: { temperature: 0, num_predict: 400 },
        messages: [{ role: "system", content: system }, { role: "user", content: user }] }) });
    if (!r.ok) throw new Error("Модель не ответила");
    return (await r.json()).message.content.trim();
  }

  const numbered = a => a.map((s, i) => `${i + 1}. ${s}`).join("\n");
  /* Самое важное перед приёмом: номера строк, не больше пяти. */
  async function pick(rows) {
    const out = JSON.parse(await ask(
      "Ты помощник стоматолога. Дан пронумерованный список записей о пациенте. Выбери от 3 до 5 номеров, которые врачу важнее всего прочитать перед приёмом. Сначала жалоба и диагноз, затем связанное с ними и то, что опасно при вмешательстве. Повторы не бери. Верни JSON.",
      numbered(rows.map(r => `[${r.src}] ${r.text}`)),
      { type: "object", required: ["pick"], properties: { pick: { type: "array", items: { type: "integer" }, minItems: 1, maxItems: 5 } } }));
    return [...new Set(out.pick)].map(n => rows[n - 1]).filter(Boolean).slice(0, 5);
  }
  /* Разложить черновик по рубрикам. Непонятное остаётся в конце. */
  async function arrange(text) {
    const s = sentences(text), at = {}, rest = [];
    s.forEach((x, i) => { const g = Object.entries(PHRASES).find(([, l]) => l.some(p => RULES.some(r => r.p === p && r.re.test(x)))); g ? (at[i] = g[0]) : rest.push(i); });
    if (rest.length) {
      const names = HEADS.map(h => h[0]);
      const out = JSON.parse(await ask(
        "Ты помощник стоматолога. Для каждого предложения из заметки врача выбери рубрику: Жалобы (что говорит пациент), Осмотр (что увидел врач), Сделано (что провели на приёме), Дальше (что предстоит). Верни JSON, рубрик столько же, сколько предложений.",
        numbered(rest.map(i => s[i])),
        { type: "object", required: ["r"], properties: { r: { type: "array", minItems: rest.length, maxItems: rest.length, items: { type: "string", enum: names } } } }));
      rest.forEach((i, j) => { at[i] = names.includes(out.r[j]) ? out.r[j] : ""; });
    }
    return [...HEADS.map(h => h[0]), ""].map(h => {
      const x = s.filter((_, i) => at[i] === h);
      return x.length ? (h ? h + ": " : "") + x.join(" ") : "";
    }).filter(Boolean).join("\n");
  }
  /* Перевод. `ai` — часть текста перевела модель, `miss` — сколько
     предложений осталось без перевода. */
  async function translate(text, to) {
    let ai = false, miss = 0;
    const on = await ready(), out = [];
    for (const line of String(text).split("\n")) {
      const h = HEADS.find(x => x.some(w => line.startsWith(w + ": ")));
      const w = h && h.find(x => line.startsWith(x + ": ")), got = [];
      for (const s of sentences(h ? line.slice(w.length + 2) : line)) {
        let v = phrase(s, to);
        if (v === null && to === "ru" && /[а-яё]/i.test(s)) v = s;
        if (v === null && to === "en" && on && /[а-яё]/i.test(s)) {
          v = await ask("Translate the dentist's note from Russian to English. Keep tooth numbers and all figures. Return only the translation.", s);
          const nums = x => (x.match(/\d+/g) || []).sort().join();
          if (nums(v) === nums(s)) ai = true; else v = null;      // цифры разошлись — не показываем
        }
        if (v === null) { miss++; v = s; }
        got.push(v);
      }
      out.push((h ? h[L[to]] + ": " : "") + got.join(" "));
    }
    return { text: out.join("\n"), ai, miss };
  }
  window.actinaNoteAI = { PHRASES, HEADS, ready, pick, arrange, translate, sentences, L };
})();

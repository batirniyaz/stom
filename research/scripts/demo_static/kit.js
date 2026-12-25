/* Даты, числа и запросы, общие для рабочего стола и кабинета главврача.
 * lang — ref языка: подпись даты обязана меняться вместе с интерфейсом. */
window.actinaKit = function (lang) {
  const pad = n => String(n).padStart(2, "0");
  const keyOf = d => { d = new Date(d); return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`; };
  const fromKey = k => { const [y, m, d] = k.split("-"); return new Date(+y, m - 1, +d); };
  const dmy = iso => { const d = new Date(iso); return isNaN(d) ? "" : `${pad(d.getDate())}.${pad(d.getMonth() + 1)}.${d.getFullYear()}`; };
  const time = iso => { const d = new Date(iso); return pad(d.getHours()) + ":" + pad(d.getMinutes()); };
  /* Узбекские названия свои: Chrome их не знает и пишет «M12 24, Thu». */
  const UZ_M = ["yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avgust",
    "sentabr", "oktabr", "noyabr", "dekabr"];
  const UZ_D = ["yakshanba", "dushanba", "seshanba", "chorshanba", "payshanba", "juma", "shanba"];
  const UZ_S = ["ya", "du", "se", "ch", "pa", "ju", "sh"];
  function fmt(d, o) {
    d = new Date(d);
    if (lang.value !== "uz") return d.toLocaleDateString("ru-RU", o).replace(" г.", "");
    if (o.weekday === "short") return UZ_S[d.getDay()];
    if (o.weekday && !o.day) return UZ_D[d.getDay()];
    const m = UZ_M[d.getMonth()];
    return [o.weekday && UZ_D[d.getDay()],
      o.day ? `${d.getDate()}-${m}` : `${m} ${d.getFullYear()}`].filter(Boolean).join(", ");
  }

  async function api(path, opts) {
    const r = await fetch(path, opts);
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.error || `Ошибка ${r.status}`);
    return d;
  }

  return { pad, keyOf, fromKey, dmy, time, fmt, api };
};

/* Портрет-иллюстрация вместо инициалов.
 *
 * ЗАЧЕМ ОТДЕЛЬНЫМ ФАЙЛОМ. Лицо нужно сразу в четырёх местах: строка списка
 * пациентов, шапка карточки, кнопка врача в шапке страницы и профиль. Копия
 * в каждом файле означала бы, что у одного и того же человека в списке одно
 * лицо, а в карточке другое, — а узнаваемость здесь и есть вся польза.
 *
 * ПОЧЕМУ SVG В КОДЕ, А НЕ КАРТИНКИ. Демо работает в клинике без интернета,
 * поэтому внешний сервис аватаров (DiceBear и подобные) отпадает. Набор
 * готовых файлов отпадает тоже: портрет нужен каждому пациенту, включая
 * заведённого минуту назад, а файл под него взять неоткуда. Рисунок
 * собирается строкой и уходит в `background-image` как data-URI.
 *
 * ПОРТРЕТ ДЕТЕРМИНИРОВАН ОТ КЛЮЧА. Один и тот же пациент всегда получает
 * одно и то же лицо: список перерисовывается при каждом фильтре, и
 * случайный портрет мигал бы на каждом клике.
 *
 * ПОЛ И ВОЗРАСТ БЕРУТСЯ ИЗ ДАННЫХ, а не из хэша. Причёска по полу и седина
 * после 55 — единственное, что делает список похожим на список людей:
 * иначе у 68-летней пациентки лицо студентки, и карточка читается как
 * выдумка раньше, чем врач дочитает фамилию.
 *
 * Рисунок перенесён из макета (`site/index.html`) без изменений — два
 * разных набора лиц на двух экранах одного продукта разошлись бы при первой
 * же правке.
 */
(function () {
  var SKIN  = ["#f2cfae", "#e6b48c", "#cf9468", "#a87048"];
  var HAIR  = ["#1c1512", "#2c1e17", "#43301f", "#5d3d25"];
  var GREY  = "#b8b8bd";
  var CLOTH = ["#2c4a6b", "#6b2c3e", "#2d5a4a", "#4a3b6b", "#7a5a2c", "#394150"];
  var BGS   = [["#5fb7b0", "#2a6f78"], ["#9a8bd6", "#5a4a9a"], ["#e0b46a", "#a8703a"],
               ["#7fb98f", "#3f7a60"], ["#e58f8f", "#a24a62"], ["#7aa6e0", "#3d62a8"]];
  // Возраст, с которого волосы седые. Не биология, а читаемость: разница
  // между «за пятьдесят» и «за двадцать» должна быть видна в кружке 40 px.
  var GREY_FROM = 55;

  function hash(s) {
    var h = 0, i;
    for (i = 0; i < String(s).length; i++) h = (h * 31 + String(s).charCodeAt(i)) | 0;
    return Math.abs(h);
  }

  /** Инициалы — запасной вариант, если портрет рисовать не из чего. */
  function initials(name) {
    return String(name || "").split(/\s+/).filter(Boolean).slice(0, 2)
      .map(function (w) { return w[0]; }).join("").toUpperCase();
  }

  /** Возраст из того, что есть в карточке: age, birth_year или born. */
  function ageOf(o) {
    if (!o) return 0;
    if (o.age) return +o.age;
    var y = o.birth_year || o.born;
    return y ? (new Date().getFullYear() - +y) : 0;
  }

  /** Портрет как data-URI. key задаёт внешность, opts — пол и возраст. */
  function portrait(key, opts) {
    opts = opts || {};
    var h = hash(String(key) + "#p");
    // Пол не указан — берём из хэша: половина списка мужчины, половина
    // женщины, и это всё равно честнее, чем одно лицо на всех.
    var male = opts.sex ? (String(opts.sex).toUpperCase()[0] === "М"
                           || String(opts.sex).toUpperCase()[0] === "M")
                        : (h % 2 === 0);
    var age = ageOf(opts);
    var old = age >= GREY_FROM;
    var sk = SKIN[h % 4];
    var hc = old ? GREY : HAIR[(h >> 3) % 4];
    var cl = CLOTH[(h >> 5) % 6];
    var bg = BGS[(h >> 7) % 6];
    var st = (h >> 9) % 3;                 // вариант причёски
    var beard = male && (h >> 11) % 2 === 0;
    var back = "", front = "", extra = "";

    if (!male) {
      if (st === 0) back = '<path d="M29 44Q26 82 34 92L66 92Q74 82 71 44Q50 6 29 44Z" fill="' + hc + '"/>';
      else if (st === 1) back = '<circle cx="50" cy="15" r="8" fill="' + hc + '"/>';
      else back = '<path d="M30 44Q28 66 35 70L65 70Q72 66 70 44Q50 8 30 44Z" fill="' + hc + '"/>';
      front = '<path d="M32 40Q34 19 50 19Q66 19 68 40Q62 29 52 29Q38 30 32 40Z" fill="' + hc + '"/>';
    } else {
      front = '<path d="M32 38Q33 18 50 18Q67 18 68 38Q64 27 50 27Q36 27 32 38Z" fill="' + hc + '"/>'
            + (st === 1 ? '<path d="M32 38Q31 30 35 26L37 36Z" fill="' + hc + '"/>'
                        + '<path d="M68 38Q69 30 65 26L63 36Z" fill="' + hc + '"/>' : "");
      if (beard) extra = '<path d="M33 47Q35 70 50 70Q65 70 67 47Q62 59 50 59Q38 59 33 47Z" fill="' + hc + '"/>';
    }

    var svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
      + '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
      + '<stop offset="0" stop-color="' + bg[0] + '"/>'
      + '<stop offset="1" stop-color="' + bg[1] + '"/></linearGradient></defs>'
      + '<rect width="100" height="100" fill="url(#g)"/>' + back
      + '<path d="M12 100Q14 76 38 72L62 72Q86 76 88 100Z" fill="' + cl + '"/>'
      + '<path d="M42 72L50 84L58 72Z" fill="' + sk + '"/>'
      + '<rect x="43" y="56" width="14" height="19" rx="5" fill="' + sk + '" opacity=".92"/>'
      + '<ellipse cx="32.5" cy="46" rx="3" ry="5" fill="' + sk + '"/>'
      + '<ellipse cx="67.5" cy="46" rx="3" ry="5" fill="' + sk + '"/>'
      + '<ellipse cx="50" cy="42" rx="17" ry="21" fill="' + sk + '"/>' + extra + front
      + '<ellipse cx="43.5" cy="42" rx="1.9" ry="1.5" fill="#241a16"/>'
      + '<ellipse cx="56.5" cy="42" rx="1.9" ry="1.5" fill="#241a16"/>'
      + '<path d="M40 37.5Q43.5 35.5 47 37.5M53 37.5Q56.5 35.5 60 37.5" stroke="'
      + (old ? "#8b8b90" : "#2a1d17") + '" stroke-width="1.4" fill="none" stroke-linecap="round"/>'
      + '<path d="M50 44Q52 49 49.5 50" stroke="#00000030" stroke-width="1.3" fill="none" stroke-linecap="round"/>'
      + '<path d="M44.5 54.5Q50 58 55.5 54.5" stroke="' + (beard ? "#f0d8c8" : "#9a4a44")
      + '" stroke-width="1.7" fill="none" stroke-linecap="round"/></svg>';

    // Скобки и апострофы кодируем отдельно: иначе они рвут `url('…')` в CSS.
    return "data:image/svg+xml," + encodeURIComponent(svg)
      .replace(/\(/g, "%28").replace(/\)/g, "%29").replace(/'/g, "%27");
  }

  /** Объект стиля для `:style` во Vue. photo — уже загруженное фото врача. */
  function style(key, opts, photo) {
    // Демо-карточки: лица сгенерированы, живых людей на них нет. Рисунок
    // остаётся вторым слоем на случай, если файл не загрузился.
    var demo = !photo && opts && opts.is_example && /^NK-20(4[1-9]|5\d|60)$/.exec(opts.card_no || "");
    return {
      backgroundImage: (demo ? "url('/faces/20" + demo[1] + ".jpg')," : "") + "url('" + (photo || portrait(key, opts)) + "')",
      backgroundSize: "cover",
      backgroundPosition: "center",
    };
  }

  /* Вымышленные врачи из doctor.js и staff.js. Лица сгенерированы, живых
     людей на них нет. Своё фото, загруженное в профиле, их перебивает. */
  var DOCTORS = { "Каримова Мадина": "d1", "Садыкова Азиза": "d2", "Юсупов Рустам": "d3",
                  "Ибрагимов Тимур": "d4", "Алимова Дилноза": "d5", "Назаров Бехзод": "d6" };
  function doctor(d) {
    var f = DOCTORS[d.name];
    return d.photo || (f ? "/faces/" + f + ".jpg" : portrait("doctor:" + (d.name || ""), { sex: d.sex }));
  }

  /** Готовый кружок строкой — для экранов без Vue. */
  function html(key, opts, cls, photo) {
    var s = style(key, opts, photo);
    return '<span class="' + (cls || "av") + '" style="background-image:'
      + s.backgroundImage + ';background-size:cover;background-position:center"></span>';
  }

  window.actinaAvatar = { portrait: portrait, doctor: doctor, style: style, html: html,
                          initials: initials, ageOf: ageOf };
})();

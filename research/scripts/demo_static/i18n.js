/* Язык интерфейса: русский (по умолчанию), узбекский и каракалпакский.
 *
 * УЗБЕКСКИЙ переводит всё, включая тексты находок с сервера: словарь лежит в
 * i18n-uz.js, поиск по нему — функция `uz()` ниже. Не переводится то, чего в
 * словаре нет: имена, ответы Actis и PDF, который собирает сервер.
 *
 * КАРАКАЛПАКСКИЙ — только обвязка. Переводится ОБВЯЗКА: кнопки, заголовки панелей,
 * названия вкладок, легенды, подписи управления. Клинический текст —
 * формулировки находок, план лечения, названия патологий и оговорки — остаётся
 * РУССКИМ, и это решение, а не недоделка:
 *
 *   * находки приходят с сервера уже собранными строками с числами и порогами
 *     («расстояние корень -> канал 1.2 мм, контакт <=0.5»), их перевод — это
 *     перевод медицинского заключения, а не интерфейса;
 *   * термин, переведённый неточно, в заключении опаснее непереведённого:
 *     врач читает диагноз, а не подпись кнопки;
 *   * документация клиники и план лечения ведутся на русском.
 *
 * Каракалпакский набран латиницей. ПЕРЕВОД ТРЕБУЕТ ВЫЧИТКИ НОСИТЕЛЕМ —
 * анатомические термины взяты по аналогии с казахским и узбекским, и часть из
 * них в клинике может звучать иначе. Заменять прямо в этом файле.
 */
(function () {
  const DICT = {
    kk: {
      // --- общее ---
      "Загрузить": "Júklew",
      "Примеры": "Mısallar",
      "Модель": "Model",
      "Сбросить вид": "Kóriniti qayta tiklew",
      "Кейс": "Jaǵday",
      "Пациент": "Nauqas",
      "Пациенты": "Nauqaslar",
      "Пациенты и исследования": "Nauqaslar hám tekseriwler",
      "Карточка пациента": "Nauqas kartochkası",
      "Журнал": "Jurnal",
      "Поиск по фамилии или номеру карты": "Familiya yamasa karta nomeri boyınsha izlew",
      "Новый пациент": "Jańa nauqas",
      "Фамилия": "Familiyası",
      "Имя": "Atı",
      "Год рождения": "Tuwılǵan jılı",
      "Номер карты": "Karta nomeri",
      "Заметка": "Belgi",
      "Отмена": "Biykar etiw",
      "Завести": "Qosıw",
      "Сохраняем…": "Saqlanbaqta…",
      "Все пациенты": "Barlıq nauqaslar",
      "Загрузить исследование": "Tekseriwdi júklew",
      "Новое исследование": "Jańa tekseriw",
      "Исследования": "Tekseriwler",
      // Фотопротокол. Термины взяты по аналогии с казахским и узбекским —
      // как и остальной словарь, требуют вычитки носителем.
      "Фотопротокол": "Fotoprotokol",
      "Лицо в покое": "Tınıshtaǵı bet",
      "Улыбка": "Jılmayıw",
      "Профиль": "Profil",
      "Прикус спереди": "Tislesiw aldınan",
      "Прикус справа": "Tislesiw oń jaqtan",
      "Прикус слева": "Tislesiw shep jaqtan",
      "Верхняя челюсть": "Joqarǵı jaq",
      "Нижняя челюсть": "Tómengi jaq",
      "Прочее": "Basqa",
      "Перетащите снимок или нажмите": "Súwretti súyreń yamasa basıń",
      "Загружаем…": "Júklenbekte…",
      "ещё": "taǵı",
      "Удалить снимок": "Súwretti óshiriw",
      "точно?": "anıq pa?",
      "снимок": "súwret",
      "снимка": "súwret",
      "снимков": "súwret",
      "снимков нет": "súwret joq",
      "Исследований пока нет": "Ele tekseriwler joq",
      "Что можно посчитать": "Nelerdi esaplaw múmkin",
      "Зубная карта": "Tis kartası",
      "находки со всех исследований": "barlıq tekseriwlerden tabılǵanlar",
      "есть находка": "tabılǵan bar",
      "зуб отсутствует": "tis joq",
      "Требует внимания": "Itibar talap etedi",
      "черновик": "jobası",
      "Собрать текстом": "Tekst retinde jıynaw",
      "Собираем…": "Jıynalmaqta…",
      "Сводка": "Juwmaq",
      "собрано моделью": "model jıynadı",
      "Противоречия между исследованиями": "Tekseriwler ortasındaǵı qarama-qarsılıqlar",
      "Чего не хватает для решения": "Sheshim ushın ne jetispeydi",
      "Загрузка…": "Júklenbekte…",
      "Обзор": "Sholıw",
      "Находки": "Tabılǵanları",
      "Находок нет": "Tabılǵan joq",
      "План лечения": "Emlew jobası",
      "Зубов": "Tisler",
      "с отметками": "belgili",
      "из": "ishinde",
      "находок": "tabılǵannan",
      "позиций в черновике": "jobadaǵı pozitsiyalar",
      "Показать все": "Barlıǵın kórsetiw",
      "на чём основано": "nege tiykarlanǵan",
      "свернуть": "jıynaw",
      "Считаем план…": "Joba esaplanbaqta…",
      "Плана нет: находок, ведущих к лечению, не найдено":
        "Joba joq: emlewge alıp baratuǵın tabılǵanlar tabılmadı",
      "Отброшено как не подтверждённое находками":
        "Tabılǵanlar menen tastıyıqlanbaǵanı ushın alıp taslandı",
      "Загрузить": "Júklew",
      "готово": "tayar",
      "считается": "esaplanbaqta",
      "в очереди": "gezekte",
      "загружено": "júklendi",
      "ошибка": "qátelik",
      "Готово": "Tayar",
      "Ошибка": "Qátelik",
      "Загрузка": "Júklenbekte",
      "Скачать отчёт": "Esabattı júklep alıw",
      "Отчёт": "Esabat",
      "Язык": "Til",
      // --- вкладки и панели ---
      "Находки": "Tabılǵanları",
      "План": "Joba",
      "План лечения": "Emlew jobası",
      "Срезы": "Kesimler",
      "Зубная карта": "Tis kartası",
      "Ручная проверка": "Qolda tekseriw",
      "Панорама": "Panorama",
      "Карточка зуба": "Tis kartochkası",
      // --- анатомия и слои ---
      "Челюсть": "Jaq",
      "Верхняя челюсть": "Joqarǵı jaq",
      "Нижняя челюсть": "Tómengi jaq",
      "Зубы": "Tisler",
      "Зуб": "Tis",
      "Нерв": "Nerv",
      "Пазухи": "Sinuslar",
      "Реставрации": "Restavraciyalar",
      "Дыхательные пути": "Demalıs jolları",
      "Десна": "Qızıl iyek",
      "Пульпа": "Pulpa",
      "Резцовый канал": "Kesiwshi kanal",
      "Язычный канал": "Til kanalı",
      // --- управление видом ---
      "Прозрачность": "Tunıqlıq",
      "Прозрачность десны": "Qızıl iyek tunıqlıǵı",
      "Блеск": "Jaltıraw",
      "Контакты": "Kontaktlar",
      "Раскраска": "Reńlew",
      "Естественная": "Tábiy",
      "Квадранты": "Kvadrantlar",
      "Скопировать ссылку на этот экран": "Bul ekranǵa siltemeni kóshiriw",
      "Интраоральный скан": "Awız ishi skanı",
      "Интеллектуальная диагностика панорамных снимков":
        "Panoramalıq súwretlerdi aqıllı diagnostikalaw",
      "Перетащите снимок сюда или нажмите для выбора":
        "Súwretti usı jerge taslań yamasa tańlaw ushın basıń",
      "Перетащите ZIP с DICOM-серией или файлы .dcm":
        "DICOM-seriyalı ZIP yamasa .dcm faylların taslań",
      "Или выберите пример из клинической базы DENTEX":
        "Yamasa DENTEX klinikalıq bazasınan mısal tańlań",
      "Или реальные снимки из нашей клиники":
        "Yamasa óz klinikamızdıń haqıyqıy súwretleri",
      "Или откройте готовый пример (без ожидания сегментации)":
        "Yamasa tayar mısaldı ashıń (segmentaciyanı kútpesten)",
      "Порог уверенности": "Isenimlilik shegi",
      "Сводка находок": "Tabılǵanlar juwmaǵı",
      "Найденные патологии": "Tabılǵan patologiyalar",
      "Находки и маршрут лечения": "Tabılǵanlar hám emlew baǵdarı",
      "← Новый снимок": "← Jańa súwret",
      "← Новый кейс": "← Jańa jaǵday",
      "Скопировать ссылку на этот кейс": "Bul jaǵdayǵa siltemeni kóshiriw",
      "Структуры": "Strukturalar",
      "Анализ ОПТГ за": "OPTG analizi",
      "доли секунды": "sekundtıń bólegi ishinde",
      "3D-анализ": "3D-analiz",
      "Нейросеть находит ретенированные зубы, кариес и периапикальные поражения и показывает их прямо на снимке": "Neyrotor retenirlengen tisler, kariyes hám periapikallıq zaqımlanıwlardı tabadı hám olardı súwrettiń ózinde kórsetedi",
      "Нейросеть сегментирует челюсти, зубы, нижний альвеолярный нерв и гайморовы пазухи — и строит интерактивную 3D-модель": "Neyrotor jaqlardı, tislerdi, tómengi alveolyar nervti hám gaymor sinuslardı bóledi hám interaktiv 3D-model quradı",
      "Панорамный снимок (ОПТГ) — нейросеть проанализирует его мгновенно":
        "Panoramalıq súwret (OPTG) — neyrotor onı tez arada analizleydi",
      "КЛКТ-исследование целиком — нейросеть выполнит сегментацию за 2–4 минуты":
        "Tolıq KLKT-tekseriwi — neyrotor segmentaciyanı 2–4 minutta orınlaydı",
      "Прозрачность кости и пазух": "Súyek hám sinuslar tunıqlıǵı",
      "Прозрачность зубов": "Tisler tunıqlıǵı",
      "Блеск зубов": "Tisler jaltıraǵı",
      "Карточка зуба": "Tis kartochkası",
      "Информация о кейсе": "Jaǵday haqqında maǵlıwmat",
      "3D-модель": "3D-model",
      "Панорама (ОПТГ)": "Panorama (OPTG)",
      "По зубам": "Tisler boyınsha",
      "Естественный": "Tábiy",
      "Показать": "Kórsetiw",
      "Скрыть": "Jasırıw",
      "Симметричная линия дуги": "Doganıń simmetriyalıq sızıǵı",
      "Челюсти и десна": "Jaqlar hám qızıl iyek",
      "Модель и слои": "Model hám qatlamlar",
      "Исходный скан": "Dáslepki skan",
      "Сегментация": "Segmentaciya",
      // --- роли врачей ---
      "Ортодонт": "Ortodont",
      "Ортопед": "Ortoped",
      "Хирург": "Xirurg",
      "Терапевт": "Terapevt",
      "Пародонтолог": "Parodontolog",
      "Гигиенист": "Gigienist",
      "Имплантолог": "Implantolog",
      // --- статусы проверки ---
      "Подтвердить": "Tastıyıqlaw",
      "Отклонить": "Biykarlaw",
      "Подписать": "Qol qoyıw",
      "Подписано": "Qol qoyılǵan",
      "Врач": "Shıpaker",
      "Проверено": "Tekserilgen",
    },
  };

  const KEY = "uiLang";
  /* Язык берётся из адреса, если он там указан: ссылку на экран врач
     пересылает целиком, и получатель должен увидеть тот же язык, а не свой
     прошлый выбор. Без параметра — прошлый выбор, по умолчанию русский. */
  const fromUrl = new URLSearchParams(location.search).get("lang");
  const KNOWN = ["ru", "kk", "uz"];
  let lang = KNOWN.indexOf(fromUrl) >= 0
    ? fromUrl : (localStorage.getItem(KEY) || "ru");
  if (window.I18N_UZ) DICT.uz = window.I18N_UZ;
  if (lang !== "ru" && !DICT[lang]) lang = "ru";   // словаря нет — не делаем вид
  if (fromUrl) localStorage.setItem(KEY, lang);

  /* ===== узбекский: поиск по словарю =====
     Половина текста на экране собрана из кусков и чисел («Корень 26 у дна
     пазухи: 0.2 мм»), поэтому точного совпадения мало. Порядок поиска: строка
     целиком, с числами вместо «#», без знаков по краям, затем по частям.
     Не нашлась хоть одна часть — возвращаем русский целиком: наполовину
     переведённая находка опаснее непереведённой. */
  const CYR = /[А-Яа-яЁё]/;
  // Список зубов через запятую — одно «число»: длина у него любая.
  const NUM = /\d+(?:[.,]\d+)?(?:, \d+)*/g;
  const squash = s => String(s).replace(/\s+/g, " ").trim();
  let uzMap = null;
  const uzCache = new Map();
  function uzLook(s) {
    if (!uzMap) {
      uzMap = new Map();
      for (const k in DICT.uz) uzMap.set(k.replace(NUM, "#"), DICT.uz[k]);
    }
    const v = uzMap.get(s.replace(NUM, "#"));
    if (v === undefined) return null;
    const nums = s.match(NUM) || [];
    if (/\{\d\}/.test(v)) return v.replace(/\{(\d)\}/g, (_, i) => nums[i - 1]);
    let i = 0;
    return v.replace(NUM, () => nums[i++]);
  }
  const SPLITS = [". ", " · ", ": ", "; ", " — ", ", ", " ("];
  function uzFind(s) {
    if (!CYR.test(s)) return s;
    const hit = uzLook(s);
    if (hit !== null) return hit;
    const card = /^карта (\S+)$/.exec(s);       // номер карты бывает с буквами
    if (card) return "karta " + card[1];
    // Знаки по краям («· найдено 5», «Загрузка…») в словаре не держим.
    const m = /^([^A-Za-zА-Яа-яЁё0-9«]*)(.*?)([^A-Za-zА-Яа-яЁё0-9»%³]*)$/.exec(s);
    if (m && m[2] && m[2] !== s) {
      const core = uzLook(m[2]);
      if (core !== null) return m[1] + core + m[3];
    }
    for (const sep of SPLITS) {
      const i = s.indexOf(sep);
      if (i <= 0) continue;
      const a = uzFind(s.slice(0, i));
      if (a === null) continue;
      const b = uzFind(s.slice(i + sep.length));
      if (b !== null) return a + sep + b;
    }
    return null;
  }
  function uz(s) {
    const k = squash(s);
    if (!uzCache.has(k)) {
      if (uzCache.size > 5000) uzCache.clear();
      uzCache.set(k, uzFind(k));
    }
    return uzCache.get(k);
  }

  function t(s) {
    if (lang === "ru") return s;
    if (lang === "uz") { const v = uz(s); return v === null ? s : v; }
    const d = DICT[lang];
    if (!d) return s;
    // Текст в разметке переносится по строкам, в словаре ключ записан одной
    // строкой: сравниваем по схлопнутым пробелам, иначе перенос в HTML молча
    // отключал бы перевод — и заметить это можно было бы только глазами.
    const v = d[String(s).replace(/\s+/g, " ").trim()];
    return v === undefined ? s : v;
  }

  /* Перевод разметки. Исходный русский держим в data-i18n-ru, иначе повторное
   * переключение переводило бы уже переведённый текст и портило его. */
  function apply(root) {
    (root || document).querySelectorAll("[data-i18n]").forEach(el => {
      // Обход страницы мог успеть раньше: тогда русский помнит он, а в узле
      // уже перевод, и назад на русский было бы не вернуться.
      const b = el.firstChild && was.get(el.firstChild);
      if (el.dataset.i18nRu === undefined)
        el.dataset.i18nRu = (b && b.text ? b.text[0] : el.textContent).trim();
      el.textContent = t(el.dataset.i18nRu);
    });
    (root || document).querySelectorAll("[data-i18n-title]").forEach(el => {
      const b = was.get(el);
      if (el.dataset.i18nTitleRu === undefined)
        el.dataset.i18nTitleRu = b && b.title ? b.title[0] : el.title;
      el.title = t(el.dataset.i18nTitleRu);
    });
    document.documentElement.lang = ({ kk: "kaa", uz: "uz" })[lang] || "ru";
    sweep(document.documentElement);
  }

  /* ===== узбекский: обход страницы =====
     Большая часть экрана рисуется из JS и меток data-i18n не несёт.
     Размечать её всю — тысяча правок, и каждая новая строка снова выпадала
     бы. Поэтому переводим сами текстовые узлы и следим за новыми. Исходный
     русский помним на узле: по нему возвращаемся назад и узнаём, что
     страница записала поверх новый текст. */
  const ATTRS = ["title", "placeholder", "aria-label"];
  const SKIP = /^(SCRIPT|STYLE|TEXTAREA)$/;
  const was = new WeakMap();         // узел -> { ключ: [русский, перевод] }
  function swap(node, key, cur, put) {
    const box = was.get(node) || {};
    const old = box[key];
    if (lang !== "uz") {
      if (old && old[1] === cur) put(old[0]);
      if (old) { delete box[key]; }
      return;
    }
    if (!cur || !CYR.test(cur)) return;
    const v = uz(cur);
    if (v === null || v === squash(cur)) return;
    const out = /^\s*/.exec(cur)[0] + v + /\s*$/.exec(cur)[0];
    box[key] = [cur, out];
    was.set(node, box);
    put(out);
  }
  function sweepText(n) {
    const p = n.parentElement;
    if (!p || SKIP.test(p.tagName)) return;
    // У <option> без value значением служит сам текст: фиксируем русский,
    // иначе на сервер ушёл бы перевод.
    if (p.tagName === "OPTION" && !p.hasAttribute("value")) p.setAttribute("value", p.text);
    swap(n, "text", n.data, v => { n.data = v; });
  }
  function sweepAttrs(el) {
    for (const a of ATTRS)
      if (el.hasAttribute(a)) swap(el, a, el.getAttribute(a), v => el.setAttribute(a, v));
  }
  function sweep(root) {
    if (root.nodeType === 3) return sweepText(root);
    if (root.nodeType !== 1 || SKIP.test(root.tagName) && root.tagName !== "TEXTAREA") return;
    sweepAttrs(root);
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
    while (w.nextNode()) {
      const n = w.currentNode;
      if (n.nodeType === 3) sweepText(n); else sweepAttrs(n);
    }
  }
  new MutationObserver(list => {
    if (lang !== "uz") return;
    for (const m of list) {
      if (m.type === "characterData") sweepText(m.target);
      else if (m.type === "attributes") sweepAttrs(m.target);
      else m.addedNodes.forEach(sweep);
    }
  }).observe(document.documentElement, {
    childList: true, subtree: true, characterData: true,
    attributes: true, attributeFilter: ATTRS });

  let setLang = function (v) {
    lang = DICT[v] ? v : "ru";
    localStorage.setItem(KEY, lang);
    apply();
    document.dispatchEvent(new CustomEvent("langchange", { detail: lang }));
  };

  /* Переключатель. Ставится в контейнер с id="lang-switch", если он есть на
   * странице; иначе интерфейс просто остаётся русским. */
  function mount() {
    const box = document.getElementById("lang-switch");
    if (box) {
      box.innerHTML = "";
      /* RU / UZ — решение по рынку: клиника работает на русском и
         узбекском.

         Каракалпакский словарь (DICT.kk) из файла НЕ УДАЛЁН: он написан и
         проверен, и переводится им обвязка, а не клинический текст.
         Включается адресом `?lang=kk` — так его можно показать, не ставя в
         шапку третью кнопку без перевода. */
      for (const [code, label] of [["ru", "RU"], ["uz", "UZ"]]) {
        const b = document.createElement("button");
        b.textContent = label;
        b.className = "lang-btn" + (code === lang ? " on" : "");
        b.onclick = () => {
          setLang(code);
          box.querySelectorAll("button").forEach(x =>
            x.classList.toggle("on", x.textContent === (lang === "ru" ? "RU" : "UZ")));
        };
        box.appendChild(b);
      }
    }
    apply();
  }

  /* Подписка на смену языка. Нужна Vue-страницам: они рисуют разметку сами,
     и подмена textContent по data-i18n там не работает — при первой же
     перерисовке перевод затирается. Такие страницы зовут t() прямо в шаблоне
     и перерисовываются по этому событию. */
  const listeners = new Set();
  function onChange(fn) { listeners.add(fn); return () => listeners.delete(fn); }
  const _setLang = setLang;
  setLang = function (v) {
    _setLang(v);
    for (const fn of listeners) { try { fn(lang); } catch (e) {} }
  };

  window.i18n = { t, apply, setLang, mount, onChange,
                  get lang() { return lang; } };
  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();

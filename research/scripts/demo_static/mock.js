/* Демо-картинки для вымышленных карточек.
 *
 * ЗАЧЕМ. Файлы снимков живут в data/, в репозиторий они не попадают, поэтому
 * на сервере у демо-пациента есть карточка и список исследований, а вместо
 * картинки пустая плитка. Здесь запасная картинка на этот случай.
 *
 * ГРАНИЦА. Только `is_example`: у настоящего пациента чужой снимок недопустим,
 * даже если его собственный потерян, — пустая плитка честнее. Настоящий файл
 * всегда важнее: сюда приходим, только когда сервер его не отдал.
 */
(function () {
  const COUNT = { opg: 13, periapical: 8, cbct: 8, ios: 10 };
  const FACE = ["face_rest", "face_smile", "profile"];
  const MOUTH = ["occ_front", "occ_right", "occ_left", "upper", "lower"];
  const CARD = /^NK-20(4[1-9]|5\d|60)$/;

  // Один и тот же снимок при каждом открытии, разные у соседних карточек.
  function hash(s) {
    let h = 0;
    for (const ch of String(s)) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
    return h;
  }

  /** Запасной снимок исследования. "" — запасного нет, остаётся плитка. */
  function study(s, p) {
    const n = COUNT[s && s.kind];
    if (!n || !p || !p.is_example) return "";
    return `/mock/${s.kind}-${hash(s.id) % n + 1}.jpg`;
  }

  /** Фотопротокол демо-карточки, в которой нет ни одного своего фото. */
  function photos(p) {
    const m = p && p.is_example && CARD.exec(p.card_no || "");
    if (!m) return [];
    const no = "20" + m[1], v = +m[1] % 4 + 1;
    const one = (slot, file) => ({ id: "mock-" + slot, slot, mock: true, url: `/mock/${file}.jpg` });
    return [...FACE.map(k => one(k, `${no}-${k}`)), ...MOUTH.map(k => one(k, `${k}-${v}`))];
  }

  window.actinaMock = { study, photos };
})();

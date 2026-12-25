/* Светлая и тёмная тема.
 *
 * Подключается в <head> ДО стилей страницы: атрибут data-theme должен стоять
 * к первой отрисовке, иначе тёмная тема мигает белым экраном.
 *
 * Пока врач не выбрал сам, тема берётся из системы и следует за ней. После
 * нажатия кнопки выбор живёт в localStorage. `?theme=dark|light` в адресе
 * нужен для показа и снимков экрана и сохранённый выбор не трогает.
 *
 * Обе темы есть на главной, у пациентов, в профиле и в разборе КЛКТ (цвета — в
 * app.css). Остальные экраны пока тёмные и этот файл не подключают.
 */
(function () {
  const KEY = "actina_theme";
  const root = document.documentElement;
  const sys = matchMedia("(prefers-color-scheme: dark)");
  const ok = v => (v === "dark" || v === "light") ? v : null;

  function saved() {
    try { return ok(localStorage.getItem(KEY)); } catch (e) { return null; }
  }

  function apply(v) {
    if (root.dataset.theme === v) return;
    root.dataset.theme = v;
    document.dispatchEvent(new CustomEvent("themechange", { detail: v }));
  }

  function toggle() {
    const v = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem(KEY, v); } catch (e) {}
    apply(v);
  }

  const fromUrl = ok(new URLSearchParams(location.search).get("theme"));
  apply(fromUrl || saved() || (sys.matches ? "dark" : "light"));
  sys.addEventListener("change", () => {
    if (!fromUrl && !saved()) apply(sys.matches ? "dark" : "light");
  });

  window.actinaTheme = { toggle, get value() { return root.dataset.theme; } };
})();

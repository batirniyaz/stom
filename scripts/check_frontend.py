"""Проверка фронта без браузера: синтаксис inline-скриптов и importmap.

Вся логика вьюера лежит в одном inline `<script type="module">` на полторы
сотни килобайт, а браузера для проверки в этом окружении нет. Поэтому
синтаксис проверяется node-ом по ВЫРЕЗАННОМУ из разметки скрипту.

Это уже ловило ошибку, которая стоила отдельного круга отладки: функция,
вставленная внутрь другой функции, не видна из места вызова — модуль падает
целиком, и симптом выглядит как пустая сцена вообще без ошибок. Глазами такое
не находится, а node находит за секунду.

Importmap проверяется как JSON отдельно: сломанная запятая в нём не роняет
разбор страницы, но three.js не грузится, и сцена остаётся пустой — симптом
тот же самый, причина другая.

    python scripts/check_frontend.py                  # все страницы проекта
    python scripts/check_frontend.py research/scripts/demo_static/index.html
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Папки со страницами. Отдельными файлами, а не маской по всему дереву:
# в research/ лежат ещё и выгрузки отчётов, их проверять нечего.
STATIC_DIRS = [
    "research/scripts/demo_static",
    "research/scripts/ios_static",
    "research/scripts/annotate_static",
    "research/scripts/canal_static",
]

SCRIPT_RE = re.compile(r"<script([^>]*)>(.*?)</script>", re.DOTALL | re.IGNORECASE)
TYPE_RE = re.compile(r"""\btype\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
SRC_RE = re.compile(r"""\bsrc\s*=\s*["']""", re.IGNORECASE)


def _line_of(text: str, offset: int) -> int:
    """Номер строки в файле по смещению — чтобы ошибка указывала на место."""
    return text.count("\n", 0, offset) + 1


def check_html(path: Path, node: str | None) -> list[str]:
    """Возвращает список ошибок. Пустой список — файл в порядке."""
    text = path.read_text(encoding="utf-8")
    errors: list[str] = []

    for m in SCRIPT_RE.finditer(text):
        attrs, body = m.group(1), m.group(2)
        line = _line_of(text, m.start())

        # Внешний скрипт: тела нет, проверять нечего.
        if SRC_RE.search(attrs):
            continue
        if not body.strip():
            continue

        kind = (TYPE_RE.search(attrs).group(1).lower()
                if TYPE_RE.search(attrs) else "text/javascript")

        if "json" in kind or kind == "importmap":
            try:
                json.loads(body)
            except json.JSONDecodeError as e:
                errors.append(f"{path}:{line}: {kind} — не разбирается как JSON: {e}")
            continue

        if node is None:
            continue  # node нет — об этом сказано один раз в main()

        # ТОЛЬКО через stdin: писать во временный файл нельзя, у скрипта
        # относительные импорты, и node стал бы искать их рядом с временным
        # файлом, а не рядом со страницей.
        mode = "module" if "module" in kind else "commonjs"
        r = subprocess.run(
            [node, f"--input-type={mode}", "--check"],
            input=body, text=True, encoding="utf-8",
            capture_output=True,
        )
        if r.returncode != 0:
            detail = (r.stderr or r.stdout).strip().splitlines()
            head = "\n    ".join(detail[:6]) if detail else "node вернул ошибку без текста"
            errors.append(f"{path}:{line}: синтаксис <script type={kind}>:\n    {head}")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path,
                    help="HTML-файлы; без аргументов — все страницы проекта")
    args = ap.parse_args()

    if args.files:
        files = [f if f.is_absolute() else ROOT / f for f in args.files]
    else:
        files = sorted(p for d in STATIC_DIRS for p in (ROOT / d).glob("*.html"))

    if not files:
        print("Нечего проверять: HTML-страницы не найдены")
        return 1

    node = shutil.which("node")
    if node is None:
        print("node не найден — проверяется только importmap, синтаксис скриптов "
              "пропущен. Поставь Node.js, чтобы проверка была полной.")

    failed = 0
    for path in files:
        if not path.is_file():
            print(f"НЕТ ФАЙЛА: {path}")
            failed += 1
            continue
        errors = check_html(path, node)
        if errors:
            failed += 1
            for e in errors:
                print(f"ОШИБКА {e}")
        else:
            print(f"ок       {path.relative_to(ROOT)}")

    if failed:
        print(f"\nПроблемы в {failed} файл(ах) из {len(files)}")
        return 1
    print(f"\nВсе {len(files)} страниц(ы) в порядке")
    return 0


if __name__ == "__main__":
    sys.exit(main())

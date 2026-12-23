"""Проверка, что в коммит не уехали данные пациентов, веса или ключи.

`.gitignore` закрывает ЭТО ЖЕ, и пока все работают на машине, где данные лежат
по штатным путям, его достаточно. Проверка нужна для другого случая: файл,
положенный мимо штатного пути. Снимок, скопированный в папку с фронтом «на
посмотреть», том, переименованный в `.bin`, выгрузка в корень репозитория —
всё это `.gitignore` пропускает, потому что он про пути, а не про содержимое.

Ошибка такого рода необратима: вычистить файл из истории можно, но он уже
ушёл всем, кто успел сделать fetch. Поэтому дешевле проверять на входе.

    python scripts/check_no_data.py файл1 файл2 ...
    git diff --name-only --diff-filter=AM origin/main...HEAD | \
        xargs python scripts/check_no_data.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Медицинские данные и веса по расширению. Снимок остаётся снимком, как бы
# ни называлась папка.
BAD_SUFFIXES = {
    ".pt": "веса модели",
    ".pth": "веса модели",
    ".mha": "том или маска КЛКТ",
    ".mhd": "том КЛКТ",
    ".nrrd": "том КЛКТ",
    ".nii": "том КЛКТ",
    ".dcm": "DICOM-срез",
    ".npz": "препроцессинг датасета",
    ".b2nd": "препроцессинг nnU-Net",
}

# Пути, которые закрыты .gitignore. Дубль намеренный: если кто-то правил
# .gitignore и ослабил правило, проверка всё равно сработает.
BAD_PATHS = [
    ("data/", "ключ API и база пациентов"),
    ("research/example/", "панорамы клиники"),
    ("research_3d/web_cases/", "кейсы КЛКТ пациентов"),
    ("research_ios/web_cases/", "сканы пациентов"),
    ("research_3d/canal_annotation/", "разметка каналов по снимкам клиники"),
    ("research_3d/inference_input/", "снимки на разбор"),
    ("research_3d/inference_output/", "маски по снимкам клиники"),
    ("research/datasets/annotation_sets/", "наборы разметки с панорамами"),
    ("research/datasets/clinic_", "вырезы зубов клиники"),
    ("patient_map.json", "соответствие «кейс -> ФИО и дата рождения»"),
]

# Ключи. Проверяется ЗНАЧЕНИЕ, а не имя переменной: имя `ANTHROPIC_API_KEY`
# законно встречается в SETUP.md и в коде, и падать на документации нельзя.
SECRET_RE = [
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"), "ключ Anthropic"),
    (re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"), "ключ OpenAI"),
    (re.compile(r"\bAIza[A-Za-z0-9_\-]{30,}\b"), "ключ Google"),
    (re.compile(r"(?i)\b[A-Z_]*API_KEY\s*=\s*['\"]?[A-Za-z0-9_\-]{16,}"), "значение API-ключа"),
    (re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"), "приватный ключ"),
]

MAX_MB = 10          # жёсткий лимит GitHub — 100 МБ на файл; 10 ловит задолго до
TEXT_SUFFIXES = {".py", ".js", ".html", ".css", ".md", ".json", ".yml", ".yaml",
                 ".txt", ".ps1", ".bat", ".cfg", ".ini", ".toml", ".env"}


def check(rel: str) -> list[str]:
    path = ROOT / rel
    problems: list[str] = []
    low = rel.replace("\\", "/").lower()

    suffix = Path(low).suffix
    if suffix in BAD_SUFFIXES:
        problems.append(f"{rel}: {BAD_SUFFIXES[suffix]} — в репозиторий не кладём")

    for frag, why in BAD_PATHS:
        if frag.lower() in low:
            problems.append(f"{rel}: {why} — путь закрыт .gitignore")
            break

    if not path.is_file():
        return problems        # файл удалён в этом же PR — проверять нечего

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_MB:
        problems.append(f"{rel}: {size_mb:.1f} МБ, больше лимита {MAX_MB} МБ. "
                        f"Большие файлы — в GitHub Releases, не в git")

    if suffix in TEXT_SUFFIXES and size_mb < 5:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return problems
        for rx, why in SECRET_RE:
            if rx.search(text):
                # Само значение НЕ печатаем: лог сборки виден всем, у кого есть
                # доступ к репозиторию, и утёкший ключ утечёт ещё раз.
                problems.append(f"{rel}: похоже на {why}. Ключи живут в "
                                f"data/secrets.env, он в .gitignore")
                break

    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="пути относительно корня репозитория")
    args = ap.parse_args()

    files = [f.strip() for f in args.files if f.strip()]
    if not files:
        print("Изменённых файлов нет — проверять нечего")
        return 0

    problems: list[str] = []
    for rel in files:
        problems.extend(check(rel))

    if problems:
        print("НЕЛЬЗЯ КОММИТИТЬ:\n")
        for p in problems:
            print(f"  {p}")
        print("\nЕсли файл попал случайно: git rm --cached <файл>, затем "
              "дописать путь в .gitignore.")
        return 1

    print(f"Проверено файлов: {len(files)}. Данных пациентов, весов и ключей нет.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

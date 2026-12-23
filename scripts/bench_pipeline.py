"""Замер конвейера КЛКТ по стадиям: время, пик видеопамяти, ядра, место.

Зачем. Для расчёта сервера нужно знать не «сколько считается кейс», а из чего
это время складывается: GPU-часть и CPU-часть масштабируются по-разному и
стоят разных денег. Записанные в CLAUDE.md числа получены в разное время,
разными способами и на разных версиях кода — здесь они снимаются одним
прогоном и сопоставимы между собой.

ЧТО МЕРЯЕТСЯ ОСОБЕННО. Доля ядер считается как отношение процессорного
времени процесса к настенному: `process_time` суммирует все потоки, поэтому
отношение 1.0 означает «одно ядро из 24 занято, остальные простаивают», а
8.0 — «работают восемь». Без этого числа нельзя сказать, упрётся ли машина в
ядра или в карту.

ПОБОЧНЫЕ ЗАПИСИ. `--inference` перезаписывает `mask_<модель>.mha`, `--mesh`
перезаписывает `mesh_<модель>.glb` в папке кейса. Содержимое то же самое при
той же `POSTPROC_VERSION`, но знать об этом надо. Без этих ключей замер
только читает.

    python scripts/bench_pipeline.py --case client5 --model sp
    python scripts/bench_pipeline.py --case client5 --case client4 --inference --mesh
    python scripts/bench_pipeline.py --case client5 --inference --cpu   # без GPU
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "scripts"))


def _mb(n: float) -> float:
    return round(n / (1024 * 1024), 1)


class Stage:
    """Замер одной стадии: настенное время, процессорное, пик RAM и видеопамяти."""

    def __init__(self, name: str, torch_mod=None, has_cuda: bool = False):
        self.name = name
        # ВАЖНО: флаг отдельно от is_available(). При CUDA_VISIBLE_DEVICES=''
        # torch отвечает is_available() == True при НУЛЕ устройств, и любой
        # вызов get_device_* падает «Invalid device id».
        self.torch = torch_mod if has_cuda else None
        self.result: dict = {"стадия": name}

    def __enter__(self):
        if self.torch is not None:
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()
        self.c0 = time.process_time()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.torch is not None:
            self.torch.cuda.synchronize()
        wall = time.perf_counter() - self.t0
        cpu = time.process_time() - self.c0
        self.result["секунд"] = round(wall, 1)
        self.result["ядер"] = round(cpu / wall, 1) if wall > 0.05 else None
        if self.torch is not None:
            # allocated — сколько реально нужно, reserved — сколько аллокатор
            # забрал под себя (он расширяется под объём карты). Для выбора
            # железа годится первое, второе его систематически завышает.
            self.result["видеопамять_нужно_МБ"] = _mb(self.torch.cuda.max_memory_allocated())
            self.result["видеопамять_резерв_МБ"] = _mb(self.torch.cuda.max_memory_reserved())
        if exc_type is not None:
            self.result["ошибка"] = f"{exc_type.__name__}: {exc}"
        return False        # исключение не глотаем


def force_cpu_predictor(cb, torch_mod, dev: str = "cpu") -> None:
    """Подменяет фабрику предиктора на CPU-вариант.

    ПОЧЕМУ НЕ ЧЕРЕЗ ОКРУЖЕНИЕ. В backend устройство зашито
    (`device=torch.device("cuda", 0)`), а `CUDA_VISIBLE_DEVICES=''` карту не
    прячет: пустая строка трактуется как «переменная не задана», и
    `tensor.to(cuda:0)` спокойно проходит. Замер «без GPU», сделанный так,
    молча считался на видеокарте и дал 75 с вместо честного числа — ровно та
    ошибка, которую в проекте уже ловили на подозрительно хорошем результате.

    Остальные параметры оставлены как в продакшене (`tile_step_size`,
    `use_mirroring`): иначе сравнение с GPU-прогоном было бы нечестным —
    зеркальная аугментация на инференсе умножает работу.
    """
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    cache: dict = {}

    def get_cpu_predictor(model: str, on_device: bool = True):
        if model in cache:
            return cache[model]
        p = nnUNetPredictor(
            tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
            perform_everything_on_device=False,
            device=torch_mod.device(dev),
            verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        p.initialize_from_trained_model_folder(
            str(cb.MODELS[model]), use_folds=(0,),
            checkpoint_name="checkpoint_best.pth")
        cache[model] = p
        return p

    cb.get_predictor = get_cpu_predictor


def bench_case(cb, case_id: str, model: str, args, torch_mod, has_cuda: bool) -> dict:
    out: dict = {"кейс": case_id, "модель": model, "стадии": []}

    c = cb.get_case(case_id)
    if c is None:
        out["ошибка"] = "кейс не найден"
        return out

    vol_path = c.get("volume")
    if vol_path and os.path.exists(vol_path):
        out["том_МБ"] = _mb(os.path.getsize(vol_path))
    out["форма"] = list(c.get("shape") or [])
    out["воксель"] = [round(x, 3) for x in (c.get("spacing") or [])]

    # Решение о месте сборки карты вероятностей — без запуска инференса.
    shape = tuple(c["shape"]) if c.get("shape") else None
    if shape:
        try:
            out["карта_вероятностей_на_GPU"] = bool(cb._fits_on_gpu(model, shape))
        except Exception as e:                                   # noqa: BLE001
            out["карта_вероятностей_на_GPU"] = f"не определено: {e}"

    # ── Инференс ────────────────────────────────────────────────────────────
    if args.inference:
        with Stage("инференс (nnU-Net)", torch_mod, has_cuda) as s:
            produced = cb._run_inference(c, model)
        out["стадии"].append(s.result)
        # Путь РЕГИСТРИРУЕМ в записи кейса. Обычно это делает вызывающий код в
        # demo_server, а напрямую вызванный _run_inference только пишет файл:
        # без регистрации следующая же стадия падает с «нет маски модели sp»,
        # хотя маска на диске лежит.
        if produced:
            c.setdefault("masks", {})[model] = str(produced)

    # Путь маски берём из записи кейса, а не собираем из имени. У примеров
    # `dir` нет вовсе, а `masks` — словарь «модель -> абсолютный путь», и у
    # разных моделей ОДНОГО кейса пути ведут в разные деревья: `sp` лежит в
    # web_cases рабочей копии, а `ours` и `pretrained` — в inference_output,
    # подключённом junction-ом к оригинальному дереву. Собранный из имени
    # путь молча увёл бы запись не туда.
    case_dir = Path(c.get("dir") or (cb.CASES_DIR / case_id))
    mask = Path((c.get("masks") or {}).get(model) or case_dir / f"mask_{model}.mha")
    out["маска"] = str(mask)
    if mask.is_file():
        out["маска_МБ"] = _mb(mask.stat().st_size)

    # ── Загрузка и фильтрация маски ─────────────────────────────────────────
    # Кэш сбрасываем, иначе второй и последующие замеры показали бы ноль.
    # Именно ключ, а не clear(): словарь читается по фиксированным ключам
    # (`_arr_cache["key"]`), и пустой словарь уронил бы чтение KeyError-ом.
    cb._arr_cache["key"] = None
    with Stage("загрузка тома + фильтрация маски", torch_mod, has_cuda) as s:
        vol, filt = cb._arrays_for(c, model)
    out["стадии"].append(s.result)
    out["том_в_памяти_МБ"] = _mb(vol.nbytes)
    out["маска_в_памяти_МБ"] = _mb(filt.nbytes)

    # ── Меш ─────────────────────────────────────────────────────────────────
    if args.mesh:
        with Stage("построение меша (GLB)", torch_mod, has_cuda) as s:
            cb.build_mesh(c, model)
        out["стадии"].append(s.result)
    glb = case_dir / f"mesh_{model}.glb"
    if glb.is_file():
        out["меш_МБ"] = _mb(glb.stat().st_size)

    # ── Находки ─────────────────────────────────────────────────────────────
    if args.findings:
        with Stage("находки (геометрия по маске)", torch_mod, has_cuda) as s:
            res = cb.compute_findings(c, model)
        out["стадии"].append(s.result)
        if isinstance(res, dict):
            out["находок"] = len(res.get("findings") or [])

    total = sum(st.get("секунд", 0) for st in out["стадии"])
    out["итого_секунд"] = round(total, 1)
    out["итого_минут"] = round(total / 60, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", action="append", default=[], help="кейс; можно несколько раз")
    ap.add_argument("--model", default="sp")
    ap.add_argument("--inference", action="store_true", help="мерить инференс (ПЕРЕЗАПИШЕТ маску)")
    ap.add_argument("--mesh", action="store_true", help="мерить меш (ПЕРЕЗАПИШЕТ GLB)")
    ap.add_argument("--no-findings", dest="findings", action="store_false",
                    help="не мерить находки (они самые долгие)")
    ap.add_argument("--cpu", action="store_true",
                    help="считать инференс на процессоре (подмена предиктора)")
    ap.add_argument("--off-device", action="store_true",
                    help="счёт на GPU, но карта вероятностей собирается на CPU "
                         "(режим для карт с малой видеопамятью)")
    ap.add_argument("--json", type=Path, help="куда сложить результат")
    args = ap.parse_args()

    if not args.case:
        ap.error("укажи хотя бы один --case")

    t_import = time.perf_counter()
    import cbct_backend as cb                      # noqa: E402
    import torch                                    # noqa: E402
    import_s = round(time.perf_counter() - t_import, 1)

    # Устройств, а не «доступности»: см. комментарий в Stage.__init__.
    has_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0

    if args.off_device:
        force_cpu_predictor(cb, torch, dev="cuda")
        print("Счёт на GPU, агрегация карты вероятностей на CPU")
    if args.cpu:
        force_cpu_predictor(cb, torch)
        has_cuda = False          # замеры видеопамяти в этом режиме бессмысленны
        print("Инференс принудительно на CPU (подмена фабрики предиктора)")

    env = {
        "импорт_backend_секунд": import_s,
        "CUDA": has_cuda,
        "GPU": torch.cuda.get_device_name(0) if has_cuda else None,
        "видеопамять_всего_МБ": (_mb(torch.cuda.get_device_properties(0).total_memory)
                                 if has_cuda else None),
        "ядер_в_системе": os.cpu_count(),
        "POSTPROC_VERSION": getattr(cb, "POSTPROC_VERSION", None),
    }
    print(json.dumps(env, ensure_ascii=False, indent=2))
    print()

    report = {"окружение": env, "кейсы": []}
    for case_id in args.case:
        print(f"── {case_id} / {args.model} " + "─" * 40)
        res = bench_case(cb, case_id, args.model, args, torch, has_cuda)
        report["кейсы"].append(res)
        for st in res.get("стадии", []):
            cores = st.get("ядер")
            vram = st.get("видеопамять_нужно_МБ")
            line = f"   {st['стадия']:38} {st.get('секунд', 0):8.1f} с"
            if cores is not None:
                line += f"   ядер {cores:5.1f}"
            if vram:
                line += f"   видеопамять {vram:8.1f} МБ"
            if st.get("видеопамять_резерв_МБ"):
                line += f" (резерв {st['видеопамять_резерв_МБ']:.0f})"
            if "ошибка" in st:
                line += f"   ОШИБКА {st['ошибка']}"
            print(line)
        print(f"   {'ИТОГО':38} {res.get('итого_секунд', 0):8.1f} с "
              f"({res.get('итого_минут', 0)} мин)")
        print()

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        print(f"JSON: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

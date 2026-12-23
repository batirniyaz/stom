# Выкатка: подтянуть main с GitHub в рабочее дерево.
#
# Запускается задачей планировщика раз в пару минут и почти всегда не делает
# ничего: сверил верхушку с сервером, они совпали, вышел молча. Лог пишется
# только когда что-то произошло или что-то помешало — иначе он за сутки
# распухнет до бесполезности.
#
# ЗАДАЧА РАБОТАЕТ ОТ ПОЛЬЗОВАТЕЛЯ, НЕ ОТ SYSTEM. Репозиторий приватный, а
# учётные данные git лежат в Credential Manager профиля пользователя
# (`credential.helper = manager`). У SYSTEM своего профиля с этой учёткой нет,
# и fetch молча падал бы на аутентификации.
#
#   powershell -ExecutionPolicy Bypass -File scripts\deploy_from_main.ps1
#   ... -Restart    перезапустить сервис, если менялся серверный код

param(
    [switch]$Restart
)

$ErrorActionPreference = 'Continue'   # НЕ Stop: git пишет в stderr штатно,
                                      # и под Stop любая строка прогресса
                                      # становится терминирующей ошибкой.

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$logDir = Join-Path $root 'data\logs'
$log = Join-Path $logDir 'deploy.log'

if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
}

function Write-Log([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Add-Content -Path $log -Value $line -Encoding utf8
    Write-Output $line
}

Set-Location $root

# ── Что на сервере ──────────────────────────────────────────────────────────
git fetch origin main --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Log "ОШИБКА: git fetch не прошёл (код $LASTEXITCODE). Если это аутентификация — задача запущена не от того пользователя."
    exit 1
}

$here = (git rev-parse HEAD).Trim()
$there = (git rev-parse origin/main).Trim()

if ($here -eq $there) {
    exit 0        # Ничего не изменилось. Молча, без строки в логе.
}

# ── Рабочее дерево должно быть чистым ───────────────────────────────────────
# Пулл поверх незакоммиченных правок либо откажется, либо смешает их с чужими.
# Оба исхода хуже, чем «ничего не делать и сказать об этом».
$dirty = @(git status --porcelain | Where-Object { $_ -notmatch '^\?\?' })
if ($dirty.Count -gt 0) {
    Write-Log "ПРОПУСК: в рабочем дереве $($dirty.Count) незакоммиченных файл(ов), выкатка не делается."
    foreach ($f in $dirty) { Write-Log "    $f" }
    Write-Log "    Закоммитить или убрать в git stash, иначе main не подтянется."
    exit 1
}

# ── История должна сходиться ────────────────────────────────────────────────
# --ff-only и проверка предка: если кто-то переписал main силой (force-push),
# сливать молча нельзя — потеряются либо их правки, либо наши.
git merge-base --is-ancestor HEAD origin/main
if ($LASTEXITCODE -ne 0) {
    Write-Log "ПРОПУСК: истории разошлись — локальный $($here.Substring(0,7)) не предок серверного $($there.Substring(0,7))."
    Write-Log "    Похоже на force-push в main. Разбирать руками, автоматически нельзя."
    exit 1
}

# ── Что меняется ────────────────────────────────────────────────────────────
$changed = @(git diff --name-only HEAD origin/main)

git merge --ff-only origin/main --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Log "ОШИБКА: merge --ff-only не прошёл (код $LASTEXITCODE)."
    exit 1
}

Write-Log "Выкачено $($here.Substring(0,7)) -> $($there.Substring(0,7)), файлов: $($changed.Count)"
foreach ($f in $changed) { Write-Log "    $f" }

# ── Нужен ли перезапуск ─────────────────────────────────────────────────────
# Статика отдаётся с диска на каждый запрос (StaticFiles в demo_server.py),
# поэтому правка вёрстки видна сразу и перезапуска НЕ требует. Серверный код
# перечитывается только при старте процесса.
$needRestart = @($changed | Where-Object {
    $_ -match '\.py$' -or $_ -match 'requirements\.txt$'
})

if ($needRestart.Count -eq 0) {
    Write-Log "Только статика и документация — перезапуск не нужен, изменения уже видны."
    exit 0
}

Write-Log "Менялся серверный код ($($needRestart.Count) файл(ов)) — нужен перезапуск."

if (-not $Restart) {
    # Намеренно НЕ перезапускаем сами: сервис поднимается около минуты с
    # прогревом моделей, и решать, можно ли сейчас уронить демо, должен
    # человек. Тем более что серверный код правим только мы.
    Write-Log "    Автоматически не перезапускаю. Вручную: Start-ScheduledTask -TaskName Actina (от администратора)."
    exit 0
}

Write-Log "Перезапуск по ключу -Restart..."
$proc = Get-NetTCPConnection -LocalPort 7871 -State Listen -ErrorAction SilentlyContinue
if ($proc) {
    Stop-Process -Id $proc.OwningProcess -Force -ErrorAction SilentlyContinue
    Write-Log "    процесс на :7871 остановлен (PID $($proc.OwningProcess))"
}
try {
    Start-ScheduledTask -TaskName 'Actina' -ErrorAction Stop
    Write-Log "    задача Actina запущена"
} catch {
    Write-Log "    НЕ УДАЛОСЬ запустить задачу Actina: $($_.Exception.Message)"
    Write-Log "    Задача принадлежит SYSTEM — запуск требует прав администратора."
    exit 1
}
exit 0

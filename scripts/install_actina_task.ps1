# Регистрирует автозапуск ТОЛЬКО Actina — до входа в систему.
#
# ЗАЧЕМ. Туннель Cloudflare и Docker на этой машине подняты службами, то есть
# стартуют при загрузке. Actina в автозапуске не стоит вовсе: после
# перезагрузки туннель отдаёт actina.aicenterkk.tech в пустоту, и снаружи
# адрес остаётся мёртвым, пока сервис не поднимут руками.
#
# ЧЕГО ЭТОТ СКРИПТ НЕ ДЕЛАЕТ. Он не трогает сервисы стоматологии — ни демо
# клиники (:7861), ни разметку (:7862, :7863), ни их автозапуск, ни туннель.
# Задача заводится одна, и запускает она один файл: start_actina.bat из этой
# же рабочей копии.
#
# ПОЧЕМУ ЗАДАЧА ПЛАНИРОВЩИКА, А НЕ СЛУЖБА. Python-сервер не умеет отвечать
# диспетчеру служб (SCM), поэтому службой его можно сделать только через
# обёртку вроде nssm — лишняя зависимость на машине. Задача с триггером «при
# загрузке» от имени SYSTEM даёт ровно то, что нужно: старт без входа в
# систему. Что этот путь на ЭТОЙ машине работает — проверено перезагрузкой
# 12.11: сервер на том же коде поднялся в нулевом сеансе, и CUDA в нём была
# доступна (замер записан в CLAUDE.md).
#
# ПОЧЕМУ КОМАНДЛЕТЫ, А НЕ schtasks.exe. Первая версия звала schtasks с `2>&1`
# и падала молча: в PowerShell 5.1 перенаправление stderr НАТИВНОЙ программы
# заворачивает каждую её строку в ошибку, а при $ErrorActionPreference='Stop'
# эта ошибка терминирующая. Задача не создавалась, а лог обрывался на строке
# перед вызовом — то есть сбой выглядел как «скрипт ничего не написал».
# Командлеты планировщика возвращают нормальные объекты и проверяются
# Get-ScheduledTask без прав администратора.
#
# ЗАПУСКАТЬ ОТ АДМИНИСТРАТОРА. Задача от имени SYSTEM иначе не создаётся.
# Весь ход пишется в лог-файл: окно, поднятое через UAC, не видно ни одному
# инструменту, и из-за этого прошлая попытка выглядела как «ничего не
# происходит» (записано в CLAUDE.md).

$ErrorActionPreference = 'Stop'

# Скрипт лежит в scripts\, а запускает соседний файл и пишет в data\logs\ на
# уровень выше.
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$name = 'Actina'
$run  = Join-Path $root 'scripts\start_actina.bat'
$log  = Join-Path $root 'data\logs\actina_task.log'

# ЗАДЕРЖКА 60 СЕКУНД. Сразу после загрузки диск занят собственным стартом
# Windows, а драйвер видеокарты готов не в первую секунду; Actina же при
# старте читает около четверти гигабайта весов YOLO. Минута запаса ничего не
# стоит — в этот момент никто не ждёт. Сети она не ждёт намеренно: сервис
# слушает 127.0.0.1, наружу его отдаёт отдельная служба туннеля.
$delay = 'PT60S'

if (-not (Test-Path (Split-Path $log))) {
  New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
}

function Say([string]$text) {
  Write-Host $text
  Add-Content -Path $log -Value $text -Encoding UTF8
}

Set-Content -Path $log -Value ("==== " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) -Encoding UTF8

$me = New-Object Security.Principal.WindowsPrincipal(
        [Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
  Say '[!!] Нет прав администратора. Правый клик по install_actina_task.bat -> запуск от имени администратора.'
  exit 1
}

# Проверяем наличие САМОГО СКРИПТА, а не задачи: задача, ссылающаяся на
# несуществующий файл, создаётся молча и падает только при загрузке — то есть
# отказ обнаружится через недели, снаружи и без объяснения.
if (-not (Test-Path $run)) {
  Say ("[!!] Нет файла " + $run + " — задача не создана")
  exit 1
}

try {
  $action = New-ScheduledTaskAction -Execute $run -WorkingDirectory $root

  $trigger = New-ScheduledTaskTrigger -AtStartup
  $trigger.Delay = $delay

  # LogonType ServiceAccount — без него SYSTEM требует пароль, которого нет.
  $principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' `
                 -LogonType ServiceAccount -RunLevel Highest

  # Настройки против тихого неисполнения. По умолчанию планировщик не
  # запускает задачу на батарее и снимает её, если машина на неё перешла:
  # на десктопе это не нужно, а на мини-ПК с ИБП привело бы к отказу, который
  # ничем себя не проявляет. StartWhenAvailable — догнать пропущенный запуск,
  # если загрузка пришлась на момент, когда планировщик был занят.
  $settings = New-ScheduledTaskSettingsSet `
                -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
                -StartWhenAvailable `
                -MultipleInstances IgnoreNew `
                -ExecutionTimeLimit ([TimeSpan]::Zero)

  # -Force перезаписывает существующую задачу: скрипт обязан быть повторяемым,
  # иначе после правки задержки задачу придётся удалять руками.
  Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings `
    -Description 'Actina (:7871) из рабочей копии D:\code\dbc\stomadent-exp. Сервисы клиники не затрагивает.' `
    -Force | Out-Null

  Say ("[ +] Задача " + $name + " создана: " + $run)
}
catch {
  Say ("[!!] Не удалось создать задачу: " + $_.Exception.Message)
  Say ("Лог: " + $log)
  exit 1
}

# Перечитываем задачу из планировщика, а не рапортуем об успехе по факту
# отсутствия исключения: сверять надо то, что он действительно записал.
$t = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
if (-not $t) {
  Say '[!!] Задача не найдена после создания — автозапуск НЕ настроен.'
  exit 1
}

Say ''
Say '==== что зарегистрировано ===='
Say ('Имя:       ' + $t.TaskName)
Say ('Состояние: ' + $t.State)
Say ('От имени:  ' + $t.Principal.UserId + ', уровень ' + $t.Principal.RunLevel)
Say ('Триггер:   при загрузке, задержка ' + $t.Triggers[0].Delay)
Say ('Действие:  ' + $t.Actions[0].Execute)

Say ''
Say ("Лог: " + $log)
Say ''
Say 'ПРОВЕРЯТЬ НЕ ВХОДЯ В СИСТЕМУ: перезагрузить машину и открыть'
Say 'https://actina.aicenterkk.tech/cbct с телефона. Вход в учётную запись'
Say 'поднимает сервисы своим путём и замаскировал бы отказ задачи.'

# Регистрация задачи выкатки: раз в 2 минуты подтягивать main с GitHub.
#
# ОТ ПОЛЬЗОВАТЕЛЯ, НЕ ОТ SYSTEM, и только при выполненном входе в систему.
# Причина не в удобстве: репозиторий приватный, `credential.helper = manager`,
# и учётные данные git лежат в Credential Manager профиля пользователя. У
# SYSTEM этой учётки нет — fetch падал бы на аутентификации, а в логе задачи
# это выглядело бы как «отработала успешно».
#
# Поэтому прав администратора здесь НЕ требуется, в отличие от install_actina_task.ps1.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_deploy_task.ps1
#   ... -Remove    снять задачу

param(
    [switch]$Remove
)

$ErrorActionPreference = 'Continue'

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$name = 'ActinaDeploy'
$script = Join-Path $root 'scripts\deploy_from_main.ps1'
$minutes = 2

if ($Remove) {
    try {
        Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction Stop
        Write-Output "Задача $name снята."
    } catch {
        Write-Output "Снять не удалось: $($_.Exception.Message)"
        exit 1
    }
    exit 0
}

# Задача, ссылающаяся на несуществующий файл, создаётся молча и падает только
# при срабатывании — проверяем сразу.
if (-not (Test-Path $script)) {
    Write-Output "НЕТ ФАЙЛА: $script"
    exit 1
}

# Запуск через wscript, а НЕ напрямую powershell.exe: планировщик не умеет
# прятать окно консоли, и -WindowStyle Hidden всё равно даёт вспышку окна
# каждые две минуты. Обёртка стартует процесс скрытым с самого начала и
# возвращает его код выхода, поэтому LastTaskResult остаётся осмысленным.
$hidden = Join-Path $PSScriptRoot 'deploy_hidden.vbs'
if (-not (Test-Path $hidden)) {
    Write-Host "НЕ НАЙДЕН: $hidden" -ForegroundColor Red
    exit 1
}
$action = New-ScheduledTaskAction `
    -Execute 'wscript.exe' `
    -Argument "`"$hidden`"" `
    -WorkingDirectory $root

# Триггер: при входе в систему, дальше повтор каждые $minutes бессрочно.
# Повторение задаётся через вспомогательный -Once триггер: у -AtLogOn своего
# параметра повторения нет.
#
# -User ОБЯЗАТЕЛЕН. Без него -AtLogOn означает «при входе ЛЮБОГО
# пользователя», а такая задача затрагивает чужие сеансы и регистрируется
# только с правами администратора — Register-ScheduledTask отвечает
# «Access is denied», ничего не поясняя. Нам нужен вход конкретного
# пользователя, так что ограничение здесь и по смыслу верное.
$atLogon = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$now = New-ScheduledTaskTrigger -Once -At (Get-Date) `
    -RepetitionInterval (New-TimeSpan -Minutes $minutes)
$atLogon.Repetition = $now.Repetition

# ДВА триггера, и второй обязателен. Триггер «при входе» активирует повтор
# только в момент входа, а он к моменту установки уже прошёл: задача
# создавалась в уже открытом сеансе, и «Следующий запуск» оставался ПУСТЫМ —
# цикл не начался бы до следующего входа в систему. Проверено на первой
# установке. Триггер -Once со временем старта «сейчас» запускает повтор
# немедленно, а -AtLogOn подхватывает его после перезагрузки.
$trigger = @($atLogon, $now)

# Interactive: задача идёт от текущего пользователя и только когда он вошёл —
# иначе не будет доступа к Credential Manager (см. шапку файла).
$principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Limited

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 10)

try {
    Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger `
        -Principal $principal -Settings $settings `
        -Description "Выкатка Actina: раз в $minutes мин подтягивает main из github.com/batirniyaz/stom в $root. Перезапуск сервиса НЕ делает." `
        -Force -ErrorAction Stop | Out-Null
} catch {
    Write-Output "НЕ СОЗДАНА: $($_.Exception.Message)"
    exit 1
}

# Не докладываем об успехе по отсутствию исключения — перечитываем задачу.
$task = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
if ($null -eq $task) {
    Write-Output "НЕ СОЗДАНА: задача не читается после регистрации."
    exit 1
}

Write-Output "Задача $name создана."
Write-Output "  От имени: $($task.Principal.UserId), уровень $($task.Principal.RunLevel)"
Write-Output "  Повтор: каждые $minutes мин, начиная со входа в систему"
Write-Output "  Лог: $(Join-Path $root 'data\logs\deploy.log')"
Write-Output ""
Write-Output "Выкатка молчит, пока нечего делать. Она НЕ сработает, если в рабочем"
Write-Output "дереве есть незакоммиченные правки или если main переписан force-push-ем —"
Write-Output "в обоих случаях причина пишется в лог."
exit 0

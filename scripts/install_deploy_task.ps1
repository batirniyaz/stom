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

$action = New-ScheduledTaskAction `
    -Execute 'powershell.exe' `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$script`"" `
    -WorkingDirectory $root

# Триггер: при входе в систему, дальше повтор каждые $minutes бессрочно.
# Повторение задаётся через вспомогательный -Once триггер: у -AtLogOn своего
# параметра повторения нет.
$trigger = New-ScheduledTaskTrigger -AtLogOn
$helper = New-ScheduledTaskTrigger -Once -At (Get-Date) `
    -RepetitionInterval (New-TimeSpan -Minutes $minutes)
$trigger.Repetition = $helper.Repetition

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

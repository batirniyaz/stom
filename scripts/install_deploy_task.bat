@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_deploy_task.ps1" %*
echo.
pause

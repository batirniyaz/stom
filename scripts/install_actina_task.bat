@echo off
rem Actina - register the boot task so Actina (:7871) starts BEFORE anyone
rem logs in. Touches nothing else: the clinic services in D:\code\dbc\stomadent
rem and their own autostart are left exactly as they are.
rem
rem RUN AS ADMINISTRATOR: a task running as SYSTEM cannot be created otherwise.
rem
rem ASCII ONLY: cmd.exe reads .bat in the OEM codepage, and Russian text here
rem breaks command parsing itself (documented in CLAUDE.md). The Russian
rem explanation lives in install_actina_task.ps1 next to the logic.
rem
rem Progress is written to data\logs\actina_task.log as well as to the window:
rem an elevated console is invisible to tooling, which is exactly why an
rem earlier attempt looked like "nothing happens".

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_actina_task.ps1"
echo.
pause

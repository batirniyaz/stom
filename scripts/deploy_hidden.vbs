' Runs deploy_from_main.ps1 with no console window.
'
' Task Scheduler cannot hide it: powershell.exe -WindowStyle Hidden still
' flashes a window every time the task fires, which is every 2 minutes.
' WScript.Shell.Run with mode 0 starts the process hidden from the start.
'
' Comments are ASCII on purpose: wscript reads .vbs in the system codepage
' (cp1252 on this machine), so Russian text here would be mojibake.
' Rationale lives in docs/SERVER_SIZING.md and docs/TEAM_ACCESS.md.
Option Explicit
Dim fso, sh, here, ps1, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
here = fso.GetParentFolderName(WScript.ScriptFullName)
ps1 = fso.BuildPath(here, "deploy_from_main.ps1")
cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File """ & ps1 & """"
' True: wait, so the task's LastTaskResult reflects the deploy outcome.
WScript.Quit sh.Run(cmd, 0, True)

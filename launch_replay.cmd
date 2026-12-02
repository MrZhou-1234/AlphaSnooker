@echo off
setlocal
chcp 65001 >nul
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch_game.ps1" -Replay %*
set "REPLAY_STATUS=%ERRORLEVEL%"
if not "%REPLAY_STATUS%"=="0" pause
exit /b %REPLAY_STATUS%

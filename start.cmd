@echo off
setlocal
chcp 65001 >nul
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch_game.ps1" %*
set "GAME_STATUS=%ERRORLEVEL%"
if not "%GAME_STATUS%"=="0" pause
exit /b %GAME_STATUS%

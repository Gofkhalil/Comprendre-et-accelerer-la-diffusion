@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0DEMARRER.ps1" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo Le lancement a echoue. Voir le message ci-dessus.
pause
exit /b %RC%

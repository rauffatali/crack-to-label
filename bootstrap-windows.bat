@echo off
setlocal
cd /d "%~dp0"
echo MIIRAG / Crack-to-Label - Fresh Windows Setup
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap-windows.ps1"
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if "%EXIT_CODE%"=="0" (
  echo Setup finished successfully.
) else (
  echo Setup stopped with exit code %EXIT_CODE%.
)
echo.
pause
exit /b %EXIT_CODE%

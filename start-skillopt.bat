@echo off
setlocal

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\start_skillopt_official_webui.ps1"
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo SkillOpt official WebUI startup failed. See the error message above.
    pause
)

exit /b %EXIT_CODE%

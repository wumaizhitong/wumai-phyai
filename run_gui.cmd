@echo off
rem Start the wumai-phyai window on Windows; see run_gui.ps1 for the options.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_gui.ps1" %*
set rc=%errorlevel%
if not "%rc%"=="0" pause
exit /b %rc%

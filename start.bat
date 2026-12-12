@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\pythonw.exe (
  echo Voer eerst installeren.bat uit.
  pause
  exit /b 1
)
start "" .venv\Scripts\pythonw.exe -m verkeerstelling %*

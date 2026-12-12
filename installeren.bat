@echo off
rem Eenmalige installatie. Vereist Python 3.10 of nieuwer (python.org, vink "Add to PATH" aan).
cd /d "%~dp0"
py -3 -m venv .venv || python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Installatie klaar. Start het programma met start.bat
pause

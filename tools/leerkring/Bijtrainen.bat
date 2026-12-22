@echo off
rem Traint het voertuigklassenmodel bij op de trainingsbibliotheek en meet blind. Zie docs/leerkringloop.md.
rem Gebruik: Bijtrainen.bat [map van de bibliotheek] [extra opties voor bijtrainen.py]
rem De eerste keer wordt de trainingssoftware opgehaald (Python, PyTorch; ca. 5 GB) in
rem %LOCALAPPDATA%\Verkeerstelling\leerkring. Daarna start het trainen direct.
setlocal
set "WERK=%LOCALAPPDATA%\Verkeerstelling\leerkring"
set "HIER=%~dp0"
if not exist "%WERK%" mkdir "%WERK%"

rem De broncode van het programma: naast dit bestand (ontwikkelmap) of meegeleverd in de map bron.
set "BRON=%HIER%..\.."
if exist "%HIER%bron\tools\leerkring\bijtrainen.py" set "BRON=%HIER%bron"
if not exist "%BRON%\tools\leerkring\bijtrainen.py" (
  echo De trainingsscripts zijn niet gevonden bij %HIER%
  exit /b 1
)

set "UV=%WERK%\uv.exe"
if not exist "%UV%" (
  echo Hulpprogramma uv ophalen...
  curl -L -o "%WERK%\uv.zip" https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip || exit /b 1
  tar -xf "%WERK%\uv.zip" -C "%WERK%" || exit /b 1
  del "%WERK%\uv.zip"
)
if not exist "%WERK%\env\Scripts\python.exe" (
  echo Trainingssoftware installeren, eenmalig. Dit duurt enkele minuten...
  "%UV%" venv "%WERK%\env" --python 3.12 || exit /b 1
  rem LEERKRING_TORCH: de bron van PyTorch. Standaard de versie voor NVIDIA-videokaarten (CUDA 12).
  if "%LEERKRING_TORCH%"=="" set "LEERKRING_TORCH=https://download.pytorch.org/whl/cu126"
  "%UV%" pip install --python "%WERK%\env\Scripts\python.exe" torch torchvision --index-url %LEERKRING_TORCH% || goto :mislukt
  "%UV%" pip install --python "%WERK%\env\Scripts\python.exe" open_clip_torch onnx scikit-learn opencv-python-headless onnxruntime-directml numpy || goto :mislukt
)
set "BIB=%~1"
set "REST="
:opties
shift
if "%~1"=="" goto :start
set "REST=%REST% %1"
goto :opties
:start
if "%BIB%"=="" (
  "%WERK%\env\Scripts\python.exe" -u "%BRON%\tools\leerkring\bijtrainen.py"
) else (
  "%WERK%\env\Scripts\python.exe" -u "%BRON%\tools\leerkring\bijtrainen.py" --bibliotheek "%BIB%" %REST%
)
exit /b %ERRORLEVEL%

:mislukt
echo Installeren is niet gelukt. De halve installatie wordt weggehaald; probeer het daarna opnieuw.
rmdir /s /q "%WERK%\env"
exit /b 1

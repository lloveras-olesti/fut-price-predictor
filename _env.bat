@echo off
rem Crea el entorno virtual la primera vez. Lo llaman sync.bat y app.bat.
if exist "%~dp0.venv\.ready" exit /b 0
echo Preparando el entorno (solo la primera vez)...
python -m venv "%~dp0.venv" || exit /b 1
"%~dp0.venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -e "%~dp0." || exit /b 1
echo ok> "%~dp0.venv\.ready"

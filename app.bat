@echo off
rem Abre la interfaz en el navegador (solo en este equipo).
setlocal
cd /d "%~dp0"
call "%~dp0_env.bat" || (pause & exit /b 1)
".venv\Scripts\python.exe" -m streamlit run app.py

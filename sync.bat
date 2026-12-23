@echo off
rem Sincroniza una temporada: importa los CSV de data\inbox\<temporada>, limpia y reentrena.
rem Uso: sync.bat fc27   (sin argumento, la pregunta)
setlocal
cd /d "%~dp0"
set "SEASON=%~1"
if not defined SEASON set /p "SEASON=Temporada (por ejemplo fc27, o demo): "
call "%~dp0_env.bat" || goto :fail
".venv\Scripts\python.exe" -m futprice sync "%SEASON%" || goto :fail
echo.
echo Listo. Abre la interfaz con app.bat
if "%~1"=="" pause
exit /b 0
:fail
echo.
echo La sincronizacion no ha terminado: revisa el mensaje anterior.
if "%~1"=="" pause
exit /b 1

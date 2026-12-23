@echo off
rem Sincroniza una temporada: descarga las cartas y precios actuales, limpia y reentrena.
rem Uso: sync.bat fc27             (sin argumento, la pregunta)
rem      sync.bat fc27 --offline   (reentrena con la base local, sin gastar peticiones)
rem      sync.bat fc27 --full      (descarga o renueva todas las cartas)
setlocal
cd /d "%~dp0"
set "SEASON=%~1"
if not defined SEASON set /p "SEASON=Temporada (por ejemplo fc27, o demo): "
call "%~dp0_env.bat" || goto :fail
".venv\Scripts\python.exe" -m futprice sync "%SEASON%" %~2 || goto :fail
echo.
echo Listo. Abre la interfaz con app.bat
if "%~1"=="" pause
exit /b 0
:fail
echo.
echo La sincronizacion no ha terminado: revisa el mensaje anterior.
if "%~1"=="" pause
exit /b 1

@echo off
cd /d "%~dp0"
title Live Screen Stream - 8765

rem Pick an interpreter that actually has the deps. The first "python" on PATH
rem is often an old install that lacks cv2, so probe before using it.
set "PY="
for /d %%D in ("%USERPROFILE%\.workbuddy\binaries\python\versions\*") do (
  if not defined PY (
    if exist "%%~fD\python.exe" (
      "%%~fD\python.exe" -c "import cv2, ultralytics, flask" >nul 2>nul && set "PY=%%~fD\python.exe"
    )
  )
)
if not defined PY (
  python -c "import cv2, ultralytics, flask" >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo [ERROR] No Python with cv2 / ultralytics / flask found.
  echo Install them with: pip install -r requirements.txt
  pause
  exit /b 1
)
echo Using interpreter: %PY%

rem If port 8765 is already listening, just open the browser.
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul
if not errorlevel 1 (
  echo Service already running at http://127.0.0.1:8765
  start "" http://127.0.0.1:8765
  exit /b 0
)

rem Grab the LAN IP (192.168.10.x) so the banner shows a reachable URL.
set "LANIP="
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /c:"192.168.10."') do if not defined LANIP set "LANIP=%%a"
if defined LANIP set "LANIP=%LANIP: =%"

echo ============================================
echo   Live screen stream:
echo     local : http://127.0.0.1:8765
if defined LANIP echo     LAN   : http://%LANIP%:8765
echo   Close this window to stop the service.
echo ============================================
echo.

rem Wait ~5s for the server to boot, then open the browser.
rem Use ping instead of timeout: Git for Windows ships a GNU timeout.exe
rem that shadows the built-in and rejects the /t flag.
start "" /b cmd /c "ping -n 6 127.0.0.1 >nul & start http://127.0.0.1:8765"

"%PY%" server.py --port 8765 --host 0.0.0.0
echo.
echo Service stopped.
pause

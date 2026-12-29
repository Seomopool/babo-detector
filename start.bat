@echo off
cd /d "%~dp0"
echo Starting Babo Detector. Keep this window open while you use it.
start "" /b cmd /c "ping -n 3 127.0.0.1 >nul & start http://127.0.0.1:5000/"
python -m http.server 5000 --bind 127.0.0.1
pause

@echo off
cd /d "%~dp0"
echo Starting QUSEC-DYN & QFE-XGB GUI on http://127.0.0.1:5050 ...
start "" http://127.0.0.1:5050
python -m backend.app
pause

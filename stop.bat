@echo off
cd /d "%~dp0"
.venv\Scripts\python -m alphalab.web --stop
pause

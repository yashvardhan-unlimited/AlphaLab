@echo off
rem Runs in the background without a window. Messages go to logs\web.log and logs\engine.log.
cd /d "%~dp0"
start "" .venv\Scripts\pythonw.exe -m alphalab.web

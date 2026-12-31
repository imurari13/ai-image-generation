@echo off
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\ai-image-studio\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" app.py
pause

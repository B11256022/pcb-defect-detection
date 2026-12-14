@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" goto fail
if not exist "PCB_YOLO_30e_v1_results.zip" goto fail
".venv\Scripts\python.exe" -m pip install -r requirements-yolo.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" import_results.py
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo Check setup, result ZIP and messages above.
pause
exit /b 1

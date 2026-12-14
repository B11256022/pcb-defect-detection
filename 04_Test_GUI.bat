@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
if not exist ".venv\Scripts\python.exe" (
    echo Run 01_Setup.bat first.
    goto fail
)
".venv\Scripts\python.exe" test_gui.py
if errorlevel 1 goto fail
echo SUCCESS
pause
exit /b 0
:fail
echo ERROR - please check the message above. Keep this window open to review.
pause
exit /b 1

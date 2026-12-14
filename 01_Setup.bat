@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
if exist ".venv\Scripts\python.exe" goto install
py -3.13 -c "import sys" >nul 2>&1
if not errorlevel 1 (
    py -3.13 -m venv .venv
    goto install
)
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 (
    py -3.12 -m venv .venv
    goto install
)
python -c "import sys;assert sys.version_info[:2] in [(3,12),(3,13)]" >nul 2>&1
if errorlevel 1 (
    echo Install 64-bit Python 3.12 or 3.13 from python.org with PATH enabled.
    goto fail
)
python -m venv .venv
:install
if not exist ".venv\Scripts\python.exe" goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -c "import cv2,numpy,streamlit,matplotlib; print('OpenCV',cv2.__version__)"
if errorlevel 1 goto fail
".venv\Scripts\python.exe" verify.py
if errorlevel 1 goto fail
echo SUCCESS
pause
exit /b 0
:fail
echo ERROR - please check the message above. Keep this window open to review.
pause
exit /b 1

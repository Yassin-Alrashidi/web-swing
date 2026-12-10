@echo off
setlocal
cd /d "%~dp0"
title Web Swing

set "PYEXE="
where py >nul 2>nul && set "PYEXE=py -3"
if not defined PYEXE (
    where python >nul 2>nul && set "PYEXE=python"
)
if not defined PYEXE (
    echo.
    echo   Python is not installed, or it is not on PATH.
    echo   Install it from https://www.python.org/downloads/
    echo   and tick "Add python.exe to PATH" during setup.
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo First run: creating a local Python environment ^(one time only^)...
    %PYEXE% -m venv .venv
    if errorlevel 1 (
        echo Could not create the environment. Install Python 3.9 or newer and try again.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import cv2, mediapipe, keyboard, numpy" >nul 2>nul
if errorlevel 1 (
    echo Installing packages - this happens once and needs internet...
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --quiet --upgrade pip
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
    if errorlevel 1 (
        echo.
        echo   Package install failed. Check the internet connection and run this again.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" webswing.py %*
echo.
pause

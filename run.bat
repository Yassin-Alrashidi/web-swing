@echo off
setlocal
cd /d "%~dp0"
title Web Swing

rem This file only starts things. stage.py copies the app into an ASCII folder
rem (%LOCALAPPDATA%\WebSwing by default) because MediaPipe cannot read a path
rem with non-English characters in it, then runs it from there.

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

%PYEXE% "%~dp0stage.py" %*
echo.
rem always pause: the session summary is printed on the way out
pause

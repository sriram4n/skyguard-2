@echo off
setlocal enabledelayedexpansion
title SkyGuard

rem Always work from the folder this file lives in, not wherever it was launched from.
cd /d "%~dp0"

echo Starting SkyGuard...
echo.

rem --- find a usable Python -------------------------------------------------
set "PY_CMD="

rem The Python launcher (py.exe) ships with python.org installs and is the most reliable.
py -3 -c "import sys; sys.exit(0)" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3"

rem Fall back to python on PATH. The Microsoft Store stub answers to "python" but
rem cannot actually run code, so verify it before trusting it.
if not defined PY_CMD (
    python -c "import sys; sys.exit(0)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)

if not defined PY_CMD (
    echo ============================================================
    echo   Python was not found on this computer.
    echo.
    echo   Install Python 3.11 or newer from:
    echo       https://www.python.org/downloads/
    echo.
    echo   IMPORTANT: tick "Add python.exe to PATH" in the installer,
    echo   then run this file again.
    echo ============================================================
    echo.
    pause
    exit /b 1
)

rem --- hand over to the launcher -------------------------------------------
rem This script does its own pause below, so the launcher should not add one.
set "SKYGUARD_NO_PAUSE=1"
%PY_CMD% "%~dp0launcher.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo SkyGuard exited with code %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%

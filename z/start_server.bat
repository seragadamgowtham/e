@echo off
echo Starting GVPT Bus Tracker and Attendance System...
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python from https://python.org
    pause
    exit /b 1
)

REM Install dependencies if needed
echo Installing/updating dependencies...
pip install -r ../../requirements.txt

REM Start the server
echo Starting Flask server...
python start_server.py

pause

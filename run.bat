@echo off
title Data Redundancy Removal System Launcher
echo ==========================================================
echo       DATA REDUNDANCY REMOVAL SYSTEM LAUNCHER
echo ==========================================================
echo.
echo Starting local Python web server on port 8000...
echo.
echo Launching dashboard in your default browser...
start "" http://localhost:8000/
echo.
echo To stop the server, close this terminal window or press Ctrl+C.
echo.
python server.py
pause

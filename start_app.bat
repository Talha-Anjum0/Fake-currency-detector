@echo off
color 0A
echo ===================================================
echo     Fake Currency Detection System - Launcher
echo ===================================================
echo.

echo [1/2] Starting the AI Backend Server (FastAPI)...
start "AI Backend" cmd /k "python backend/main.py"

echo [2/2] Starting the Web Dashboard (Next.js)...
start "Web Dashboard" cmd /k "cd frontend && npm run dev"

echo.
echo ===================================================
echo Both servers are starting up in separate windows!
echo The dashboard will automatically be available at:
echo http://localhost:3000
echo ===================================================
echo.
pause

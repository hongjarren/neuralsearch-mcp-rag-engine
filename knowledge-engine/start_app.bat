@echo off
title NeuralSearch Enterprise - Launcher
echo ========================================================
echo   NeuralSearch Enterprise — Full-Stack Launcher
echo ========================================================
echo.

cd /d "%~dp0"

:: 1. Launch Backend on Port 8000 in a new window
echo [1/3] Starting FastAPI Backend on http://localhost:8000 ...
start "NeuralSearch Backend (Port 8000)" cmd /k "cd /d "%~dp0backend" && if exist venv (call venv\Scripts\activate.bat) else (python -m venv venv && call venv\Scripts\activate.bat && pip install -r requirements.txt) && python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload"

:: 2. Launch Frontend on Port 3000 in a new window
echo [2/3] Starting Frontend Server on http://localhost:3000 ...
start "NeuralSearch Frontend (Port 3000)" cmd /k "cd /d "%~dp0frontend" && python -m http.server 3000"

:: 3. Give servers 2 seconds to initialize, then launch the browser
echo [3/3] Opening browser at http://localhost:3000 ...
timeout /t 3 /nobreak >nul
start http://localhost:3000

echo.
echo ========================================================
echo   Both services are now running!
echo   - Frontend: http://localhost:3000
echo   - Backend:  http://localhost:8000
echo   - API Docs: http://localhost:8000/docs
echo ========================================================
echo.
exit

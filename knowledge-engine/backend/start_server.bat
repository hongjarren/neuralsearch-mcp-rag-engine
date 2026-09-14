@echo off
echo ================================================
echo  NeuralSearch - Enterprise Knowledge Engine
echo  Starting Backend Server
echo ================================================

cd /d "%~dp0"

:: Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.10+
    pause
    exit /b 1
)

:: Create and activate virtual environment if needed
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

:: Activate venv
call venv\Scripts\activate.bat

:: Install dependencies
echo Installing dependencies (this may take a few minutes on first run)...
pip install -r requirements.txt -q

:: Copy .env if not exists
if not exist ".env" (
    copy ".env.example" ".env"
    echo Created .env from template. Edit .env to add your OPENAI_API_KEY
)

echo.
echo Backend server starting on http://localhost:8000
echo API docs available at http://localhost:8000/docs
echo.
echo IMPORTANT: Open frontend/index.html in your browser after the server starts.
echo Then click "Seed KB" to initialize the knowledge base (downloads ~300MB models).
echo.

uvicorn main:app --host 0.0.0.0 --port 8000 --reload

pause

@echo off
setlocal

echo ===================================================
echo 🤖 Agentic AI Product Recommendation System
echo ===================================================

:: 1. Force kill any existing processes on project ports
echo [1/4] Clearing existing processes on ports 8085 and 8501...
powershell -Command "Stop-Process -Id (Get-NetTCPConnection -LocalPort 8085 -ErrorAction SilentlyContinue).OwningProcess -Force 2>$null"
powershell -Command "Stop-Process -Id (Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue).OwningProcess -Force 2>$null"

:: 2. Check virtual environment
if not exist "venv\Scripts\python.exe" (
    echo ❌ Error: Virtual environment not found. Please run 'python -m venv venv' and install requirements.
    pause
    exit /b 1
)

:: 3. Launch Backend
echo [2/4] Launching FastAPI Backend on port 8085...
start "Backend (FastAPI)" cmd /k "venv\Scripts\python.exe src\api\main.py"

echo [3/4] Waiting for backend to initialize...
timeout /t 5 /nobreak >nul

:: 4. Launch Frontend
echo [4/4] Launching Streamlit Frontend on port 8501...
start "Frontend (Streamlit)" cmd /k "venv\Scripts\streamlit.exe run src\ui\app.py"

echo.
echo ✅ All services started! 
echo - Backend: http://localhost:8085
echo - Frontend: http://localhost:8501
echo.
echo Use CTRL+C in the respective windows to stop services.
pause

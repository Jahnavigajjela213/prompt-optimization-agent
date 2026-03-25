@echo off
echo ===================================================
echo Starting Agentic AI Product Recommendation System...
echo ===================================================

echo [1/2] Launching FastAPI Backend on port 8085...
start "Backend (FastAPI)" cmd /k "venv\Scripts\python.exe src\api\main.py"

echo Waiting 3 seconds for backend to initialize...
timeout /t 3 /nobreak >nul

echo [2/2] Launching Streamlit Frontend...
start "Frontend (Streamlit)" cmd /k "venv\Scripts\streamlit.exe run src\ui\app.py"

echo All services started! You can close this window.

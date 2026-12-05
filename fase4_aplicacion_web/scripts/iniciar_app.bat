@echo off
rem Inicia la aplicacion web de ReciclaBot en http://localhost:8501
rem Si la API ya esta corriendo (iniciar_api.bat), la interfaz la consume; si no, levanta una integrada.
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
set TF_CPP_MIN_LOG_LEVEL=3
if "%RECICLABOT_API_URL%"=="" (
  curl -s -m 2 http://127.0.0.1:5000/health >nul 2>&1 && set RECICLABOT_API_URL=http://127.0.0.1:5000
)
python -m streamlit run app.py --server.address localhost --server.port 8501

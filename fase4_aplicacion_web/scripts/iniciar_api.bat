@echo off
rem Inicia la API REST de ReciclaBot en http://127.0.0.1:5000
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
set TF_CPP_MIN_LOG_LEVEL=3
python api.py %*

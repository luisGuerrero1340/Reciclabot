@echo off
rem Publica en internet un servicio local con un tunel rapido de Cloudflare (no requiere cuenta).
rem   iniciar_tunel.bat        -> publica la API  (puerto 5000)
rem   iniciar_tunel.bat 8501   -> publica la aplicacion web (puerto 8501)
rem La URL publica (https://....trycloudflare.com) aparece en la consola y cambia en cada ejecucion.
rem Instalar cloudflared una vez:  winget install --id Cloudflare.cloudflared
set PUERTO=%1
if "%PUERTO%"=="" set PUERTO=5000
cloudflared tunnel --url http://127.0.0.1:%PUERTO%

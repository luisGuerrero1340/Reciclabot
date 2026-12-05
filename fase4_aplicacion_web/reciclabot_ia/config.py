"""Configuración central de ReciclaBot: rutas, umbrales y límites de la aplicación."""
import os
from pathlib import Path

VERSION = '1.0.0'

# Rutas (relativas a este paquete, para que funcione igual en local y en Streamlit Community Cloud)
RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / 'datos'
MODELOS = RAIZ / 'modelos'
EVIDENCIAS = RAIZ / 'evidencias'
LOGS = Path(os.environ.get('RECICLABOT_LOGS', RAIZ / 'logs'))

CSV_INTENCIONES = DATOS / 'intenciones_final.csv'
CABEZA_VISUAL = MODELOS / 'cabeza_resnet50_trashnet.keras'
METRICAS_MODELOS = EVIDENCIAS / 'metricas_modelos.json'

# Componente textual (PLN)
UMBRAL_TEXTO = float(os.environ.get('RECICLABOT_UMBRAL_TEXTO', -0.10))   # puntaje SVM mínimo para aceptar una intención
#   (elegido en evaluacion/evaluar_chatbot.py con predicciones fuera de pliegue)
MAX_CARACTERES = 500

# Componente visual (CNN)
UMBRAL_ALTO = 0.80        # confianza a partir de la cual el agente responde sin pedir verificación
UMBRAL_IMAGEN = 0.60      # por debajo de este valor el agente pide otra foto o el material
TAMANO_IMAGEN = (224, 224)
MAX_MB = 5
EXTENSIONES = {'jpg', 'jpeg', 'png', 'webp'}

# API
PUERTO_API = int(os.environ.get('RECICLABOT_PUERTO_API', 5000))
TIMEOUT_CLIENTE = float(os.environ.get('RECICLABOT_TIMEOUT', 30))

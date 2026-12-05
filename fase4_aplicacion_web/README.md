# Fase 4 · Aplicación web, API REST y agente inteligente (proyecto final)

Versión final de ReciclaBot: una **aplicación web** (Streamlit) que consume una **API REST** (Flask) donde un
**agente inteligente híbrido** coordina el **chatbot de PLN** (Fase 2) y el **clasificador visual** (Fase 3).

![Arquitectura](docs/arquitectura_final.png)

- **URL pública:** *(pendiente: pegar aquí la URL de Streamlit Community Cloud)*
- **Guía de despliegue:** [DESPLIEGUE.md](DESPLIEGUE.md)

## Cómo ejecutarlo

```bat
cd fase4_aplicacion_web
pip install -r requirements.txt
streamlit run app.py              :: http://localhost:8501
```

Opcionalmente, con la API en un proceso aparte (como en producción):

```bat
python api.py                                   :: http://127.0.0.1:5000
set RECICLABOT_API_URL=http://127.0.0.1:5000
streamlit run app.py
```

En Windows también están `scripts\iniciar_api.bat`, `scripts\iniciar_app.bat` y `scripts\iniciar_tunel.bat`.

## Estructura

```
fase4_aplicacion_web/
├── app.py                    # interfaz web (Streamlit): chat, clasificador, guía, métricas, uso responsable, monitoreo
├── api.py                    # API REST (Flask + waitress)
├── reciclabot_ia/            # lógica de IA, independiente de la interfaz y de la API
│   ├── config.py             #   rutas, umbrales y límites
│   ├── conocimiento.py       #   base de conocimiento: respuestas, contenedores, advertencias
│   ├── texto.py              #   chatbot de PLN: preprocesamiento NLTK + TF-IDF (palabras y caracteres) + SVM
│   ├── vision.py             #   clasificador visual: ResNet50 + cabeza entrenada con TrashNet
│   ├── agente.py             #   agente híbrido: percepción → reglas reactivas → deliberación → acción + traza
│   ├── servicios.py          #   validación de entradas y servicios que expone la API
│   ├── monitoreo.py          #   contadores, latencias y registro JSON sin datos personales
│   └── cliente.py            #   cliente HTTP de la interfaz y API integrada
├── datos/                    # intenciones_final.csv (488 frases, 18 clases) y stopwords
├── modelos/                  # cabeza_resnet50_trashnet.keras
├── ejemplos/                 # fotos de ejemplo de TrashNet (licencia MIT)
├── evaluacion/               # scripts que generan las métricas de los modelos
├── pruebas/                  # pruebas unitarias, funcionales, de carga y de interfaz
├── evidencias/               # métricas, reportes de pruebas y capturas de pantalla
├── docs/                     # diagramas (arquitectura, agente, despliegue)
├── scripts/                  # arranque en Windows y túnel de Cloudflare
├── requirements.txt
└── DESPLIEGUE.md
```

## API REST

| Método y ruta | Entrada | Salida |
|---|---|---|
| `GET /health` | — | Estado del servicio, modelos cargados, límites y umbrales. |
| `POST /chatbot` | JSON `{"mensaje": "...", "contexto": {...}}` | Intención, respuesta, material, contenedor y traza. |
| `POST /predict-image` | `multipart/form-data` con `imagen` | Clase, confianza, probabilidades, contenedor y consejo. |
| `POST /agente` | JSON o `multipart` con `mensaje`, `imagen` y `contexto` (cualquiera de los dos primeros) | Decisión del agente: respuesta, acción, advertencia, traza y contexto actualizado. |
| `POST /feedback` | JSON `{"util": true}` | Registra la valoración de una respuesta. |
| `GET /metrics` | — | Solicitudes, errores, latencias (p50, p95) e intenciones y clases detectadas. |

Los errores siempre se devuelven en JSON: `{"ok": false, "error": "...", "codigo": 415, "id": "a1b2c3d4"}`
(400 entrada inválida, 404, 405, 413 archivo mayor de 5 MB, 415 formato no permitido, 422 imagen dañada, 500).

```bat
curl -X POST http://127.0.0.1:5000/chatbot -H "Content-Type: application/json" -d "{\"mensaje\": \"¿Dónde tiro las pilas?\"}"
curl -X POST http://127.0.0.1:5000/agente -F "imagen=@ejemplos/vidrio.jpg" -F "mensaje=¿Dónde tiro esto?"
```

## Agente inteligente híbrido

![Agente](docs/flujo_agente.png)

- **Capa reactiva:** R1 entrada vacía, R2 intenciones conversacionales, R3 pedir la foto, R4 advertencia de seguridad
  para residuos peligrosos (se aplica siempre).
- **Capa deliberativa:** fusiona el clasificador de intenciones con las palabras clave, compara el texto con la imagen,
  pondera la confianza del clasificador visual (alta ≥ 0.80, media ≥ 0.60) y usa la memoria de la conversación.
- **Acciones:** `responder`, `responder_con_cautela`, `pedir_aclaracion`, `pedir_foto` y `rechazar`.
- Cada respuesta incluye la **traza** de la decisión, visible en la interfaz («¿Cómo lo decidió el agente?»).

## Resultados

| Componente | Conjunto de prueba | Accuracy | Precisión | Recall | F1 macro |
|---|---|---|---|---|---|
| Chatbot de PLN + agente | 122 frases (18 clases) | 0.861 | 0.905 | 0.862 | 0.865 |
| Clasificador visual | 380 fotos de TrashNet (6 clases) | 0.887 | 0.890 | 0.855 | 0.868 |

- Chatbot: 24/24 frases nuevas del dominio, 6/8 con faltas de ortografía, 14/16 fuera de dominio rechazadas y 28/29
  consultas de la Fase 1.
- Visión: con confianza alta (84 % de las fotos) acierta 94.4 %; con confianza media (9.5 %) 63.9 % y el agente responde
  con cautela; con confianza baja (6.6 %) pide otra foto o el material.
- API en CPU: `/chatbot` 3 ms (p50), `/predict-image` 46 ms (p50); ~370 solicitudes de texto y ~25 imágenes por segundo;
  0 errores con 32 usuarios simultáneos.

## Pruebas

```bat
python -m unittest discover -s pruebas -v      :: 36 pruebas unitarias (agente, PLN y API)
python pruebas\probar_api.py                   :: 22 casos funcionales por HTTP
python pruebas\prueba_rendimiento.py           :: latencia y carga concurrente
python pruebas\prueba_interfaz.py              :: 16 casos de extremo a extremo en el navegador + capturas
python evaluacion\evaluar_chatbot.py           :: métricas del chatbot
python evaluacion\evaluar_vision.py            :: métricas del clasificador visual
```

Los resultados están en [`evidencias/`](evidencias/).

## Uso responsable

ReciclaBot es un prototipo educativo. Su información es orientativa y no sustituye las indicaciones de cada municipio.
Las fotos se procesan en memoria y no se guardan; el registro del servicio sólo conserva metadatos. El clasificador
visual reconoce 6 materiales fotografiados sobre fondo liso y puede equivocarse con fotos reales, por lo que muestra su
confianza, pide confirmación cuando duda y siempre agrega una advertencia para los residuos peligrosos.

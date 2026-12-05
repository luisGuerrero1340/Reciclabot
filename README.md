# ReciclaBot · Asistente inteligente para la separación de residuos

**Materia:** MBIA2602 · Desarrollo de aplicaciones con Inteligencia Artificial
**Estudiante:** Luis Angel Guerrero

ReciclaBot es un asistente conversacional que orienta a las personas sobre cómo separar correctamente los residuos domésticos (orgánicos, reciclables, no reciclables, de manejo especial y peligrosos), a dónde llevarlos y cómo generar menos basura. El proyecto se desarrolla por avances y cada uno tiene su propia carpeta.

> La información es orientativa. Las reglas de separación, los colores de los contenedores y los horarios de recolección dependen de cada municipio.

## Estructura del repositorio

```
ReciclaBot/
├── README.md
├── requirements.txt                   # dependencias de los notebooks (fases 1 a 3)
├── fase1_chatbot_reglas/              # Avance 1 · chatbot basado en reglas (semana 2)
│   ├── Proyecto_Fase1_ReciclaBot.ipynb
│   ├── reciclabot.py
│   ├── Evidencias_ReciclaBot.zip
│   └── evidencias/                    # 12 conversaciones de prueba (CSV y TXT)
├── fase2_clasificador_intenciones/    # Avance 2 · componente de PLN (semana 5)
│   ├── Proyecto_Fase2_ReciclaBot.ipynb
│   ├── reciclabot_v2.py
│   ├── Evidencias_Fase2_ReciclaBot.zip
│   ├── datos/intenciones_fase2.csv    # conjunto de datos textual (408 frases)
│   └── evidencias/                    # métricas, matriz de confusión, errores, comparaciones
└── fase3_clasificador_imagenes/       # componente visual del Avance 2 e integración multimodal
    ├── Proyecto_Fase3_ReciclaBot.ipynb
    ├── reciclabot_multimodal.py
    ├── Evidencias_Fase3_ReciclaBot.zip
    ├── modelos/cabeza_resnet50_trashnet.keras
    └── evidencias/                    # métricas, matriz de confusión, curvas, conversación multimodal
└── fase4_aplicacion_web/              # Proyecto final · aplicación web, API REST, agente y despliegue (semana 8)
    ├── app.py                         # interfaz web (Streamlit)
    ├── api.py                         # API REST (Flask)
    ├── reciclabot_ia/                 # chatbot de PLN, clasificador visual, agente, servicios y monitoreo
    ├── pruebas/  evaluacion/          # pruebas y evaluación de los modelos
    ├── evidencias/  docs/             # métricas, reportes, capturas y diagramas
    └── DESPLIEGUE.md                  # GitHub + Streamlit Community Cloud + Cloudflare Tunnel
```

| Fase | Contenido | Estado |
|---|---|---|
| **Fase 1** | Chatbot **basado en reglas** con Python 3.10+ y NLTK: 18 intenciones, base de conocimiento, motor de reglas (raíces + expresiones regulares) y 12 conversaciones de prueba (30/30 turnos). | Entregada |
| **Fase 2** | **Componente de PLN**: conjunto de datos de 408 frases (17 intenciones × 24), preprocesamiento con 4 técnicas, BoW/TF-IDF, Naive Bayes/SVM, evaluación, umbral de «desconocida» e integración del clasificador con el chatbot. La parte de imágenes queda pendiente para la Fase 3 por indicación del docente. | Entregada |
| **Fase 3** | **Componente visual del Avance 2** (pospuesto por indicación del docente): CNN ResNet50 con transferencia de aprendizaje sobre TrashNet (accuracy 0.887, F1 macro 0.868) e integración multimodal texto-imagen con `responder_multimodal`. Detalles en [`fase3_clasificador_imagenes/README.md`](fase3_clasificador_imagenes/README.md). | Implementada |
| **Fase 4** | **Proyecto final**: agente inteligente híbrido (reactivo + deliberativo) que coordina el chatbot y el clasificador visual, aplicación web en Streamlit, API REST en Flask, monitoreo, manejo de errores, pruebas y despliegue en la nube. Detalles en [`fase4_aplicacion_web/README.md`](fase4_aplicacion_web/README.md). | Implementada |

## Fase 1 · `fase1_chatbot_reglas/`

| Archivo | Descripción |
|---|---|
| `Proyecto_Fase1_ReciclaBot.ipynb` | Notebook de Colab: definición del problema, arquitectura conceptual, base de conocimiento, motor de reglas, 12 conversaciones de prueba y exportación de evidencias. |
| `reciclabot.py` | El mismo código como script. La Fase 2 lo importa para comparar el motor de reglas con el clasificador. |
| `evidencias/` y `Evidencias_ReciclaBot.zip` | Registro de las 12 conversaciones de prueba (`pruebas.csv`, `conversaciones.txt`). |

## Fase 2 · `fase2_clasificador_intenciones/`

| Archivo | Descripción |
|---|---|
| `Proyecto_Fase2_ReciclaBot.ipynb` | Notebook de Colab: recuperación y ajustes de la Fase 1, dataset de intenciones, preprocesamiento (tokenización, normalización, stopwords, stemming), comparación BoW/TF-IDF × Naive Bayes/SVM por validación cruzada, evaluación del modelo final, umbral de «desconocida», integración con el chatbot y comparación con la Fase 1. |
| `reciclabot_v2.py` | El mismo código como script; al ejecutarlo regenera `datos/`, `evidencias/` y `Evidencias_Fase2_ReciclaBot.zip`. |
| `datos/intenciones_fase2.csv` | Conjunto de datos textual (frase, intención). |
| `evidencias/` | `comparacion_modelos.csv`, `reporte_clasificacion.txt`, `matriz_confusion.png`, `errores_prueba.txt`, `comparacion_fase1_fase2.csv`, `conversacion_demo.txt` y `resultados.json`. |

**Resultados (semilla fija):** mejor combinación en validación cruzada de 5 pliegues: preprocesamiento propuesto + TF-IDF + SVM lineal, F1 macro 0.827 ± 0.042 (sin preprocesar 0.804; Naive Bayes entre 0.70 y 0.78). Conjunto de prueba (102 frases no vistas): accuracy 0.863 y F1 macro 0.860 con TF-IDF + SVM; 0.814 y 0.813 con Naive Bayes. Umbral de «desconocida» (−0.30): conserva el 90 % de los aciertos y rechaza 7 de 8 frases fuera de dominio. Las 12 conversaciones de la Fase 1: 30/30 con ambos motores; 17/17 frases nuevas del dominio. Limitación principal: intenciones de materiales con vocabulario compartido (`papel_carton` F1 0.46, `electronicos` recall 0.50) y nula tolerancia a errores ortográficos del modelo de palabras (1/4), que un TF-IDF de n-gramas de caracteres corrige (4/4, F1 0.840).

## Fase 3 · `fase3_clasificador_imagenes/`

| Archivo | Descripción |
|---|---|
| `Proyecto_Fase3_ReciclaBot.ipynb` | Notebook de Colab: TrashNet (2,527 fotos, 6 clases, partición 70/15/15), ResNet50 congelada + cabeza `Dense(6, softmax)`, evaluación con accuracy, precision, recall, F1 y matriz de confusión, y la función `responder_multimodal` que une el texto con la imagen. |
| `reciclabot_multimodal.py` | El mismo código como script. |
| `modelos/cabeza_resnet50_trashnet.keras` | Cabeza entrenada para reutilizar el modelo sin reentrenarlo. |
| `evidencias/` | Figuras, métricas, predicciones de prueba, conversación multimodal y `resultados_imagenes.json`. |

**Resultados (380 fotos de prueba):** accuracy 0.887, precision 0.890, recall 0.855 y F1 macro 0.868; 0.911 a nivel contenedor. La clase más débil es «basura» (recall 0.650). Con el umbral de confianza de 60 % el asistente pide aclaración en el 6.6 % de las fotos, pero 31 de los 43 errores ocurren con confianza alta.

## Cómo ejecutarlo

**En Google Colab (recomendado):** abre el notebook de la fase que quieras revisar y usa *Entorno de ejecución → Ejecutar todas*. Las Fases 1 y 2 no requieren GPU; para la Fase 3 conviene activar la GPU T4. Los notebooks de las Fases 2 y 3 clonan este repositorio automáticamente para reutilizar los componentes de las fases anteriores.

**En tu computadora:**

```bash
pip install -r requirements.txt
cd fase1_chatbot_reglas && python reciclabot.py                  # Fase 1: motor de reglas y 12 conversaciones
cd ../fase2_clasificador_intenciones && python reciclabot_v2.py  # Fase 2: entrena, evalúa y exporta evidencias
cd ../fase3_clasificador_imagenes && python reciclabot_multimodal.py   # Fase 3: CNN e integración multimodal
```

## Fase 4 · `fase4_aplicacion_web/` (proyecto final)

Aplicación publicada en <https://reciclabot.streamlit.app>. Para ejecutarla en local: `streamlit run fase4_aplicacion_web/app.py`. La interfaz consume la API REST (`/chatbot`, `/predict-image`, `/agente`, `/health`, `/metrics`), donde el agente híbrido decide cómo responder con el texto, la imagen y la memoria de la conversación. Incluye 36 pruebas unitarias, 22 casos funcionales de la API, pruebas de carga y 16 casos de interfaz de extremo a extremo.

**Resultados:** chatbot + agente accuracy 0.861 y F1 macro 0.865 (122 frases de prueba, 18 clases); clasificador visual accuracy 0.887 y F1 macro 0.868 (380 fotos). La API responde consultas de texto en 3 ms y fotos en 46 ms (mediana, CPU). Ver [`fase4_aplicacion_web/README.md`](fase4_aplicacion_web/README.md) y [`fase4_aplicacion_web/DESPLIEGUE.md`](fase4_aplicacion_web/DESPLIEGUE.md).

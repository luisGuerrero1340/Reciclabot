# Fase 3 · Clasificador de imágenes e integración multimodal

Componente visual del Avance 2, que por indicación del docente se pospuso de la entrega de la semana 5. Completa el asistente con una CNN que reconoce el material de un residuo en una fotografía y lo integra con el clasificador de intenciones de la Fase 2.

| Archivo | Descripción |
|---|---|
| `Proyecto_Fase3_ReciclaBot.ipynb` | Notebook de Colab (usar GPU T4): conjunto de imágenes, partición, ResNet50 con transferencia de aprendizaje, evaluación con las 5 evidencias, componente textual de la Fase 2, función `responder_multimodal` y conversación de demostración. |
| `reciclabot_multimodal.py` | El mismo código como script. |
| `evidencias/` | Ejemplos por clase, curvas de entrenamiento, matriz de confusión, errores con mayor confianza, reporte por clase, predicciones de prueba, conversación multimodal (PNG, TXT y fotos usadas) y `resultados_imagenes.json`. |
| `modelos/cabeza_resnet50_trashnet.keras` | Cabeza entrenada (12,294 parámetros). Junto con `ResNet50(weights='imagenet', include_top=False, pooling='avg')` reproduce el modelo sin reentrenar. |

## Cómo se construyó
- **Conjunto de imágenes:** TrashNet (Thung y Yang, 2016), 2,527 fotos en 6 clases: cartón, vidrio, metal, papel, plástico y basura no reciclable. Partición estratificada 70/15/15 (1,768 / 379 / 380) hecha antes del aumento de datos.
- **Modelo:** ResNet50 preentrenada en ImageNet y congelada (23.6 M parámetros) como extractor de un vector de 2,048 valores; cabeza nueva `Dropout(0.4)` + `Dense(6, softmax)`. Aumento con reflejo horizontal sólo en entrenamiento, pesos por clase, Adam y detención temprana.
- **Integración:** `responder_multimodal(texto, imagen)` procesa el texto con el clasificador TF-IDF + SVM de la Fase 2, clasifica la foto cuando se adjunta o se pide, y comunica el material, la confianza, el contenedor y un consejo. Si la confianza es menor a 60 % pide otra foto. Si el texto menciona un material distinto del de la foto, lo señala.

## Resultados (conjunto de prueba, 380 fotos)

| Métrica | Valor |
|---|---|
| Accuracy | 0.887 |
| Precision (macro) | 0.890 |
| Recall (macro) | 0.855 |
| F1-score (macro) | 0.868 |
| Accuracy a nivel contenedor | 0.911 |

- La clase más débil es «basura» (recall 0.650, F1 0.743). La confusión más frecuente es cartón → papel, que no cambia el contenedor.
- El 6.6 % de las fotos queda por debajo del umbral de confianza y el asistente pide aclaración. Con confianza de 60 % o más acierta el 91.3 %.
- Limitación principal: 31 de los 43 errores tienen confianza mayor a 60 %, y TrashNet sólo cubre 6 materiales fotografiados sobre fondo blanco.

## Cómo ejecutarlo

```bash
pip install -r ../requirements.txt
python reciclabot_multimodal.py
```

La primera ejecución descarga TrashNet y los pesos de ResNet50 y guarda una caché de características (`caracteristicas_resnet50.npz`). Esa caché y las imágenes descargadas están en `.gitignore`.

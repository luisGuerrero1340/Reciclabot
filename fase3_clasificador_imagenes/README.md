# Fase 3 · Clasificador de imágenes e integración multimodal (pendiente)

Por indicación del docente, el componente visual se desarrollará en el Avance 3. Plan definido en el Avance 2:

- **Conjunto de imágenes:** TrashNet (Thung y Yang, 2016): 2,527 fotografías en 6 clases (cartón, vidrio, metal, papel, plástico y basura no reciclable), partición estratificada 70/15/15 antes de cualquier aumento de datos.
- **Modelo:** CNN con transferencia de aprendizaje; base ResNet50 preentrenada en ImageNet (congelada) y cabeza densa con softmax de 6 salidas.
- **Evaluación:** accuracy, precision, recall, F1-score (macro) y matriz de confusión sobre el conjunto de prueba.
- **Integración:** la función `responder_v2` de la Fase 2 ya reconoce la intención `clasificar_imagen`; cuando exista una fotografía, invocará al clasificador visual y comunicará el material, la confianza y el contenedor usando la base de conocimiento.

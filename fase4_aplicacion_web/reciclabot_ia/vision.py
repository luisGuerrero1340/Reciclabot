"""Módulo de visión por computadora: ResNet50 (ImageNet, congelada) + cabeza entrenada con TrashNet (Fase 3).

El modelo se carga una sola vez y de forma perezosa (la primera vez que llega una imagen), porque importar
TensorFlow y construir ResNet50 tarda varios segundos. La imagen se procesa en memoria y nunca se guarda.
"""
import io
import threading
import time

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config
from .conocimiento import CLASES_VISUALES, CONTENEDOR, INFO_CLASE, NOMBRE


class ImagenInvalida(ValueError):
    """El contenido recibido no es una imagen que se pueda abrir."""


def abrir_imagen(contenido):
    """Bytes -> imagen PIL en RGB, respetando la orientación EXIF de las fotos de celular."""
    try:
        imagen = Image.open(io.BytesIO(contenido))
        imagen.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise ImagenInvalida('El archivo no es una imagen válida.') from error
    return ImageOps.exif_transpose(imagen).convert('RGB')


class ClasificadorVisual:
    """Servicio de inferencia del componente visual."""

    def __init__(self, ruta_cabeza=config.CABEZA_VISUAL):
        self.ruta_cabeza = ruta_cabeza
        self._modelo = None
        self._inferir = None
        self._candado = threading.Lock()
        self.segundos_carga = None

    @property
    def cargado(self):
        return self._modelo is not None

    def cargar(self):
        """Construye ResNet50 + cabeza y hace una inferencia de calentamiento."""
        with self._candado:
            if self._modelo is not None:
                return self
            inicio = time.perf_counter()
            import tensorflow as tf
            from tensorflow.keras import layers, models
            from tensorflow.keras.applications import ResNet50
            from tensorflow.keras.applications.resnet50 import preprocess_input

            base = ResNet50(weights='imagenet', include_top=False, input_shape=(*config.TAMANO_IMAGEN, 3), pooling='avg')
            base.trainable = False
            cabeza = models.load_model(self.ruta_cabeza)
            entrada = layers.Input((*config.TAMANO_IMAGEN, 3))
            modelo = models.Model(entrada, cabeza(base(entrada, training=False)), name='reciclabot_resnet50')

            @tf.function(input_signature=[tf.TensorSpec([None, None, 3], tf.uint8)])
            def inferir(pixeles):
                # mismo preprocesamiento que en el entrenamiento: redimensionar a 224x224 y preprocess_input
                x = tf.image.resize(tf.cast(pixeles, tf.float32), config.TAMANO_IMAGEN)
                return modelo(preprocess_input(x[tf.newaxis]), training=False)[0]

            inferir(tf.zeros([64, 64, 3], tf.uint8))            # calentamiento: traza el grafo
            self._modelo, self._inferir = modelo, inferir
            self.segundos_carga = time.perf_counter() - inicio
        return self

    def predecir(self, imagen):
        """Imagen PIL -> clase, confianza, probabilidades y la información de separación asociada."""
        if not self.cargado:
            self.cargar()
        inicio = time.perf_counter()
        pixeles = np.asarray(imagen.convert('RGB'), dtype=np.uint8)
        with self._candado:                                     # una inferencia a la vez (TensorFlow en CPU)
            p = self._inferir(pixeles).numpy().astype(float)
        return interpretar_probabilidades(p, round((time.perf_counter() - inicio) * 1000, 1))


def interpretar_probabilidades(p, tiempo_ms=None):
    """Probabilidades de las 6 clases -> clase, confianza, nivel y la información de separación asociada."""
    p = np.asarray(p, dtype=float)
    orden = np.argsort(p)[::-1]
    c1, c2 = int(orden[0]), int(orden[1])
    material = INFO_CLASE[c1]['material']
    return {
        'clase': CLASES_VISUALES[c1], 'indice': c1, 'confianza': round(float(p[c1]), 4),
        'segunda_clase': CLASES_VISUALES[c2], 'segunda_confianza': round(float(p[c2]), 4),
        'segundo_material': INFO_CLASE[c2]['material'],
        'probabilidades': {CLASES_VISUALES[i]: round(float(p[i]), 4) for i in range(len(p))},
        'material': material, 'material_nombre': NOMBRE[material], 'contenedor': CONTENEDOR[material],
        'consejo': INFO_CLASE[c1]['consejo'], 'nivel_confianza': nivel_confianza(float(p[c1])),
        'tiempo_ms': tiempo_ms,
    }


def nivel_confianza(p):
    """Tres niveles que el agente usa para decidir: alta (responde), media (responde con cautela), baja (pregunta)."""
    if p >= config.UMBRAL_ALTO:
        return 'alta'
    return 'media' if p >= config.UMBRAL_IMAGEN else 'baja'

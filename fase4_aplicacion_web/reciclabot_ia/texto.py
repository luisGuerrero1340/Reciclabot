"""Módulo de PLN: preprocesamiento, clasificador de intenciones y detector de materiales.

Preprocesamiento (Fase 2): tokenización, normalización, eliminación de stopwords y stemming con NLTK.
Clasificador final: TF-IDF de palabras (unigramas y bigramas sobre raíces) unido a TF-IDF de n-gramas de
caracteres (2 a 5, tolera faltas de ortografía) y una SVM lineal. Se entrena al iniciar el servicio con el
conjunto de datos `datos/intenciones_final.csv` (tarda menos de un segundo).
"""
import re
import time
import unicodedata

import numpy as np
import pandas as pd
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from . import config
from .conocimiento import CLAVES_MATERIAL, MATERIALES

_stemmer = SnowballStemmer('spanish')
_tokenizador = RegexpTokenizer(r'\w+')


def normalizar(texto):
    """Minúsculas, sin acentos y sin espacios repetidos."""
    texto = unicodedata.normalize('NFD', str(texto).lower().strip())
    texto = ''.join(c for c in texto if unicodedata.category(c) != 'Mn')
    return re.sub(r'\s+', ' ', texto)


STOPWORDS_COMPLETAS = {normalizar(p) for p in (config.DATOS / 'stopwords_es.txt').read_text(encoding='utf-8').split()}
CONSERVAR = {'como', 'donde', 'cuando', 'que', 'cual', 'por', 'para', 'no', 'hasta'}   # distinguen intenciones
STOPWORDS = STOPWORDS_COMPLETAS - CONSERVAR


def tokenizar(texto):
    return [normalizar(t) for t in _tokenizador.tokenize(str(texto).lower())]


def preprocesar(texto, stem=True, stopwords=STOPWORDS):
    """Tokenización + normalización + eliminación de stopwords + stemming (las 4 técnicas)."""
    tokens = [t for t in tokenizar(texto) if t not in stopwords]
    return ' '.join(_stemmer.stem(t) for t in tokens) if stem else ' '.join(tokens)


def preprocesar_sin_stem(texto):
    return preprocesar(texto, stem=False)


def construir_modelo(tipo='palabras+caracteres'):
    """Pipeline de representación + clasificador. `tipo`: 'palabras' (Fase 2) o 'palabras+caracteres' (final)."""
    palabras = TfidfVectorizer(preprocessor=preprocesar, ngram_range=(1, 2))
    if tipo == 'palabras':
        return make_pipeline(palabras, LinearSVC())
    caracteres = TfidfVectorizer(preprocessor=preprocesar_sin_stem, analyzer='char_wb', ngram_range=(2, 5))
    return make_pipeline(FeatureUnion([('palabras', palabras), ('caracteres', caracteres)]), LinearSVC())


def cargar_dataset(ruta=config.CSV_INTENCIONES):
    df = pd.read_csv(ruta, encoding='utf-8-sig')
    return df['frase'].astype(str).tolist(), df['intencion'].astype(str).tolist()


class ClasificadorIntenciones:
    """Servicio de inferencia del componente textual."""

    def __init__(self, ruta=config.CSV_INTENCIONES, umbral=config.UMBRAL_TEXTO, tipo='palabras+caracteres',
                 frases=None, etiquetas=None):
        inicio = time.perf_counter()
        if frases is None:
            frases, etiquetas = cargar_dataset(ruta)
        self.frases, self.etiquetas = list(frases), list(etiquetas)
        self.modelo = construir_modelo(tipo).fit(self.frases, self.etiquetas)
        self.umbral = umbral
        self.clases = list(self.modelo.classes_)
        self.segundos_entrenamiento = time.perf_counter() - inicio

    def predecir(self, texto):
        """Devuelve la intención, su puntaje y las tres intenciones más probables.

        La intención es «desconocida» si el puntaje no alcanza el umbral o si gana la clase de rechazo
        «fuera_dominio».
        """
        if not normalizar(texto):
            return {'intencion': 'vacio', 'intencion_modelo': 'vacio', 'puntaje': 0.0, 'aceptada': True,
                    'alternativas': []}
        puntajes = self.modelo.decision_function([texto])[0]
        orden = np.argsort(puntajes)[::-1]
        mejor = self.clases[orden[0]]
        aceptada = bool(puntajes[orden[0]] >= self.umbral and mejor != 'fuera_dominio')
        return {'intencion': mejor if aceptada else 'desconocida', 'intencion_modelo': mejor,
                'puntaje': round(float(puntajes[orden[0]]), 3), 'aceptada': aceptada,
                'alternativas': [{'intencion': self.clases[i], 'puntaje': round(float(puntajes[i]), 3)}
                                 for i in orden[:3]]}


# ---------------------------------------------------------------- Detector de materiales (palabras clave, Fase 1)
def _raices(frase):
    return [_stemmer.stem(t) for t in tokenizar(frase)]


_RAICES = {m: {_stemmer.stem(normalizar(c)) for c in claves if ' ' not in c} for m, claves in CLAVES_MATERIAL.items()}
_FRASES = {m: [_raices(c) for c in claves if ' ' in c] for m, claves in CLAVES_MATERIAL.items()}


def detectar_materiales(texto):
    """Materiales mencionados en el texto, ordenados por puntaje: [(material, puntos), ...].

    Cada raíz clave suma 1 punto y cada frase clave 2. Las palabras de una frase clave («papel higiénico»,
    «botella de vidrio») sólo cuentan para el material dueño de la frase, de modo que «papel higiénico» no
    cuenta además como papel.
    """
    raices_texto = _raices(texto)
    cadena = ' ' + ' '.join(raices_texto) + ' '
    puntos = {m: 0 for m in MATERIALES}
    duenos = {}                                             # raíz -> materiales dueños de una frase que la contiene
    for material, frases in _FRASES.items():
        for frase in frases:
            if ' ' + ' '.join(frase) + ' ' in cadena:
                puntos[material] += 2
                for r in frase:
                    duenos.setdefault(r, set()).add(material)
    contenido = {r for r, t in zip(raices_texto, tokenizar(texto)) if t not in STOPWORDS_COMPLETAS}
    for material in MATERIALES:
        puntos[material] += sum(1 for r in contenido & _RAICES[material]
                                if r not in duenos or material in duenos[r])
    return sorted(((m, p) for m, p in puntos.items() if p > 0), key=lambda x: -x[1])


def detectar_material(texto):
    """Material con mayor puntaje, o None si el texto no menciona ninguno."""
    materiales = detectar_materiales(texto)
    return materiales[0][0] if materiales else None

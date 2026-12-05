"""Capa de servicios de inferencia: valida las entradas, llama a los modelos y registra cada solicitud.

La usan la API REST (`api.py`) y, como respaldo, la aplicación Streamlit en modo directo. Los modelos se
crean una sola vez por proceso (el clasificador de intenciones al primer uso; la CNN al llegar la primera
imagen o con `precargar_vision()`).
"""
import functools
import json
import threading
import time
import uuid

from werkzeug.utils import secure_filename

from . import config
from .agente import Agente
from .conocimiento import MATERIALES
from .monitoreo import Monitor
from .texto import ClasificadorIntenciones
from .vision import ClasificadorVisual, ImagenInvalida, abrir_imagen


class ErrorServicio(Exception):
    """Error esperado (entrada inválida): se devuelve al cliente con su código HTTP."""

    def __init__(self, codigo, mensaje):
        super().__init__(mensaje)
        self.codigo, self.mensaje, self.id = codigo, mensaje, None


monitor = Monitor()
_candado = threading.Lock()
_texto = _vision = _agente = None


def clasificador_texto():
    global _texto
    with _candado:
        if _texto is None:
            _texto = ClasificadorIntenciones()
    return _texto


def clasificador_visual():
    global _vision
    with _candado:
        if _vision is None:
            _vision = ClasificadorVisual()
    return _vision


def agente():
    global _agente
    if _agente is None:
        modelo = clasificador_texto()
        with _candado:
            if _agente is None:
                _agente = Agente(modelo)
    return _agente


def precargar_vision():
    """Carga la CNN en segundo plano para que la primera imagen no pague el tiempo de arranque."""
    threading.Thread(target=lambda: clasificador_visual().cargar(), daemon=True, name='precarga-vision').start()


# ---------------------------------------------------------------- validación de entradas
def validar_mensaje(mensaje, obligatorio=True):
    mensaje = '' if mensaje is None else str(mensaje).strip()
    if obligatorio and not mensaje:
        raise ErrorServicio(400, "El campo 'mensaje' no puede estar vacío.")
    if len(mensaje) > config.MAX_CARACTERES:
        raise ErrorServicio(400, f'El mensaje supera {config.MAX_CARACTERES} caracteres.')
    return mensaje


def validar_imagen(nombre, contenido):
    """Comprueba nombre, extensión, tamaño y que el contenido sea realmente una imagen."""
    seguro = secure_filename(nombre or '')
    if '.' not in seguro or seguro.rsplit('.', 1)[1].lower() not in config.EXTENSIONES:
        raise ErrorServicio(415, 'Formato no permitido. Usa una imagen JPG, JPEG, PNG o WEBP.')
    if not contenido:
        raise ErrorServicio(400, 'El archivo de imagen está vacío.')
    if len(contenido) > config.MAX_MB * 1024 * 1024:
        raise ErrorServicio(413, f'La imagen supera el límite de {config.MAX_MB} MB.')
    try:
        return abrir_imagen(contenido)
    except ImagenInvalida:
        raise ErrorServicio(422, 'El archivo no es una imagen válida o está dañado.') from None


def leer_memoria(contexto):
    """Memoria de la conversación que envía el cliente (dict o cadena JSON). Sólo se aceptan claves conocidas."""
    if not contexto:
        return {}
    if isinstance(contexto, str):
        try:
            contexto = json.loads(contexto)
        except json.JSONDecodeError:
            raise ErrorServicio(400, "El campo 'contexto' no es JSON válido.") from None
    if not isinstance(contexto, dict):
        raise ErrorServicio(400, "El campo 'contexto' debe ser un objeto JSON.")
    material = contexto.get('ultimo_material')
    try:
        turnos = max(0, int(contexto.get('turnos') or 0))
    except (TypeError, ValueError):
        turnos = 0
    return {'ultimo_material': material if material in MATERIALES else None,
            'ultima_intencion': str(contexto.get('ultima_intencion') or '')[:40] or None, 'turnos': turnos}


# ---------------------------------------------------------------- monitoreo de cada servicio
def _monitoreado(endpoint):
    def decorador(funcion):
        @functools.wraps(funcion)
        def envoltura(*args, **kwargs):
            id_, inicio = uuid.uuid4().hex[:8], time.perf_counter()
            try:
                resultado = funcion(*args, **kwargs)
            except ErrorServicio as error:
                error.id = id_
                monitor.registrar(endpoint, _ms(inicio), 'error', error.codigo, id=id_, error=error.mensaje)
                raise
            except Exception as error:                       # fallo inesperado: se registra y se informa sin detalles
                monitor.registrar(endpoint, _ms(inicio), 'error', 500, id=id_, error=type(error).__name__)
                fallo = ErrorServicio(500, 'Ocurrió un error interno al procesar la solicitud. Intenta de nuevo.')
                fallo.id = id_
                raise fallo from error
            ms = _ms(inicio)
            vision = resultado.get('vision') or (resultado if 'clase' in resultado else {})
            monitor.registrar(endpoint, ms, id=id_, intencion=resultado.get('intencion'), accion=resultado.get('accion'),
                              clase=vision.get('clase'), confianza=vision.get('confianza'),
                              nivel_confianza=vision.get('nivel_confianza'))
            return {'ok': True, 'id': id_, **resultado, 'tiempo_ms': ms}
        return envoltura
    return decorador


def _ms(inicio):
    return round((time.perf_counter() - inicio) * 1000, 1)


# ---------------------------------------------------------------- servicios
@_monitoreado('/chatbot')
def chatbot(mensaje, contexto=None, **_):
    """Chatbot de PLN: texto -> intención -> respuesta (a través del agente, sin imagen)."""
    mensaje = validar_mensaje(mensaje)
    return _con_contexto(agente().decidir(mensaje, memoria=leer_memoria(contexto)))


@_monitoreado('/predict-image')
def clasificar_imagen(nombre, contenido, **_):
    """Clasificador visual: imagen -> clase, confianza, probabilidades y contenedor."""
    imagen = validar_imagen(nombre, contenido)
    resultado = clasificador_visual().predecir(imagen)
    resultado['aviso'] = ('Resultado orientativo de un modelo entrenado con 6 materiales fotografiados sobre fondo '
                          'blanco; verifica el material antes de separar.')
    return resultado


@_monitoreado('/agente')
def consultar_agente(mensaje='', nombre=None, contenido=None, contexto=None, **_):
    """Agente: coordina el chatbot y el clasificador visual según lo que envíe el usuario."""
    hay_imagen = contenido is not None
    mensaje = validar_mensaje(mensaje, obligatorio=not hay_imagen)
    memoria = leer_memoria(contexto)
    vision = clasificador_visual().predecir(validar_imagen(nombre, contenido)) if hay_imagen else None
    return _con_contexto(agente().decidir(mensaje, vision=vision, memoria=memoria))


def _con_contexto(decision):
    """La memoria actualizada viaja al cliente como «contexto»; el cliente la reenvía en el turno siguiente."""
    decision['contexto'] = decision.pop('memoria')
    return decision


def estado():
    """Estado del servicio para GET /health."""
    texto = _texto
    vision = _vision
    return {'ok': True, 'servicio': 'reciclabot-api', 'version': config.VERSION,
            'modelos': {'texto': {'cargado': texto is not None,
                                  'frases': len(texto.frases) if texto else None,
                                  'intenciones': len(texto.clases) if texto else None},
                        'vision': {'cargado': bool(vision and vision.cargado),
                                   'segundos_carga': round(vision.segundos_carga, 1) if vision and vision.segundos_carga else None}},
            'limites': {'max_mb': config.MAX_MB, 'max_caracteres': config.MAX_CARACTERES,
                        'extensiones': sorted(config.EXTENSIONES)},
            'umbrales': {'texto': config.UMBRAL_TEXTO, 'imagen_media': config.UMBRAL_IMAGEN,
                         'imagen_alta': config.UMBRAL_ALTO}}

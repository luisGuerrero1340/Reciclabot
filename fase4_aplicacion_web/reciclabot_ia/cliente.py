"""Cliente de los servicios de inferencia que usa la interfaz Streamlit.

`ClienteHTTP` habla con la API REST de Flask; `ClienteDirecto` llama a los mismos servicios dentro del
proceso y sólo se usa como último respaldo. Ambos devuelven los mismos diccionarios y convierten cualquier
fallo en `ErrorCliente`, con un mensaje pensado para mostrarse al usuario.
"""
import json
import socket
import threading
import time

import requests

from . import config

MENSAJES = {
    400: 'La solicitud no es válida: {detalle}',
    413: 'La imagen es demasiado grande: {detalle}',
    415: 'Ese tipo de archivo no se puede analizar: {detalle}',
    422: 'No pude abrir la imagen: {detalle} Prueba con otra foto.',
    500: 'El servicio tuvo un problema interno. Intenta de nuevo en unos segundos.',
}


class ErrorCliente(Exception):
    """Operación que no pudo completarse; `mensaje` es apto para mostrarse al usuario."""

    def __init__(self, mensaje, codigo=None, id_=None, recuperable=False):
        super().__init__(mensaje)
        self.mensaje, self.codigo, self.id, self.recuperable = mensaje, codigo, id_, recuperable


class ClienteHTTP:
    modo = 'api'

    def __init__(self, url, timeout=config.TIMEOUT_CLIENTE):
        self.url, self.timeout = url.rstrip('/'), timeout
        self._sesion = requests.Session()

    def _pedir(self, metodo, ruta, timeout=None, **kwargs):
        try:
            r = self._sesion.request(metodo, self.url + ruta, timeout=timeout or self.timeout, **kwargs)
        except requests.Timeout:
            raise ErrorCliente('El servicio de inferencia tardó demasiado en responder. Intenta de nuevo.',
                               recuperable=True) from None
        except requests.RequestException:
            raise ErrorCliente('No pude conectarme con el servicio de inferencia.', recuperable=True) from None
        try:
            datos = r.json()
        except ValueError:
            raise ErrorCliente(f'El servicio respondió algo inesperado (HTTP {r.status_code}).', r.status_code,
                               recuperable=r.status_code >= 500) from None
        if r.status_code >= 400 or not datos.get('ok', False):
            detalle = datos.get('error', 'error desconocido')
            plantilla = MENSAJES.get(r.status_code, 'No se pudo completar la operación: {detalle}')
            raise ErrorCliente(plantilla.format(detalle=detalle), r.status_code, datos.get('id'),
                               recuperable=r.status_code >= 500)
        return datos

    def salud(self, timeout=4):
        return self._pedir('GET', '/health', timeout=timeout)

    def metricas(self):
        return self._pedir('GET', '/metrics', timeout=6)

    def chatbot(self, mensaje, contexto=None):
        return self._pedir('POST', '/chatbot', json={'mensaje': mensaje, 'contexto': contexto or {}})

    def clasificar_imagen(self, nombre, contenido):
        return self._pedir('POST', '/predict-image', files={'imagen': (nombre, contenido)}, timeout=max(self.timeout, 90))

    def agente(self, mensaje='', nombre=None, contenido=None, contexto=None):
        datos = {'mensaje': mensaje or '', 'contexto': json.dumps(contexto or {})}
        if contenido is None:
            return self._pedir('POST', '/agente', json={'mensaje': mensaje or '', 'contexto': contexto or {}})
        return self._pedir('POST', '/agente', data=datos, files={'imagen': (nombre, contenido)},
                           timeout=max(self.timeout, 90))

    def valorar(self, id_, util):
        return self._pedir('POST', '/feedback', json={'id': id_, 'util': bool(util)}, timeout=6)


class ClienteDirecto:
    """Respaldo sin HTTP: llama a la capa de servicios dentro del mismo proceso."""
    modo, url = 'directo', None

    def _llamar(self, funcion, *args, **kwargs):
        from .servicios import ErrorServicio
        try:
            return funcion(*args, **kwargs)
        except ErrorServicio as error:
            plantilla = MENSAJES.get(error.codigo, 'No se pudo completar la operación: {detalle}')
            raise ErrorCliente(plantilla.format(detalle=error.mensaje), error.codigo, error.id) from None

    def salud(self, timeout=None):
        from . import servicios
        return servicios.estado()

    def metricas(self):
        from . import servicios
        return {'ok': True, **servicios.monitor.resumen()}

    def chatbot(self, mensaje, contexto=None):
        from . import servicios
        return self._llamar(servicios.chatbot, mensaje, contexto)

    def clasificar_imagen(self, nombre, contenido):
        from . import servicios
        return self._llamar(servicios.clasificar_imagen, nombre, contenido)

    def agente(self, mensaje='', nombre=None, contenido=None, contexto=None):
        from . import servicios
        return self._llamar(servicios.consultar_agente, mensaje, nombre, contenido, contexto)

    def valorar(self, id_, util):
        from . import servicios
        servicios.monitor.valorar(bool(util))
        return {'ok': True}


def _puerto_libre():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def iniciar_api_integrada(espera=20):
    """Levanta la API Flask en un hilo del mismo proceso y devuelve su URL local.

    Así la interfaz siempre consume la API REST, aunque no haya un servidor de API aparte (por ejemplo, en
    Streamlit Community Cloud). Devuelve None si el servidor no logra iniciar.
    """
    import api as modulo_api
    from . import servicios

    puerto = _puerto_libre()
    servicios.clasificador_texto()
    servicios.precargar_vision()
    threading.Thread(target=modulo_api.servir, kwargs={'puerto': puerto, 'hilos': 6}, daemon=True,
                     name='api-integrada').start()
    url = f'http://127.0.0.1:{puerto}'
    limite = time.time() + espera
    while time.time() < limite:
        try:
            if requests.get(url + '/health', timeout=1).ok:
                return url
        except requests.RequestException:
            time.sleep(0.2)
    return None

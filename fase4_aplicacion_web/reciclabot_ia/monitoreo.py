"""Monitoreo básico: contadores en memoria y registro de eventos en un archivo rotativo.

Por privacidad NO se registra el texto del usuario ni la imagen: sólo metadatos (endpoint, estado, latencia,
intención, clase, confianza y longitud del mensaje).
"""
import json
import logging
import threading
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler

import numpy as np

from . import config


class Monitor:
    def __init__(self, carpeta=config.LOGS):
        self._candado = threading.Lock()
        self.inicio = time.time()
        self.solicitudes = Counter()                       # por endpoint
        self.errores = Counter()                           # por endpoint
        self.codigos = Counter()                           # por código HTTP de error
        self.latencias = defaultdict(lambda: deque(maxlen=1000))
        self.intenciones, self.clases, self.acciones = Counter(), Counter(), Counter()
        self.niveles_confianza = Counter()
        self.valoraciones = Counter()
        self.ultimos_errores = deque(maxlen=20)
        self._log = logging.getLogger('reciclabot')
        self._log.setLevel(logging.INFO)
        self._log.propagate = False
        if not self._log.handlers:
            try:
                carpeta.mkdir(parents=True, exist_ok=True)
                manejador = RotatingFileHandler(carpeta / 'reciclabot.log', maxBytes=1_000_000, backupCount=3,
                                                encoding='utf-8')
            except OSError:                                  # sistema de archivos de sólo lectura
                manejador = logging.StreamHandler()
            manejador.setFormatter(logging.Formatter('%(message)s'))
            self._log.addHandler(manejador)

    def registrar(self, endpoint, ms, estado='ok', codigo=200, **campos):
        """Registra una solicitud atendida (estado 'ok' o 'error')."""
        with self._candado:
            self.solicitudes[endpoint] += 1
            self.latencias[endpoint].append(ms)
            if estado != 'ok':
                self.errores[endpoint] += 1
                self.codigos[str(codigo)] += 1
                self.ultimos_errores.append({'hora': _ahora(), 'endpoint': endpoint, 'codigo': codigo,
                                             'error': campos.get('error'), 'id': campos.get('id')})
            for clave, contador in (('intencion', self.intenciones), ('clase', self.clases),
                                    ('accion', self.acciones), ('nivel_confianza', self.niveles_confianza)):
                if campos.get(clave):
                    contador[campos[clave]] += 1
        self._log.info(json.dumps({'ts': _ahora(), 'endpoint': endpoint, 'estado': estado, 'codigo': codigo,
                                   'ms': round(ms, 1), **campos}, ensure_ascii=False))

    def valorar(self, util):
        with self._candado:
            self.valoraciones['util' if util else 'no_util'] += 1

    def resumen(self):
        with self._candado:
            endpoints = {}
            for e, n in self.solicitudes.items():
                ms = np.array(self.latencias[e]) if self.latencias[e] else np.array([0.0])
                endpoints[e] = {'solicitudes': n, 'errores': self.errores[e], 'ms_promedio': round(float(ms.mean()), 1),
                                'ms_p50': round(float(np.percentile(ms, 50)), 1),
                                'ms_p95': round(float(np.percentile(ms, 95)), 1), 'ms_max': round(float(ms.max()), 1)}
            total, errores = sum(self.solicitudes.values()), sum(self.errores.values())
            return {'desde': datetime.fromtimestamp(self.inicio, timezone.utc).isoformat(timespec='seconds'),
                    'segundos_activo': round(time.time() - self.inicio), 'solicitudes': total, 'errores': errores,
                    'tasa_error': round(errores / total, 4) if total else 0.0, 'endpoints': endpoints,
                    'codigos_error': dict(self.codigos), 'intenciones': dict(self.intenciones),
                    'clases_visuales': dict(self.clases), 'acciones_agente': dict(self.acciones),
                    'niveles_confianza': dict(self.niveles_confianza), 'valoraciones': dict(self.valoraciones),
                    'ultimos_errores': list(self.ultimos_errores)}


def _ahora():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

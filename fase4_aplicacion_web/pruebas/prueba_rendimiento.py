"""Pruebas de desempeño y de carga de la API REST.

Mide (1) la latencia de cada endpoint con solicitudes secuenciales y (2) el rendimiento con varios usuarios
simultáneos (hilos), para analizar la escalabilidad del servicio en una sola máquina con CPU.

Uso:
    python pruebas/prueba_rendimiento.py                        # levanta la API en este proceso
    python pruebas/prueba_rendimiento.py http://127.0.0.1:5000  # usa una API que ya está corriendo
"""
import json
import os
import platform
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
EJEMPLOS = RAIZ / 'ejemplos'
SALIDA = RAIZ / 'evidencias' / 'rendimiento.json'
GRAFICA = RAIZ / 'evidencias' / 'rendimiento.png'

MENSAJES = ['¿Dónde tiro las botellas de plástico?', 'Hola', '¿Qué hago con las pilas usadas?',
            '¿Las cajas de pizza se reciclan?', '¿Dónde llevo el vidrio?', '¿Por qué es importante reciclar?',
            'Tengo cáscaras de fruta', '¿Cuánto cuesta un boleto de avión?']
FOTOS = [(n.name, n.read_bytes()) for n in sorted(EJEMPLOS.glob('*.jpg'))]


def pedir_chatbot(url, i):
    return requests.post(url + '/chatbot', json={'mensaje': MENSAJES[i % len(MENSAJES)]}, timeout=120)


def pedir_imagen(url, i):
    nombre, contenido = FOTOS[i % len(FOTOS)]
    return requests.post(url + '/predict-image', files={'imagen': (nombre, contenido, 'image/jpeg')}, timeout=120)


def pedir_agente(url, i):
    nombre, contenido = FOTOS[i % len(FOTOS)]
    return requests.post(url + '/agente', files={'imagen': (nombre, contenido, 'image/jpeg')},
                         data={'mensaje': '¿Dónde tiro esto y a dónde lo llevo?'}, timeout=120)


def cronometrar(funcion, url, i):
    inicio = time.perf_counter()
    respuesta = funcion(url, i)
    return (time.perf_counter() - inicio) * 1000, respuesta.status_code


def resumen(tiempos):
    t = np.array(tiempos)
    return {'solicitudes': len(t), 'ms_promedio': round(float(t.mean()), 1), 'ms_p50': round(float(np.percentile(t, 50)), 1),
            'ms_p95': round(float(np.percentile(t, 95)), 1), 'ms_max': round(float(t.max()), 1)}


def secuencial(funcion, url, n):
    resultados = [cronometrar(funcion, url, i) for i in range(n)]
    return {**resumen([ms for ms, _ in resultados]), 'errores': sum(codigo != 200 for _, codigo in resultados)}


def concurrente(funcion, url, n, usuarios):
    inicio = time.perf_counter()
    with ThreadPoolExecutor(usuarios) as grupo:
        resultados = list(grupo.map(lambda i: cronometrar(funcion, url, i), range(n)))
    segundos = time.perf_counter() - inicio
    return {'usuarios': usuarios, **resumen([ms for ms, _ in resultados]),
            'errores': sum(codigo != 200 for _, codigo in resultados),
            'solicitudes_por_segundo': round(n / segundos, 1)}


def graficar(datos):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figura, ejes = plt.subplots(1, 2, figsize=(11, 4))
    for eje, clave, titulo in [(ejes[0], 'chatbot', 'POST /chatbot (texto)'),
                               (ejes[1], 'imagen', 'POST /predict-image (ResNet50 en CPU)')]:
        filas = datos['concurrencia'][clave]
        usuarios = [f['usuarios'] for f in filas]
        eje.plot(usuarios, [f['ms_p50'] for f in filas], 'o-', color='#2E7D32', label='Latencia p50 (ms)')
        eje.plot(usuarios, [f['ms_p95'] for f in filas], 's--', color='#F57C00', label='Latencia p95 (ms)')
        eje.set_xlabel('Usuarios simultáneos')
        eje.set_ylabel('Milisegundos')
        eje.set_xticks(usuarios)
        eje.set_title(titulo)
        eje.grid(alpha=0.3)
        gemelo = eje.twinx()
        gemelo.bar(usuarios, [f['solicitudes_por_segundo'] for f in filas], width=0.6, alpha=0.18, color='#1565C0',
                   label='Solicitudes por segundo')
        gemelo.set_ylabel('Solicitudes por segundo')
        lineas, etiquetas = eje.get_legend_handles_labels()
        lineas2, etiquetas2 = gemelo.get_legend_handles_labels()
        eje.legend(lineas + lineas2, etiquetas + etiquetas2, fontsize=8, loc='upper left')
    figura.suptitle('ReciclaBot: latencia y rendimiento de la API según la carga', fontsize=12)
    figura.tight_layout()
    figura.savefig(GRAFICA, dpi=150)


def main():
    if len(sys.argv) > 1:
        url, arranque = sys.argv[1].rstrip('/'), None
    else:
        os.environ.setdefault('RECICLABOT_LOGS', tempfile.mkdtemp(prefix='reciclabot_logs_'))
        from reciclabot_ia.cliente import iniciar_api_integrada
        inicio = time.perf_counter()
        url = iniciar_api_integrada()
        arranque = round(time.perf_counter() - inicio, 1)
        if url is None:
            sys.exit('No se pudo iniciar la API.')

    inicio = time.perf_counter()
    primera_ms, _ = cronometrar(pedir_imagen, url, 0)            # incluye la carga de ResNet50 si aún no terminaba
    print(f'API en {url} | primera imagen: {primera_ms / 1000:.1f} s')

    datos = {
        'fecha': time.strftime('%Y-%m-%d %H:%M'),
        'equipo': {'sistema': platform.platform(), 'procesador': platform.processor(), 'nucleos': os.cpu_count(),
                   'gpu': False},
        'arranque': {'api_lista_s': arranque, 'primera_imagen_s': round(primera_ms / 1000, 1)},
        'secuencial': {
            'GET /health': secuencial(lambda u, i: requests.get(u + '/health', timeout=30), url, 50),
            'POST /chatbot': secuencial(pedir_chatbot, url, 200),
            'POST /predict-image': secuencial(pedir_imagen, url, 40),
            'POST /agente (texto + imagen)': secuencial(pedir_agente, url, 40),
        },
        'concurrencia': {
            'chatbot': [concurrente(pedir_chatbot, url, 240, u) for u in (1, 4, 8, 16, 32)],
            'imagen': [concurrente(pedir_imagen, url, 48, u) for u in (1, 2, 4, 8, 16)],
        },
    }
    datos['duracion_total_s'] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding='utf-8')
    graficar(datos)

    print('\nSecuencial')
    for endpoint, r in datos['secuencial'].items():
        print(f"  {endpoint:32s} n={r['solicitudes']:3d}  promedio {r['ms_promedio']:7.1f} ms  p50 {r['ms_p50']:7.1f}  "
              f"p95 {r['ms_p95']:7.1f}  máx {r['ms_max']:7.1f}  errores {r['errores']}")
    for clave in ('chatbot', 'imagen'):
        print(f'\nConcurrencia: {clave}')
        for r in datos['concurrencia'][clave]:
            print(f"  {r['usuarios']:2d} usuarios  p50 {r['ms_p50']:7.1f} ms  p95 {r['ms_p95']:7.1f} ms  "
                  f"{r['solicitudes_por_segundo']:6.1f} sol/s  errores {r['errores']}")
    print('\nGuardado en', SALIDA, 'y', GRAFICA)


if __name__ == '__main__':
    main()

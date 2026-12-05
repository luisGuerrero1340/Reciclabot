"""Pruebas funcionales de la API REST por HTTP (cliente externo, como lo haría otra aplicación).

Uso:
    python pruebas/probar_api.py                         # levanta la API en este proceso y la prueba
    python pruebas/probar_api.py http://127.0.0.1:5000   # prueba una API que ya está corriendo
    python pruebas/probar_api.py https://xxxx.trycloudflare.com   # prueba la URL pública del túnel
"""
import io
import os
import sys
import tempfile
import time
from pathlib import Path

import requests

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
EJEMPLOS = RAIZ / 'ejemplos'
SALIDA = RAIZ / 'evidencias' / 'pruebas_funcionales_api.txt'


def foto(nombre):
    return {'imagen': (nombre, (EJEMPLOS / nombre).read_bytes(), 'image/jpeg')}


def casos():
    """(descripción, método, ruta, argumentos de requests, código esperado, comprobación sobre el JSON)."""
    return [
        ('Estado del servicio', 'GET', '/health', {}, 200,
         lambda j: j['ok'] and j['servicio'] == 'reciclabot-api'),
        ('Chatbot: consulta de material', 'POST', '/chatbot', {'json': {'mensaje': '¿Dónde tiro las pilas?'}}, 200,
         lambda j: j['material'] in ('electronicos', 'peligrosos') and j['advertencia']),
        ('Chatbot: saludo', 'POST', '/chatbot', {'json': {'mensaje': 'Hola'}}, 200,
         lambda j: j['intencion'] == 'saludo'),
        ('Chatbot: fuera de dominio', 'POST', '/chatbot', {'json': {'mensaje': '¿Cuál es la capital de Francia?'}}, 200,
         lambda j: j['accion'] == 'rechazar'),
        ('Chatbot: mensaje vacío', 'POST', '/chatbot', {'json': {'mensaje': ''}}, 400, None),
        ('Chatbot: cuerpo que no es JSON', 'POST', '/chatbot', {'data': 'hola'}, 400, None),
        ('Visión: foto de vidrio', 'POST', '/predict-image', {'files': foto('vidrio.jpg')}, 200,
         lambda j: j['clase'] == 'vidrio' and j['contenedor'] == 'Inorgánicos reciclables'),
        ('Visión: foto de cartón', 'POST', '/predict-image', {'files': foto('carton.jpg')}, 200,
         lambda j: j['material'] == 'papel_carton'),
        ('Visión: sin archivo', 'POST', '/predict-image', {'data': {'x': '1'}}, 400, None),
        ('Visión: extensión no permitida', 'POST', '/predict-image',
         {'files': {'imagen': ('nota.txt', b'hola', 'text/plain')}}, 415, None),
        ('Visión: archivo dañado', 'POST', '/predict-image',
         {'files': {'imagen': ('rota.png', b'no soy una imagen', 'image/png')}}, 422, None),
        ('Visión: archivo de más de 5 MB', 'POST', '/predict-image',
         {'files': {'imagen': ('grande.jpg', io.BytesIO(b'0' * (6 * 1024 * 1024)), 'image/jpeg')}}, 413, None),
        ('Agente: sólo texto', 'POST', '/agente', {'json': {'mensaje': '¿Qué hago con el aceite de cocina usado?'}}, 200,
         lambda j: j['componentes'] == ['agente', 'nlp'] and j['traza']),
        ('Agente: sólo imagen', 'POST', '/agente', {'files': foto('metal.jpg')}, 200,
         lambda j: j['componentes'] == ['agente', 'vision'] and j['material'] == 'metal'),
        ('Agente: texto + imagen (coinciden)', 'POST', '/agente',
         {'files': foto('plastico.jpg'), 'data': {'mensaje': '¿Dónde tiro esta botella de plástico?'}}, 200,
         lambda j: j['componentes'] == ['agente', 'nlp', 'vision'] and j['material'] == 'plastico'),
        ('Agente: texto + imagen (discrepan)', 'POST', '/agente',
         {'files': foto('vidrio.jpg'), 'data': {'mensaje': 'Es una lata de metal'}}, 200,
         lambda j: 'Nota' in j['respuesta'] or j['material'] == 'metal'),
        ('Agente: memoria de la conversación', 'POST', '/agente',
         {'json': {'mensaje': '¿Y eso dónde lo llevo?', 'contexto': {'ultimo_material': 'vidrio', 'turnos': 1}}}, 200,
         lambda j: j['material'] == 'vidrio' and j['contexto']['turnos'] == 2),
        ('Agente: sin mensaje ni imagen', 'POST', '/agente', {'json': {}}, 400, None),
        ('Valoración de una respuesta', 'POST', '/feedback', {'json': {'util': True}}, 200, lambda j: j['ok']),
        ('Ruta inexistente', 'GET', '/no-existe', {}, 404, None),
        ('Método no permitido', 'GET', '/agente', {}, 405, None),
        ('Métricas de monitoreo', 'GET', '/metrics', {}, 200,
         lambda j: j['solicitudes'] > 0 and '/agente' in j['endpoints']),
    ]


def main():
    argumentos_cli = [a for a in sys.argv[1:] if not a.startswith('--')]
    if argumentos_cli:
        url = argumentos_cli[0].rstrip('/')
    else:
        os.environ.setdefault('RECICLABOT_LOGS', tempfile.mkdtemp(prefix='reciclabot_logs_'))
        from reciclabot_ia.cliente import iniciar_api_integrada
        url = iniciar_api_integrada()
        if url is None:
            sys.exit('No se pudo iniciar la API.')

    lineas = [f'Pruebas funcionales de la API REST de ReciclaBot — {time.strftime("%Y-%m-%d %H:%M")}',
              f'Servidor: {url}', '',
              f'{"Caso":38s} {"Solicitud":22s} {"Esperado":>8s} {"Obtenido":>8s} {"ms":>7s}  Resultado']
    lista, fallas = casos(), 0
    for descripcion, metodo, ruta, argumentos, esperado, comprobar in lista:
        inicio = time.perf_counter()
        try:
            r = requests.request(metodo, url + ruta, timeout=120, **argumentos)
            ms = (time.perf_counter() - inicio) * 1000
            cuerpo = r.json()
            if comprobar:
                bien = r.status_code == esperado and bool(comprobar(cuerpo))
            else:                                               # los errores siempre deben llegar como JSON
                bien = r.status_code == esperado and cuerpo.get('ok') is False and bool(cuerpo.get('error'))
            obtenido, detalle = r.status_code, (cuerpo.get('respuesta') or cuerpo.get('error') or '')
        except Exception as error:                              # la prueba nunca debe detenerse a medias
            ms, bien, obtenido, detalle = (time.perf_counter() - inicio) * 1000, False, '—', repr(error)
        fallas += not bien
        lineas.append(f'{descripcion:38s} {metodo + " " + ruta:22s} {esperado:>8} {obtenido:>8} {ms:7.0f}  '
                      f'{"OK" if bien else "FALLA"}')
        if detalle:
            lineas.append(f'{"":40s}↳ {" ".join(str(detalle).split())[:110]}')
    lineas += ['', f'Resultado: {len(lista) - fallas}/{len(lista)} casos correctos.']
    texto = '\n'.join(lineas)
    print(texto)
    if not argumentos_cli or '--guardar' in sys.argv:
        SALIDA.write_text(texto + '\n', encoding='utf-8')
        print('Guardado en', SALIDA)
    sys.exit(1 if fallas else 0)


if __name__ == '__main__':
    main()

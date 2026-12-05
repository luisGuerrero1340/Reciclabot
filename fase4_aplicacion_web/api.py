"""API REST de ReciclaBot (Flask): expone los servicios de inferencia del asistente.

Endpoints
    GET  /health          estado del servicio y de los modelos
    POST /chatbot         JSON {"mensaje", "contexto"?}                -> intención y respuesta (PLN)
    POST /predict-image   multipart "imagen"                           -> clase, confianza y contenedor (CNN)
    POST /agente          multipart "mensaje"?, "imagen"?, "contexto"? -> respuesta coordinada por el agente
    POST /feedback        JSON {"id", "util"}                          -> valoración de una respuesta
    GET  /metrics         contadores y latencias (monitoreo)

Ejecutar:  python api.py            (http://127.0.0.1:5000)
Todas las respuestas son JSON con "ok" e "id"; los errores incluyen "error" y el código HTTP adecuado.
"""
import argparse
import uuid

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from reciclabot_ia import config, servicios
from reciclabot_ia.servicios import ErrorServicio


def crear_app():
    app = Flask(__name__)
    app.json.ensure_ascii = False
    # margen de 64 KB para los demás campos del formulario; Flask responde 413 si se excede
    app.config['MAX_CONTENT_LENGTH'] = config.MAX_MB * 1024 * 1024 + 64 * 1024

    def _imagen():
        archivo = request.files.get('imagen')
        return (archivo.filename, archivo.read()) if archivo is not None else (None, None)

    @app.get('/')
    def raiz():
        return jsonify({'ok': True, 'servicio': 'reciclabot-api', 'version': config.VERSION,
                        'endpoints': ['GET /health', 'POST /chatbot', 'POST /predict-image', 'POST /agente',
                                      'POST /feedback', 'GET /metrics']})

    @app.get('/health')
    def health():
        return jsonify(servicios.estado())

    @app.post('/chatbot')
    def chatbot():
        datos = request.get_json(silent=True)
        if not isinstance(datos, dict):
            raise ErrorServicio(400, 'Se esperaba un cuerpo JSON con el campo "mensaje".')
        return jsonify(servicios.chatbot(datos.get('mensaje'), datos.get('contexto')))

    @app.post('/predict-image')
    def predict_image():
        nombre, contenido = _imagen()
        if contenido is None:
            raise ErrorServicio(400, "Falta el campo 'imagen' en la solicitud.")
        return jsonify(servicios.clasificar_imagen(nombre, contenido))

    @app.post('/agente')
    def agente():
        datos = request.get_json(silent=True) if request.is_json else request.form
        datos = datos if datos is not None else {}
        nombre, contenido = _imagen()
        if not str(datos.get('mensaje') or '').strip() and contenido is None:
            raise ErrorServicio(400, 'Envía un mensaje, una imagen o ambos.')
        return jsonify(servicios.consultar_agente(datos.get('mensaje') or '', nombre, contenido, datos.get('contexto')))

    @app.post('/feedback')
    def feedback():
        datos = request.get_json(silent=True)
        if not isinstance(datos, dict) or not isinstance(datos.get('util'), bool):
            raise ErrorServicio(400, 'Se esperaba JSON con "util": true o false.')
        servicios.monitor.valorar(datos['util'])
        return jsonify({'ok': True})

    @app.get('/metrics')
    def metrics():
        return jsonify({'ok': True, **servicios.monitor.resumen()})

    # ------------------------------------------------------------ manejo de errores: siempre JSON
    @app.errorhandler(ErrorServicio)
    def error_servicio(error):
        id_ = error.id or uuid.uuid4().hex[:8]
        if error.id is None:                                   # error detectado antes de llegar al servicio
            servicios.monitor.registrar(request.path, 0.0, 'error', error.codigo, id=id_, error=error.mensaje)
        return jsonify({'ok': False, 'error': error.mensaje, 'codigo': error.codigo, 'id': id_}), error.codigo

    @app.errorhandler(HTTPException)
    def error_http(error):
        mensajes = {404: 'El recurso solicitado no existe.', 405: 'Método no permitido para este recurso.',
                    413: f'El archivo supera el límite de {config.MAX_MB} MB.'}
        id_ = uuid.uuid4().hex[:8]
        mensaje = mensajes.get(error.code, error.description)
        ruta = request.path if request.url_rule is not None else '(ruta desconocida)'   # evita crear un contador por URL
        servicios.monitor.registrar(ruta, 0.0, 'error', error.code, id=id_, error=mensaje)
        return jsonify({'ok': False, 'error': mensaje, 'codigo': error.code, 'id': id_}), error.code

    @app.errorhandler(Exception)
    def error_inesperado(error):
        id_ = uuid.uuid4().hex[:8]
        servicios.monitor.registrar(request.path, 0.0, 'error', 500, id=id_, error=type(error).__name__)
        return jsonify({'ok': False, 'error': 'Error interno del servicio.', 'codigo': 500, 'id': id_}), 500

    return app


app = crear_app()


def servir(host='127.0.0.1', puerto=config.PUERTO_API, hilos=8):
    """Sirve la API con waitress (servidor WSGI de producción) o, si no está instalado, con el de Flask."""
    try:
        from waitress import serve
    except ImportError:
        app.run(host=host, port=puerto, threaded=True, use_reloader=False)
    else:
        serve(app, host=host, port=puerto, threads=hilos, ident='reciclabot-api')


if __name__ == '__main__':
    opciones = argparse.ArgumentParser(description='API REST de ReciclaBot')
    opciones.add_argument('--host', default='127.0.0.1')
    opciones.add_argument('--puerto', type=int, default=config.PUERTO_API)
    opciones.add_argument('--sin-precarga', action='store_true', help='no cargar la CNN al iniciar')
    args = opciones.parse_args()
    servicios.clasificador_texto()                            # entrena el clasificador de intenciones (< 1 s)
    if not args.sin_precarga:
        servicios.precargar_vision()                          # carga ResNet50 en segundo plano
    print(f'ReciclaBot API v{config.VERSION} en http://{args.host}:{args.puerto}  (Ctrl+C para detener)')
    servir(args.host, args.puerto)

"""Pruebas de la API REST con el cliente de pruebas de Flask (no necesita un servidor levantado).

Cubre el camino feliz de cada endpoint y el manejo de errores (400, 404, 405, 413, 415, 422).
La primera prueba con imagen carga ResNet50 (unos segundos).

Uso:  python -m unittest discover -s pruebas -v
"""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('RECICLABOT_LOGS', tempfile.mkdtemp(prefix='reciclabot_logs_'))
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from api import crear_app                     # noqa: E402
from reciclabot_ia import config              # noqa: E402

EJEMPLOS = RAIZ / 'ejemplos'


def foto(nombre='vidrio.jpg', como=None):
    return {'imagen': (io.BytesIO((EJEMPLOS / nombre).read_bytes()), como or nombre)}


class PruebasAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cliente = crear_app().test_client()

    def error(self, respuesta, codigo):
        self.assertEqual(respuesta.status_code, codigo)
        cuerpo = respuesta.get_json()
        self.assertFalse(cuerpo['ok'])
        self.assertTrue(cuerpo['error'] and cuerpo['id'])
        return cuerpo

    # ---- servicio
    def test_health(self):
        r = self.cliente.get('/health')
        self.assertEqual(r.status_code, 200)
        cuerpo = r.get_json()
        self.assertTrue(cuerpo['ok'])
        self.assertEqual(cuerpo['limites']['max_mb'], config.MAX_MB)

    def test_ruta_inexistente_404_en_json(self):
        self.error(self.cliente.get('/no-existe'), 404)

    def test_metodo_no_permitido_405(self):
        self.error(self.cliente.get('/chatbot'), 405)

    # ---- /chatbot
    def test_chatbot_responde(self):
        r = self.cliente.post('/chatbot', json={'mensaje': '¿Dónde tiro las botellas de vidrio?'})
        cuerpo = r.get_json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual((cuerpo['material'], cuerpo['contenedor']), ('vidrio', 'Inorgánicos reciclables'))
        self.assertIn('nlp', cuerpo['componentes'])
        self.assertTrue(cuerpo['id'])

    def test_chatbot_mensaje_vacio_400(self):
        self.error(self.cliente.post('/chatbot', json={'mensaje': '   '}), 400)

    def test_chatbot_sin_json_400(self):
        self.error(self.cliente.post('/chatbot', data='hola', content_type='text/plain'), 400)

    def test_chatbot_mensaje_demasiado_largo_400(self):
        self.error(self.cliente.post('/chatbot', json={'mensaje': 'a' * (config.MAX_CARACTERES + 1)}), 400)

    def test_chatbot_usa_el_contexto(self):
        primero = self.cliente.post('/chatbot', json={'mensaje': 'Tengo cajas de cartón'}).get_json()
        segundo = self.cliente.post('/chatbot', json={'mensaje': '¿Y eso a dónde lo llevo?',
                                                       'contexto': primero['contexto']}).get_json()
        self.assertEqual(segundo['material'], 'papel_carton')

    # ---- /predict-image
    def test_predict_image(self):
        r = self.cliente.post('/predict-image', data=foto('vidrio.jpg'), content_type='multipart/form-data')
        cuerpo = r.get_json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(cuerpo['clase'], 'vidrio')
        self.assertAlmostEqual(sum(cuerpo['probabilidades'].values()), 1.0, places=2)
        self.assertIn(cuerpo['nivel_confianza'], ('alta', 'media', 'baja'))

    def test_predict_image_sin_archivo_400(self):
        self.error(self.cliente.post('/predict-image', data={}, content_type='multipart/form-data'), 400)

    def test_predict_image_extension_no_permitida_415(self):
        datos = {'imagen': (io.BytesIO(b'%PDF-1.4'), 'documento.pdf')}
        self.error(self.cliente.post('/predict-image', data=datos, content_type='multipart/form-data'), 415)

    def test_predict_image_archivo_danado_422(self):
        datos = {'imagen': (io.BytesIO(b'esto no es una imagen'), 'falsa.jpg')}
        self.error(self.cliente.post('/predict-image', data=datos, content_type='multipart/form-data'), 422)

    def test_predict_image_demasiado_grande_413(self):
        datos = {'imagen': (io.BytesIO(b'0' * (config.MAX_MB * 1024 * 1024 + 200 * 1024)), 'enorme.jpg')}
        self.error(self.cliente.post('/predict-image', data=datos, content_type='multipart/form-data'), 413)

    # ---- /agente
    def test_agente_solo_texto(self):
        r = self.cliente.post('/agente', json={'mensaje': 'Hola'})
        self.assertEqual(r.get_json()['intencion'], 'saludo')

    def test_agente_solo_imagen(self):
        r = self.cliente.post('/agente', data=foto('carton.jpg'), content_type='multipart/form-data')
        cuerpo = r.get_json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(cuerpo['material'], 'papel_carton')
        self.assertEqual(cuerpo['componentes'], ['agente', 'vision'])

    def test_agente_texto_e_imagen(self):
        datos = {**foto('metal.jpg'), 'mensaje': '¿Dónde puedo llevar esto?', 'contexto': json.dumps({'turnos': 1})}
        cuerpo = self.cliente.post('/agente', data=datos, content_type='multipart/form-data').get_json()
        self.assertEqual(cuerpo['componentes'], ['agente', 'nlp', 'vision'])
        self.assertEqual(cuerpo['contexto']['turnos'], 2)
        self.assertTrue(cuerpo['traza'])

    def test_agente_sin_nada_400(self):
        self.error(self.cliente.post('/agente', json={}), 400)

    def test_agente_contexto_invalido_400(self):
        self.error(self.cliente.post('/agente', json={'mensaje': 'hola', 'contexto': 'no-json'}), 400)

    # ---- monitoreo
    def test_feedback_y_metricas(self):
        self.assertEqual(self.cliente.post('/feedback', json={'util': True}).status_code, 200)
        self.error(self.cliente.post('/feedback', json={'util': 'sí'}), 400)
        self.cliente.post('/chatbot', json={'mensaje': 'Gracias'})
        m = self.cliente.get('/metrics').get_json()
        self.assertGreaterEqual(m['solicitudes'], 1)
        self.assertIn('/chatbot', m['endpoints'])
        self.assertGreaterEqual(m['valoraciones']['util'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)

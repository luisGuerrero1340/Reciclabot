"""Pruebas unitarias del agente inteligente y del módulo de PLN (no cargan TensorFlow).

Uso:  python -m unittest discover -s pruebas -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('RECICLABOT_LOGS', tempfile.mkdtemp(prefix='reciclabot_logs_'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reciclabot_ia import servicios                                   # noqa: E402
from reciclabot_ia.agente import fusionar_intencion                    # noqa: E402
from reciclabot_ia.texto import detectar_materiales, preprocesar       # noqa: E402
from reciclabot_ia.vision import interpretar_probabilidades            # noqa: E402

# orden de clases: cartón, vidrio, metal, papel, plástico, basura
VIDRIO_ALTA = [0.01, 0.95, 0.01, 0.01, 0.01, 0.01]
METAL_MEDIA = [0.02, 0.22, 0.70, 0.02, 0.02, 0.02]
DUDOSA = [0.05, 0.30, 0.40, 0.05, 0.15, 0.05]


def vision(probabilidades):
    return interpretar_probabilidades(probabilidades, tiempo_ms=1.0)


class PruebasPLN(unittest.TestCase):
    def test_preprocesamiento_conserva_palabras_de_pregunta(self):
        tokens = preprocesar('¿Dónde tiro las BOTELLAS de plástico?').split()
        self.assertIn('dond', tokens)
        self.assertNotIn('las', tokens)
        self.assertTrue(all(t == t.lower() for t in tokens))

    def test_detector_de_materiales(self):
        self.assertEqual(detectar_materiales('una botella de vidrio')[0][0], 'vidrio')
        self.assertEqual(detectar_materiales('hola, buenos días'), [])

    def test_fusion_rescata_con_palabras_clave(self):
        self.assertEqual(fusionar_intencion('desconocida', -0.4, [('vidrio', 'vidrio')]), ('vidrio', 'palabras clave'))
        self.assertEqual(fusionar_intencion('desconocida', -0.4, []), ('desconocida', 'clasificador'))
        self.assertEqual(fusionar_intencion('plastico', 0.9, [('vidrio', 'vidrio')])[0], 'plastico')
        self.assertEqual(fusionar_intencion('plastico', 0.05, [('vidrio', 'vidrio')])[0], 'vidrio')


class PruebasAgente(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agente = servicios.agente()

    def capas(self, decision):
        return [paso['capa'] for paso in decision['traza']]

    # ---- capa reactiva
    def test_r1_entrada_vacia(self):
        d = self.agente.decidir('   ')
        self.assertEqual(d['accion'], 'pedir_aclaracion')
        self.assertIn('reactiva', self.capas(d))

    def test_r2_saludo(self):
        d = self.agente.decidir('Hola, buenas tardes')
        self.assertEqual((d['intencion'], d['accion']), ('saludo', 'responder'))
        self.assertNotIn('deliberativa', self.capas(d))

    def test_r3_pide_la_foto(self):
        d = self.agente.decidir('¿Puedes clasificar una foto de mi residuo?')
        self.assertEqual(d['accion'], 'pedir_foto')

    def test_r4_advertencia_de_seguridad(self):
        d = self.agente.decidir('¿Qué hago con los medicamentos caducados?')
        self.assertEqual(d['material'], 'peligrosos')
        self.assertTrue(d['advertencia'])

    # ---- capa deliberativa: texto
    def test_consulta_de_material(self):
        d = self.agente.decidir('¿Dónde tiro las cáscaras de plátano?')
        self.assertEqual((d['material'], d['contenedor'], d['accion']), ('organicos', 'Orgánicos', 'responder'))
        self.assertIn('deliberativa', self.capas(d))

    def test_fuera_de_dominio_no_adivina(self):
        d = self.agente.decidir('¿Quién ganó el partido de ayer?')
        self.assertEqual((d['intencion'], d['accion']), ('desconocida', 'rechazar'))
        self.assertIsNone(d['material'])

    def test_memoria_en_pregunta_de_seguimiento(self):
        primero = self.agente.decidir('Tengo unas latas de aluminio')
        self.assertEqual(primero['memoria']['ultimo_material'], 'metal')
        segundo = self.agente.decidir('¿Y eso a dónde lo llevo?', memoria=primero['memoria'])
        self.assertEqual(segundo['material'], 'metal')
        self.assertEqual(segundo['memoria']['turnos'], 2)

    # ---- capa deliberativa: imagen y fusión multimodal
    def test_imagen_con_confianza_alta(self):
        d = self.agente.decidir(vision=vision(VIDRIO_ALTA))
        self.assertEqual((d['material'], d['accion']), ('vidrio', 'responder'))
        self.assertEqual(d['componentes'], ['agente', 'vision'])

    def test_imagen_con_confianza_media_responde_con_cautela(self):
        d = self.agente.decidir(vision=vision(METAL_MEDIA))
        self.assertEqual((d['material'], d['accion']), ('metal', 'responder_con_cautela'))

    def test_imagen_dudosa_pide_aclaracion(self):
        d = self.agente.decidir(vision=vision(DUDOSA))
        self.assertEqual(d['accion'], 'pedir_aclaracion')
        self.assertIsNone(d['material'])

    def test_imagen_dudosa_el_texto_decide(self):
        d = self.agente.decidir('Es una botella de plástico', vision=vision(DUDOSA))
        self.assertEqual((d['material'], d['accion']), ('plastico', 'responder'))
        self.assertEqual(d['componentes'], ['agente', 'nlp', 'vision'])

    def test_discrepancia_texto_imagen(self):
        d = self.agente.decidir('¿Dónde tiro este plástico?', vision=vision(VIDRIO_ALTA))
        self.assertEqual(d['material'], 'vidrio')
        self.assertIn('Nota', d['respuesta'])

    def test_material_que_la_vision_no_reconoce(self):
        d = self.agente.decidir('Son unas pilas usadas', vision=vision(METAL_MEDIA))
        self.assertIn(d['material'], ('electronicos', 'peligrosos'))
        self.assertTrue(d['advertencia'])

    def test_toda_decision_trae_traza_con_percepcion_y_accion(self):
        for texto, v in [('Hola', None), ('¿Dónde va el cartón?', None), ('', vision(VIDRIO_ALTA))]:
            capas = self.capas(self.agente.decidir(texto, vision=v))
            self.assertEqual(capas[0], 'percepción')
            self.assertEqual(capas[-1], 'acción')


if __name__ == '__main__':
    unittest.main(verbosity=2)

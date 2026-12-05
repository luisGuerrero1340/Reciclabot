"""Evaluación del módulo de visión tal como lo usa la aplicación final.

Parte de las probabilidades que ResNet50 + cabeza (Fase 3) asignó a las 380 fotos de prueba de TrashNet
(probabilidades_prueba.csv) y mide, además de la exactitud del clasificador, la política de tres niveles
de confianza con la que el agente decide si responde, responde con cautela o pide otra foto.

Uso:  python evaluacion/evaluar_vision.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from reciclabot_ia import config                                             # noqa: E402
from reciclabot_ia.conocimiento import CLASES_VISUALES, CONTENEDOR, INFO_CLASE  # noqa: E402
from reciclabot_ia.vision import nivel_confianza                               # noqa: E402

ENTRADA = Path(__file__).resolve().parent / 'probabilidades_prueba.csv'
SALIDA = config.EVIDENCIAS / 'metricas_vision.json'


def contenedor_de(indice):
    return CONTENEDOR[INFO_CLASE[indice]['material']]


def main():
    with open(ENTRADA, encoding='utf-8') as archivo:
        filas = list(csv.DictReader(archivo))
    columnas = [c for c in filas[0] if c not in ('archivo', 'real')]     # mismo orden que CLASES_VISUALES
    assert len(columnas) == len(CLASES_VISUALES)
    reales = np.array([columnas.index(f['real']) for f in filas])
    probs = np.array([[float(f[c]) for c in columnas] for f in filas])
    pred = probs.argmax(1)
    conf = probs.max(1)
    acierto = pred == reales
    mismo_contenedor = np.array([contenedor_de(int(a)) == contenedor_de(int(b)) for a, b in zip(pred, reales)])
    # mismo material de separación: cartón y papel se entregan juntos, así que confundirlos no cambia la acción
    mismo_material = np.array([INFO_CLASE[int(a)]['material'] == INFO_CLASE[int(b)]['material'] for a, b in zip(pred, reales)])

    p, r, f1, _ = precision_recall_fscore_support(reales, pred, average='macro', zero_division=0)
    reporte = classification_report(reales, pred, target_names=CLASES_VISUALES, output_dict=True, zero_division=0)
    niveles = np.array([nivel_confianza(float(c)) for c in conf])

    bandas = {}
    for nivel in ('alta', 'media', 'baja'):
        m = niveles == nivel
        bandas[nivel] = {
            'fotos': int(m.sum()), 'proporcion': round(float(m.mean()), 4),
            'exactitud': round(float(acierto[m].mean()), 4) if m.any() else None,
            'exactitud_material': round(float(mismo_material[m].mean()), 4) if m.any() else None,
            'exactitud_contenedor': round(float(mismo_contenedor[m].mean()), 4) if m.any() else None,
        }
    responde = niveles != 'baja'
    resultado = {
        'conjunto': 'TrashNet, partición de prueba (15 %, estratificada, semilla 42)',
        'fotos': len(filas),
        'umbrales': {'alta': config.UMBRAL_ALTO, 'media': config.UMBRAL_IMAGEN},
        'clasificador': {
            'exactitud': round(float(accuracy_score(reales, pred)), 4),
            'precision_macro': round(float(p), 4), 'recall_macro': round(float(r), 4), 'f1_macro': round(float(f1), 4),
            'exactitud_material': round(float(mismo_material.mean()), 4),
            'exactitud_contenedor': round(float(mismo_contenedor.mean()), 4),
        },
        'por_clase': {c: {'precision': round(reporte[c]['precision'], 4), 'recall': round(reporte[c]['recall'], 4),
                          'f1': round(reporte[c]['f1-score'], 4), 'fotos': int(reporte[c]['support'])}
                      for c in CLASES_VISUALES},
        'matriz': confusion_matrix(reales, pred).tolist(),
        'etiquetas': CLASES_VISUALES,
        'politica': {
            'bandas': bandas,
            'responde': {'proporcion': round(float(responde.mean()), 4),
                         'exactitud': round(float(acierto[responde].mean()), 4),
                         'exactitud_material': round(float(mismo_material[responde].mean()), 4),
                         'exactitud_contenedor': round(float(mismo_contenedor[responde].mean()), 4)},
            'errores_con_confianza_alta': int((~acierto & (niveles == 'alta')).sum()),
            'errores_de_contenedor_con_confianza_alta': int((~mismo_contenedor & (niveles == 'alta')).sum()),
        },
    }
    SALIDA.parent.mkdir(exist_ok=True)
    SALIDA.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding='utf-8')

    c = resultado['clasificador']
    print(f"Fotos de prueba: {len(filas)}")
    print(f"Exactitud {c['exactitud']:.3f} | precisión {c['precision_macro']:.3f} | recall {c['recall_macro']:.3f} "
          f"| F1 macro {c['f1_macro']:.3f} | material {c['exactitud_material']:.3f} | contenedor {c['exactitud_contenedor']:.3f}")
    for nivel, b in bandas.items():
        print(f"  confianza {nivel:5s}: {b['fotos']:3d} fotos ({b['proporcion']:.1%}) exactitud {b['exactitud']} "
              f"material {b['exactitud_material']} contenedor {b['exactitud_contenedor']}")
    print('Política:', json.dumps(resultado['politica']['responde']),
          '| errores con confianza alta:', resultado['politica']['errores_con_confianza_alta'])
    print('Guardado en', SALIDA)


if __name__ == '__main__':
    main()

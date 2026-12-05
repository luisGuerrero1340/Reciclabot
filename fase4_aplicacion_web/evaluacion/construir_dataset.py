"""Construye datos/intenciones_final.csv = conjunto de la Fase 2 + frases nuevas para las intenciones débiles.

Las frases nuevas reparten entre varias intenciones los verbos y adjetivos genéricos («deposito», «usados»,
«roto») que en la Fase 2 provocaban confusiones, y refuerzan el vocabulario propio de cada material.
Uso (desde fase4_aplicacion_web):  python evaluacion/construir_dataset.py
"""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reciclabot_ia.texto import normalizar  # noqa: E402

ADICIONALES = {
    'papel_carton': ['¿dónde deposito las hojas de papel?', 'tengo cuadernos usados, ¿se reciclan?',
                     '¿las libretas viejas van con el papel?', '¿el cartón de huevo se recicla?',
                     '¿qué hago con cajas de cartón rotas?', 'tengo periódicos y cajas acumulados',
                     '¿los libros usados se pueden reciclar?', '¿el papel de oficina va con el cartón?'],
    'electronicos': ['¿dónde deposito mi celular viejo?', 'tengo una televisión descompuesta',
                     '¿qué hago con una tablet que se rompió?', 'tengo cargadores usados que ya no sirven',
                     '¿los cables viejos son residuos electrónicos?', '¿dónde tiro una computadora descompuesta?',
                     'se me rompió el celular, ¿dónde lo tiro?', '¿qué hago con baterías de laptop usadas?'],
    'peligrosos': ['¿dónde deposito el aceite usado de la cocina?', '¿dónde entrego los medicamentos que ya caducaron?',
                   'tengo pastillas vencidas en casa', '¿qué hago con un bote de pintura vacío?',
                   'tengo jeringas y agujas usadas', '¿dónde llevo el aceite de motor usado?',
                   '¿el thinner se puede tirar a la basura?', 'tengo productos químicos de limpieza caducados'],
    'metal': ['¿dónde deposito las latas de aluminio?', 'tengo latas de refresco aplastadas',
              '¿las latas de cerveza se reciclan?', 'tengo una olla de metal rota', '¿los clavos oxidados se reciclan?',
              'tengo tapas de metal usadas', '¿el aluminio de las latas se recicla?', '¿dónde tiro un sartén viejo?'],
    'vidrio': ['¿dónde deposito los frascos de vidrio?', 'tengo botellas de vidrio rotas',
               '¿el vaso de vidrio roto se recicla?', '¿dónde tiro un foco fundido?',
               '¿los frascos de vidrio usados se reciclan?', 'se rompió un espejo, ¿dónde lo tiro?',
               '¿qué hago con botellas de vidrio vacías?', '¿la loza rota va con el vidrio?'],
    'importancia': ['¿qué es el reciclaje y para qué sirve?', '¿por qué debería reciclar?',
                    '¿qué beneficios tiene separar la basura?', '¿qué pasa con el planeta si no separamos?',
                    '¿cuál es la importancia del reciclaje?', '¿reciclar realmente sirve de algo?',
                    '¿qué se logra al separar residuos?', '¿qué daño hace la basura mezclada?'],
    'acopio': ['¿dónde deposito mis reciclables separados?', '¿a dónde llevo las latas y botellas que junté?',
               '¿hay algún lugar donde reciban reciclables?', 'busco dónde entregar mis residuos separados'],
    'consejos': ['¿cómo puedo empezar a reducir mis residuos?', 'quiero llevar una vida más sustentable',
                 '¿qué hábitos ayudan a generar menos basura?', 'consejos para no desperdiciar tanto'],
    # Clase de rechazo: consultas ajenas al dominio (distintas de las 16 frases de prueba de la evaluación)
    'fuera_dominio': ['¿va a llover el fin de semana?', '¿qué temperatura hace hoy?', 'pon música de rock',
                      'quiero ordenar una hamburguesa', '¿dónde hay un buen restaurante?',
                      '¿quién es el presidente de Estados Unidos?', 'resuélveme esta ecuación',
                      'tradúceme esta frase al inglés', '¿cómo se escribe un currículum?',
                      'quiero reservar un hotel en Cancún', '¿a qué hora sale el vuelo?', '¿cuál es el precio del dólar?',
                      'cuéntame una historia de terror', '¿cuándo es el próximo partido del América?',
                      'recomiéndame una serie', 'necesito una cita en el dentista', '¿cómo bajo de peso rápido?',
                      'compra boletos para el concierto', '¿qué hora es en Japón?', 'dime un dato curioso de los gatos',
                      '¿cuál es la mejor marca de tenis?', 'escribe un correo para mi jefe', '¿quién canta esta canción?',
                      'explícame la segunda guerra mundial'],
}

if __name__ == '__main__':
    raiz = Path(__file__).resolve().parent.parent
    base = pd.read_csv(raiz / 'datos' / 'intenciones_fase2_base.csv', encoding='utf-8-sig').assign(origen='fase2')
    nuevas = pd.DataFrame([(f, i, 'final') for i, lista in ADICIONALES.items() for f in lista],
                          columns=['frase', 'intencion', 'origen'])
    final = pd.concat([base, nuevas], ignore_index=True)
    duplicadas = final[final['frase'].map(normalizar).duplicated(keep=False)]
    assert duplicadas.empty, f'Frases duplicadas:\n{duplicadas}'
    final.to_csv(raiz / 'datos' / 'intenciones_final.csv', index=False, encoding='utf-8-sig')
    print(f'{len(base)} frases de la Fase 2 + {len(nuevas)} nuevas = {len(final)} frases · '
          f'{final.intencion.nunique()} intenciones')
    print(final.groupby('intencion').size().sort_values().to_string())

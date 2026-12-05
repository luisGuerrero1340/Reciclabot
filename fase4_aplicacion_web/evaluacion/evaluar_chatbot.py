"""Evaluación final del componente textual (métricas del chatbot).

1. Compara por validación cruzada la configuración de la Fase 2 con la final.
2. Elige el umbral de rechazo y el corte de la regla de fusión con predicciones fuera de pliegue del conjunto
   de entrenamiento (el conjunto de prueba no interviene): el umbral que más consultas ajenas rechaza sin
   perder más de 5 puntos de exactitud dentro del dominio.
3. Mide en el conjunto de prueba el clasificador solo, el clasificador con umbral y el agente (clasificador +
   umbral + palabras clave).
4. Prueba el modelo de producción con frases nuevas, faltas de ortografía, consultas fuera de dominio y las
   consultas de prueba de la Fase 1.
Uso (desde fase4_aplicacion_web):  python evaluacion/evaluar_chatbot.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from reciclabot_ia import config  # noqa: E402
from reciclabot_ia.agente import CORTE_CONFLICTO, Agente, fusionar_intencion  # noqa: E402
from reciclabot_ia.texto import ClasificadorIntenciones, cargar_dataset, construir_modelo, detectar_materiales  # noqa: E402

SEMILLA = 42
EVID = RAIZ / 'evidencias'
EVID.mkdir(exist_ok=True)

FUERA_DOMINIO = ['¿Qué clima habrá mañana?', 'Necesito deshacerme de un colchón viejo', '¿Cuánto cuesta un boleto de avión?',
                 'Recomiéndame una película', 'Quiero pedir una pizza', '¿Cómo está el tráfico hoy?', 'Cuéntame un chiste',
                 '¿A qué hora juega México?', '¿Quién ganó el mundial?', 'Ayúdame con mi tarea de matemáticas',
                 '¿Cuál es la capital de Francia?', 'Quiero comprar un celular nuevo', '¿Qué receta me recomiendas?',
                 'Agenda una cita con el doctor', '¿Cuánto es 25 por 4?', 'Escríbeme un poema']
NUEVAS = [('¿En qué bote van las cáscaras de plátano?', 'organicos'), ('Tengo un montón de botellas de refresco', 'plastico'),
          ('¿Las cajas de huevo de cartón se reciclan?', 'papel_carton'), ('Se me rompió un vaso de vidrio', 'vidrio'),
          ('¿Qué hago con las latas de sardinas?', 'metal'), ('Mi celular ya no prende, ¿dónde lo tiro?', 'electronicos'),
          ('Tengo medicinas que ya caducaron', 'peligrosos'), ('¿Dónde tiro los pañales del bebé?', 'sanitarios'),
          ('¿Mañana pasa el camión de la basura?', 'recoleccion'), ('¿Dónde dejo mis botellas para reciclar?', 'acopio'),
          ('¿Cómo uso menos bolsas de plástico?', 'consejos'), ('¿Sirve de algo reciclar?', 'importancia'),
          ('Te paso una foto para que me digas qué es', 'clasificar_imagen'), ('Buenas tardes, ¿me ayudas?', 'saludo'),
          ('Muchas gracias por la ayuda', 'agradecimiento'), ('Nos vemos, que estés bien', 'despedida'),
          ('¿Qué temas sabes?', 'ayuda'), ('¿Dónde va la cáscara de aguacate?', 'organicos'),
          ('¿Qué hago con un control de tele que ya no sirve?', 'electronicos'),
          ('¿Las hojas de un cuaderno viejo se reciclan?', 'papel_carton'), ('Tengo un frasco de café vacío', 'vidrio'),
          ('¿Dónde va una lata de chiles?', 'metal'), ('¿Qué hago con el aceite que sobró de freír?', 'peligrosos'),
          ('¿Los cubrebocas usados dónde van?', 'sanitarios')]
FALTAS = [('Quiero tirar plastco', 'plastico'), ('donde tiro el vidiro', 'vidrio'), ('tengo pilaz usadas', 'electronicos'),
          ('cascaras de frta', 'organicos'), ('medicamntos caducados', 'peligrosos'), ('latas de alumnio', 'metal'),
          ('cajas de carton mojadas', 'papel_carton'), ('pañalez sucios', 'sanitarios')]
FASE1 = [('Hola', 'saludo'), ('¿Dónde tiro las cáscaras de fruta?', 'organicos'), ('Gracias', 'agradecimiento'),
         ('Buenos días', 'saludo'), ('¿Cómo separo las botellas de plástico?', 'plastico'),
         ('¿Y las bolsas de plástico?', 'plastico'), ('Adiós', 'despedida'),
         ('Tengo cajas de cartón y periódicos viejos', 'papel_carton'), ('¿Qué hago con una caja de pizza sucia?', 'papel_carton'),
         ('¿Los frascos de vidrio se reciclan?', 'vidrio'), ('¿Y los focos?', 'vidrio'), ('salir', 'despedida'),
         ('¿DÓNDE TIRO LAS LATAS DE ALUMINIO?', 'metal'), ('gracias', 'agradecimiento'),
         ('Tengo pilas usadas y un celular viejo', 'electronicos'), ('¿Dónde las puedo llevar?', 'acopio'),
         ('Se me caducaron unos medicamentos', 'peligrosos'), ('¿Y el aceite de cocina usado?', 'peligrosos'),
         ('¿Dónde van los pañales y el papel higiénico?', 'sanitarios'), ('Hasta luego', 'despedida'),
         ('¿Qué día pasa el camión de la basura?', 'recoleccion'), ('¿Hay un centro de acopio cerca?', 'acopio'),
         ('¿Qué puedes hacer?', 'ayuda'), ('Dame consejos para generar menos basura', 'consejos'),
         ('Perfecto, gracias', 'agradecimiento'), ('¿Por qué es importante reciclar?', 'importancia'),
         ('¿Qué clima habrá mañana?', 'desconocida'), ('Quiero tirar plastco', 'plastico'),
         ('¿Dónde tiro botellas de plástico y latas?', 'plastico')]


def macro(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
    return {'accuracy': round(float(accuracy_score(y, p)), 3), 'precision_macro': round(float(pr), 3),
            'recall_macro': round(float(rc), 3), 'f1_macro': round(float(f1), 3)}


def decidir(clases, puntajes, textos, umbral, corte, usar_claves=True):
    """Aplica umbral y, opcionalmente, la regla de fusión del agente a una matriz de puntajes del SVM."""
    salida = []
    for fila, texto in zip(puntajes, textos):
        mejor, p = clases[int(fila.argmax())], float(fila.max())
        intencion = mejor if (p >= umbral and mejor != 'fuera_dominio') else 'desconocida'
        if usar_claves:
            intencion, _ = fusionar_intencion(intencion, p, detectar_materiales(texto), corte)
        salida.append(intencion)
    return salida


def real(y):
    """En el sistema, la clase de rechazo «fuera_dominio» se comunica como «desconocida»."""
    return ['desconocida' if e == 'fuera_dominio' else e for e in y]


def main():
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    X2, y2 = cargar_dataset(RAIZ / 'datos' / 'intenciones_fase2_base.csv')
    Xf, yf = cargar_dataset(RAIZ / 'datos' / 'intenciones_final.csv')

    # 1) Comparación por validación cruzada
    comparacion = []
    for nombre, (X, y), tipo in [('Fase 2 · TF-IDF de palabras · datos de la Fase 2', (X2, y2), 'palabras'),
                                 ('TF-IDF de palabras + caracteres · datos de la Fase 2', (X2, y2), 'palabras+caracteres'),
                                 ('TF-IDF de palabras · datos finales', (Xf, yf), 'palabras'),
                                 ('Final · TF-IDF de palabras + caracteres · datos finales', (Xf, yf), 'palabras+caracteres')]:
        f1s = cross_val_score(construir_modelo(tipo), X, y, cv=skf, scoring='f1_macro')
        comparacion.append({'configuracion': nombre, 'clases': len(set(y)), 'frases': len(X),
                            'f1_cv': round(float(f1s.mean()), 3), 'desv': round(float(f1s.std()), 3)})
        print(f'{nombre:58s} F1 macro CV = {f1s.mean():.3f} ± {f1s.std():.3f}')

    # 2) Misma partición de prueba de la Fase 2
    a, b, ya, yb = train_test_split(X2, y2, test_size=0.25, stratify=y2, random_state=SEMILLA)
    prueba_fase2 = {t: macro(yb, construir_modelo(t).fit(a, ya).predict(b)) for t in ('palabras', 'palabras+caracteres')}
    print('Partición de la Fase 2:', prueba_fase2)

    # 3) Umbral y corte con predicciones fuera de pliegue del entrenamiento
    Xtr, Xte, ytr, yte = train_test_split(Xf, yf, test_size=0.25, stratify=yf, random_state=SEMILLA)
    clases = sorted(set(ytr))
    oof = cross_val_predict(construir_modelo(), Xtr, ytr, cv=skf, method='decision_function')
    rejilla = []
    dominio = np.array(ytr) != 'fuera_dominio'
    reales = np.array(real(ytr))
    for u in (-0.50, -0.40, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10):
        solo = np.array(decidir(clases, oof, Xtr, u, 0, usar_claves=False))
        for corte in (0.0, 0.1, 0.2, 0.3, 0.4):
            ag = np.array(decidir(clases, oof, Xtr, u, corte))
            acc_dom, rechazo = float(np.mean(ag[dominio] == reales[dominio])), float(np.mean(ag[~dominio] == 'desconocida'))
            rejilla.append({'umbral': u, 'corte': corte,
                            'acc_dominio_clasificador_umbral': round(float(np.mean(solo[dominio] == reales[dominio])), 3),
                            'acc_dominio_agente': round(acc_dom, 3), 'rechazo_fuera_dominio': round(rechazo, 3),
                            'criterio': round((acc_dom + rechazo) / 2, 4)})
    # Criterio: rechazar el máximo de consultas ajenas sin perder más de TOLERANCIA de exactitud dentro del dominio
    TOLERANCIA = 0.05
    tope = max(r['acc_dominio_agente'] for r in rejilla)
    candidatos = [r for r in rejilla if r['acc_dominio_agente'] >= tope - TOLERANCIA]
    mejor = max(candidatos, key=lambda r: (r['rechazo_fuera_dominio'], r['acc_dominio_agente'], r['umbral'], -r['corte']))
    UMBRAL, CORTE = mejor['umbral'], mejor['corte']
    sin_umbral = accuracy_score(np.array(ytr)[dominio], np.array(clases)[oof.argmax(1)][dominio])
    print(f'Fuera de pliegue (dominio): clasificador sin umbral {sin_umbral:.3f} · elegido {mejor}')
    for u in sorted({r['umbral'] for r in rejilla}):
        fila = max((r for r in rejilla if r['umbral'] == u), key=lambda r: r['criterio'])
        print(f"  umbral {u:+.2f} corte {fila['corte']}: dominio clasificador+umbral {fila['acc_dominio_clasificador_umbral']:.3f} · "
              f"dominio agente {fila['acc_dominio_agente']:.3f} · rechazo {fila['rechazo_fuera_dominio']:.3f} · criterio {fila['criterio']:.3f}")
    assert abs(UMBRAL - config.UMBRAL_TEXTO) < 1e-9 and abs(CORTE - CORTE_CONFLICTO) < 1e-9, \
        f'Actualiza config.UMBRAL_TEXTO={UMBRAL} y agente.CORTE_CONFLICTO={CORTE}'

    # 4) Conjunto de prueba
    modelo = construir_modelo().fit(Xtr, ytr)
    puntajes = modelo.decision_function(Xte)
    pred_clf = list(np.array(modelo.classes_)[puntajes.argmax(1)])
    pred_umbral = decidir(list(modelo.classes_), puntajes, Xte, UMBRAL, CORTE, usar_claves=False)
    pred_agente = decidir(list(modelo.classes_), puntajes, Xte, UMBRAL, CORTE)
    prueba = {'clasificador': macro(yte, pred_clf), 'clasificador_umbral': macro(real(yte), pred_umbral),
              'agente': macro(real(yte), pred_agente),
              'solo_palabras': macro(yte, construir_modelo('palabras').fit(Xtr, ytr).predict(Xte))}
    for k, v in prueba.items():
        print(f'Prueba · {k:20s} {v}')
    etiquetas = sorted(set(real(yte)) | set(pred_agente))
    rep = classification_report(real(yte), pred_agente, labels=etiquetas, output_dict=True, zero_division=0)
    errores = [{'frase': f, 'real': r, 'predicha': p} for f, r, p in zip(Xte, real(yte), pred_agente) if r != p]
    matriz = confusion_matrix(real(yte), pred_agente, labels=etiquetas)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(matriz, annot=True, fmt='d', cmap='Greens', cbar=False, xticklabels=etiquetas, yticklabels=etiquetas,
                linewidths=0.5, linecolor='white', annot_kws={'size': 8}, ax=ax)
    ax.set_xlabel('Intención que decide el sistema'); ax.set_ylabel('Intención real')
    ax.set_title('Matriz de confusión · chatbot final (clasificador + umbral + palabras clave) · conjunto de prueba')
    plt.xticks(rotation=45, ha='right'); plt.tight_layout()
    fig.savefig(EVID / 'matriz_confusion_chatbot.png', dpi=200); plt.close(fig)

    # 5) Modelo de producción (todas las frases) con casos nuevos, a través del agente
    agente = Agente(ClasificadorIntenciones(frases=Xf, etiquetas=yf, umbral=UMBRAL), CORTE)

    def evaluar(lista):
        filas = []
        for texto, esperada in lista:
            t = agente.interpretar_texto(texto)
            filas.append({'frase': texto, 'esperada': esperada, 'predicha': t['intencion_final'],
                          'puntaje': round(t['puntaje'], 2), 'fuente': t['fuente']})
        return sum(f['esperada'] == f['predicha'] for f in filas), filas

    conjuntos = {'nuevas': NUEVAS, 'faltas': FALTAS, 'fuera_dominio': [(t, 'desconocida') for t in FUERA_DOMINIO],
                 'fase1': FASE1}
    externos = {}
    for nombre, lista in conjuntos.items():
        ok, filas = evaluar(lista)
        externos[nombre] = {'aciertos': ok, 'total': len(lista), 'detalle': filas}
        print(f'{nombre:14s} {ok}/{len(lista)}')
        for f in filas:
            if f['esperada'] != f['predicha']:
                print('   ✗', f)

    resultados = {
        'dataset': {'frases': len(Xf), 'clases': len(clases), 'fase2': len(X2), 'nuevas': len(Xf) - len(X2),
                    'entrenamiento': len(Xtr), 'prueba': len(Xte)},
        'comparacion_cv': comparacion, 'prueba_particion_fase2': prueba_fase2,
        'seleccion': {'umbral': UMBRAL, 'corte': CORTE, 'acc_dominio_sin_umbral': round(float(sin_umbral), 3),
                      'tolerancia': TOLERANCIA, 'acc_dominio_maxima': tope, 'elegido': mejor, 'rejilla': rejilla},
        'prueba': prueba, 'prueba_final': prueba['agente'],
        'reporte': {c: {k: round(float(v), 3) for k, v in rep[c].items()} for c in etiquetas},
        'errores': errores, 'etiquetas': etiquetas, 'matriz': matriz.tolist(), **externos,
    }
    (EVID / 'metricas_chatbot.json').write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding='utf-8')
    print('Guardado evidencias/metricas_chatbot.json')


if __name__ == '__main__':
    main()

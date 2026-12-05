# -*- coding: utf-8 -*-
"""
ReciclaBot - Fase 3: clasificador de imágenes e integración multimodal
(componente visual del Avance 2, MBIA2602 - Desarrollo de aplicaciones con Inteligencia Artificial).
TrashNet + ResNet50 con transferencia de aprendizaje, evaluación con 5 evidencias e integración
con el clasificador de intenciones de la Fase 2. Mismo código que Proyecto_Fase3_ReciclaBot.ipynb.

Uso (desde esta carpeta):  pip install -r ../requirements.txt
                           python reciclabot_multimodal.py
"""
import os, sys, io, re, json, time, zipfile, shutil, subprocess, unicodedata, warnings, contextlib
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
warnings.filterwarnings('ignore')
assert sys.version_info >= (3, 10), 'Se requiere Python 3.10 o superior.'
# En Colab: %pip -q install nltk==3.9.1
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import sklearn
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support, classification_report,
                             confusion_matrix)
from sklearn.utils.class_weight import compute_class_weight

SEMILLA = 42
tf.keras.utils.set_random_seed(SEMILLA)          # resultados reproducibles
tf.config.experimental.enable_op_determinism()
EVID = Path('evidencias'); EVID.mkdir(exist_ok=True)
MODELOS = Path('modelos'); MODELOS.mkdir(exist_ok=True)
REPO = 'https://github.com/luisGuerrero1340/Reciclabot.git'
GPU = tf.config.list_physical_devices('GPU')
print('Python:', sys.version.split()[0], '| TensorFlow:', tf.__version__, '| scikit-learn:', sklearn.__version__,
      '| NLTK:', nltk.__version__)
print('GPU:', GPU or 'no disponible (funciona en CPU, más lento)')

if __name__ == '__main__':
    RAIZ = Path('tn/dataset-resized')
    if not RAIZ.exists():                                        # descarga TrashNet (sólo la primera vez)
        if not Path('trashnet').exists():
            subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/garythung/trashnet'], check=True)
        with zipfile.ZipFile('trashnet/data/dataset-resized.zip') as z:
            z.extractall('tn')

    CARPETAS = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']             # carpeta = etiqueta
    CLASES = ['cartón', 'vidrio', 'metal', 'papel', 'plástico', 'basura (no reciclable)']
    CLASES_CORTAS = ['cartón', 'vidrio', 'metal', 'papel', 'plástico', 'basura']

    archivos, etiquetas_img = [], []
    for numero, carpeta in enumerate(CARPETAS):
        fotos = sorted(p.as_posix() for p in (RAIZ / carpeta).glob('*.jpg'))
        archivos += fotos
        etiquetas_img += [numero] * len(fotos)
    archivos = np.array(archivos)
    etiquetas_img = np.array(etiquetas_img)

    # Relación de cada clase con ReciclaBot: intención de la base de conocimiento, contenedor y consejo
    INFO_CLASE = {
        0: {'intencion': 'papel_carton', 'contenedor': 'inorgánicos reciclables (papel y cartón)',
            'consejo': 'Aplánalo y verifica que esté limpio y seco.'},
        1: {'intencion': 'vidrio', 'contenedor': 'inorgánicos reciclables (vidrio)',
            'consejo': 'Enjuágalo y retira la tapa; no lo mezcles con focos, espejos ni cerámica.'},
        2: {'intencion': 'metal', 'contenedor': 'inorgánicos reciclables (metales)',
            'consejo': 'Enjuágalo y, si es una lata, aplástala.'},
        3: {'intencion': 'papel_carton', 'contenedor': 'inorgánicos reciclables (papel y cartón)',
            'consejo': 'Debe estar limpio y seco; el papel con grasa o encerado no se recicla.'},
        4: {'intencion': 'plastico', 'contenedor': 'inorgánicos reciclables (plásticos)',
            'consejo': 'Vacíalo, enjuágalo y aplástalo.'},
        5: {'intencion': 'sanitarios', 'contenedor': 'inorgánicos no reciclables',
            'consejo': 'Si tiene alguna parte reciclable, sepárala antes de tirarlo.'},
    }
    CONTENEDOR_ID = np.array([0, 1, 2, 0, 3, 4])                 # cartón y papel comparten contenedor

    conteo = pd.DataFrame({'carpeta': CARPETAS, 'clase': CLASES, 'fotos': np.bincount(etiquetas_img),
                           'intención ReciclaBot': [INFO_CLASE[i]['intencion'] for i in range(6)],
                           'contenedor': [INFO_CLASE[i]['contenedor'] for i in range(6)]})
    print(len(archivos), 'fotografías en', len(CARPETAS), 'clases\n')
    print(conteo.to_string(index=False))

    fig, axs = plt.subplots(1, 6, figsize=(15, 2.9))
    for i, ax in enumerate(axs):
        ax.imshow(plt.imread(archivos[etiquetas_img == i][0]))
        ax.set_title(f'{CLASES_CORTAS[i]} ({np.sum(etiquetas_img == i)})', fontsize=10)
        ax.axis('off')
    plt.tight_layout()
    fig.savefig(EVID / 'muestras_clases.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    indices = np.arange(len(archivos))
    tr, resto = train_test_split(indices, test_size=0.30, stratify=etiquetas_img, random_state=SEMILLA)
    va, te = train_test_split(resto, test_size=0.50, stratify=etiquetas_img[resto], random_state=SEMILLA)
    particion = pd.DataFrame({g: np.bincount(etiquetas_img[ix], minlength=6) for g, ix in
                              [('entrenamiento', tr), ('validación', va), ('prueba', te)]}, index=CLASES)
    particion.loc['total'] = particion.sum()
    print(f'Entrenamiento: {len(tr)} · Validación: {len(va)} · Prueba: {len(te)}\n')
    print(particion.to_string())

    base = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3), pooling='avg')
    base.trainable = False                                      # base congelada


    def cargar(ruta, reflejar=False):
        """Lee una foto, la redimensiona a 224x224 y, si se pide, la refleja horizontalmente."""
        img = tf.io.decode_jpeg(tf.io.read_file(ruta), channels=3)
        img = tf.image.resize(img, (224, 224))
        return tf.image.flip_left_right(img) if reflejar else img


    def extraer(rutas, reflejar=False, lote=32):
        """Pasa las fotos por ResNet50 y devuelve un vector de 2,048 valores por foto."""
        ds = (tf.data.Dataset.from_tensor_slices(list(rutas))
              .map(lambda r: preprocess_input(cargar(r, reflejar)), num_parallel_calls=tf.data.AUTOTUNE)
              .batch(lote).prefetch(tf.data.AUTOTUNE))
        return base.predict(ds, verbose=0)


    CACHE = Path('caracteristicas_resnet50.npz')                # evita repetir la extracción en nuevas ejecuciones
    inicio = time.time()
    cache_valida = False
    if CACHE.exists():
        c = np.load(CACHE)
        cache_valida = c['archivos'].tolist() == archivos.tolist() and np.array_equal(c['tr'], tr)
    if cache_valida:
        F, F_reflejo = c['F'], c['F_reflejo']
        origen = 'caché'
    else:
        F = extraer(archivos)                                   # todas las fotos, sin aumento
        F_reflejo = extraer(archivos[tr], reflejar=True)        # aumento: sólo entrenamiento
        np.savez_compressed(CACHE, archivos=archivos, tr=tr, F=F, F_reflejo=F_reflejo)
        origen = 'ResNet50'
    segundos_extraccion = time.time() - inicio
    print(f'Características ({origen}): {F.shape} · reflejadas de entrenamiento: {F_reflejo.shape} · '
          f'{segundos_extraccion:.0f} s')

    X_img_tr = np.concatenate([F[tr], F_reflejo])               # originales + reflejadas
    y_img_tr = np.concatenate([etiquetas_img[tr], etiquetas_img[tr]])
    pesos = dict(enumerate(compute_class_weight('balanced', classes=np.arange(6), y=etiquetas_img[tr])))
    print('Pesos por clase:', {CLASES_CORTAS[k]: round(float(v), 2) for k, v in pesos.items()})

    cabeza = models.Sequential([layers.Input((2048,)), layers.Dropout(0.4), layers.Dense(6, activation='softmax')],
                               name='cabeza_reciclabot')
    cabeza.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    parar = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
    historia = cabeza.fit(X_img_tr, y_img_tr, validation_data=(F[va], etiquetas_img[va]), epochs=60, batch_size=32,
                          class_weight=pesos, callbacks=[parar], verbose=0)
    h = historia.history
    epocas = len(h['loss'])
    mejor_epoca = int(np.argmin(h['val_loss'])) + 1

    # Modelo visual completo: foto -> ResNet50 congelada -> cabeza entrenada
    entrada = layers.Input((224, 224, 3))
    modelo_visual = models.Model(entrada, cabeza(base(entrada, training=False)), name='reciclabot_resnet50')
    entrenables = int(sum(np.prod(w.shape) for w in modelo_visual.trainable_weights))
    congelados = int(sum(np.prod(w.shape) for w in modelo_visual.non_trainable_weights))
    modelo_visual.summary(print_fn=lambda *a, **k: print(a[0]))
    print(f'Épocas: {epocas} (mejores pesos en la época {mejor_epoca}) · parámetros entrenados: {entrenables:,} · '
          f'congelados: {congelados:,}')
    print(f"Validación en la mejor época: accuracy {h['val_accuracy'][mejor_epoca - 1]:.3f} · "
          f"pérdida {h['val_loss'][mejor_epoca - 1]:.3f}")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, clave, titulo in [(axs[0], 'accuracy', 'Accuracy'), (axs[1], 'loss', 'Pérdida')]:
        ax.plot(range(1, epocas + 1), h[clave], color='#1F4E79', lw=2, label='Entrenamiento')
        ax.plot(range(1, epocas + 1), h['val_' + clave], color='#B45309', lw=2, label='Validación')
        ax.axvline(mejor_epoca, color='#888888', ls='--', lw=1)
        ax.set_title(titulo, fontsize=10); ax.set_xlabel('Época'); ax.grid(alpha=0.3)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axs[0].legend(frameon=False)
    plt.tight_layout()
    fig.savefig(EVID / 'curvas_entrenamiento.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    P = cabeza.predict(F[te], verbose=0)                       # 6 probabilidades por foto de prueba
    pred_img = P.argmax(axis=1)
    y_img_te = etiquetas_img[te]
    acc_img = accuracy_score(y_img_te, pred_img)
    prec_img, rec_img, f1_img, _ = precision_recall_fscore_support(y_img_te, pred_img, average='macro', zero_division=0)
    print(f'1 Accuracy:          {acc_img:.3f}')
    print(f'2 Precision (macro): {prec_img:.3f}')
    print(f'3 Recall (macro):    {rec_img:.3f}')
    print(f'4 F1-score (macro):  {f1_img:.3f}\n')
    reporte_img = classification_report(y_img_te, pred_img, target_names=CLASES, digits=3, zero_division=0)
    print('Reporte por clase\n' + reporte_img)

    matriz_img = confusion_matrix(y_img_te, pred_img)
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    sns.heatmap(matriz_img, annot=True, fmt='d', cmap='Blues', cbar=False, xticklabels=CLASES_CORTAS,
                yticklabels=CLASES_CORTAS, linewidths=0.5, linecolor='white', ax=ax)
    ax.set_xlabel('Clase predicha'); ax.set_ylabel('Clase real')
    ax.set_title('5 · Matriz de confusión · ResNet50 (conjunto de prueba)')
    plt.tight_layout()
    fig.savefig(EVID / 'matriz_confusion_imagenes.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    confianza = P.max(axis=1)
    errores_idx = [k for k in np.argsort(-confianza) if pred_img[k] != y_img_te[k]]
    muestra = errores_idx[:6]
    if muestra:
        fig, axs = plt.subplots(1, len(muestra), figsize=(2.6 * len(muestra), 3.0))
        for ax, k in zip(np.atleast_1d(axs), muestra):
            ax.imshow(plt.imread(archivos[te[k]])); ax.axis('off')
            ax.set_title(f'Real: {CLASES_CORTAS[y_img_te[k]]}\nDijo: {CLASES_CORTAS[pred_img[k]]} ({confianza[k]:.0%})',
                         fontsize=9, color='#9B2C2C')
        plt.tight_layout()
        fig.savefig(EVID / 'errores_mayor_confianza.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
    print(f'Errores en prueba: {len(errores_idx)} de {len(te)}')
    for k in muestra:
        print(f'  {Path(archivos[te[k]]).name:18s} real: {CLASES_CORTAS[y_img_te[k]]:8s} → {CLASES_CORTAS[pred_img[k]]:8s} '
              f'({confianza[k]:.0%})')

    UMBRAL_IMG = 0.60
    alta = confianza >= UMBRAL_IMG
    acc_alta = accuracy_score(y_img_te[alta], pred_img[alta])
    acc_baja = accuracy_score(y_img_te[~alta], pred_img[~alta]) if (~alta).any() else float('nan')
    acc_contenedor = float(np.mean(CONTENEDOR_ID[pred_img] == CONTENEDOR_ID[y_img_te]))
    acc_contenedor_alta = float(np.mean(CONTENEDOR_ID[pred_img[alta]] == CONTENEDOR_ID[y_img_te[alta]]))
    errores_seguros = int(np.sum((pred_img != y_img_te) & alta))
    print(f'\nFotos con confianza < {UMBRAL_IMG:.0%}: {(~alta).mean():.1%} ({(~alta).sum()}) → el asistente pide confirmación')
    print(f'Accuracy con confianza ≥ {UMBRAL_IMG:.0%}: {acc_alta:.3f} ({alta.sum()} fotos) · con confianza baja: {acc_baja:.3f}')
    print(f'Errores que superan el umbral (el asistente respondería mal con seguridad): {errores_seguros}')
    print(f'Accuracy a nivel contenedor (cartón y papel = mismo contenedor): {acc_contenedor:.3f} · '
          f'en respuestas con confianza ≥ {UMBRAL_IMG:.0%}: {acc_contenedor_alta:.3f}')

    _, rec_c, f1_c, n_c = precision_recall_fscore_support(y_img_te, pred_img, zero_division=0)
    print('\nClases de la más débil a la más fuerte:')
    for c in np.argsort(f1_c):
        print(f'  {CLASES[c]:24s} recall {rec_c[c]:.3f} · F1 {f1_c[c]:.3f} · {n_c[c]} fotos de prueba')

    def localizar(relativa):
        """Busca un archivo del repositorio; en Colab clona el repositorio la primera vez."""
        for raiz in (Path('..'), Path('.'), Path('repo_reciclabot')):
            if (raiz / relativa).exists():
                return raiz / relativa
        subprocess.run(['git', 'clone', '-q', '--depth', '1', REPO, 'repo_reciclabot'], check=True)
        return Path('repo_reciclabot') / relativa


    sys.path.insert(0, str(localizar('fase1_chatbot_reglas')))
    with contextlib.redirect_stdout(io.StringIO()):
        import reciclabot as fase1                              # base de conocimiento y detector de palabras clave (Fase 1)

    dataset_texto = pd.read_csv(localizar('fase2_clasificador_intenciones/datos/intenciones_fase2.csv'), encoding='utf-8-sig')
    frases, etiquetas_txt = dataset_texto['frase'].tolist(), dataset_texto['intencion'].tolist()

    stemmer = SnowballStemmer('spanish')
    tokenizador = RegexpTokenizer(r'\w+')


    def normalizar(texto):
        texto = unicodedata.normalize('NFD', texto.lower().strip())
        texto = ''.join(c for c in texto if unicodedata.category(c) != 'Mn')
        return re.sub(r'\s+', ' ', texto)


    SW = {normalizar(p) for p in stopwords.words('spanish')} - {'como', 'donde', 'cuando', 'que', 'cual', 'por', 'para',
                                                                 'no', 'hasta'}


    def preprocesar(texto):
        """Tokenización, normalización, eliminación de stopwords y stemming (igual que en la Fase 2)."""
        tokens = [normalizar(t) for t in tokenizador.tokenize(texto.lower())]
        return ' '.join(stemmer.stem(t) for t in tokens if t not in SW)


    X_txt = [preprocesar(t) for t in frases]
    Xa, Xb, ya, yb = train_test_split(X_txt, etiquetas_txt, test_size=0.25, stratify=etiquetas_txt, random_state=SEMILLA)
    pred_txt = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC()).fit(Xa, ya).predict(Xb)
    acc_txt, f1_txt = accuracy_score(yb, pred_txt), f1_score(yb, pred_txt, average='macro')
    ref = json.loads(localizar('fase2_clasificador_intenciones/evidencias/resultados.json').read_text(encoding='utf-8'))
    acc_ref = ref['metricas_prueba']['TF-IDF + SVM']['accuracy']
    print(f'Componente textual reproducido: {len(frases)} frases · {len(set(etiquetas_txt))} intenciones · '
          f'accuracy {acc_txt:.3f} · F1 macro {f1_txt:.3f} (Fase 2: accuracy {acc_ref:.3f})')
    assert abs(acc_txt - acc_ref) < 0.01, 'El componente textual no coincide con el de la Fase 2.'

    modelo_texto = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC()).fit(X_txt, etiquetas_txt)
    UMBRAL_TEXTO = -0.30


    def identificar_intencion(texto):
        """Operación 1: texto -> (intención, puntaje del SVM). Texto vacío y umbral como en la Fase 2."""
        if not normalizar(texto):
            return 'vacio', 0.0
        puntajes = modelo_texto.decision_function([preprocesar(texto)])[0]
        i = int(np.argmax(puntajes))
        if puntajes[i] < UMBRAL_TEXTO:
            return 'desconocida', float(puntajes[i])
        return modelo_texto.classes_[i], float(puntajes[i])


    RESPUESTAS = {i['intencion']: i['respuesta'] for i in fase1.INTENCIONES_TEMATICAS + fase1.REGLAS_CONVERSACIONALES}
    RESPUESTAS.update(fase1.RESPUESTAS_ESPECIALES)
    RESPUESTAS['clasificar_imagen'] = ('¡Claro! Adjunta la foto del residuo y te digo de qué material parece, en qué '
                                       'contenedor va y cómo prepararlo.')
    for t in ['Te mando una foto de mi basura', '¿Dónde tiro las latas?', '¿Qué clima habrá mañana?']:
        print(f'  {t:34s} → {identificar_intencion(t)[0]} ({identificar_intencion(t)[1]:+.2f})')

    CONVERSACIONALES = {'saludo', 'despedida', 'agradecimiento', 'ayuda'}
    MATERIALES = {'organicos': 'residuos orgánicos', 'plastico': 'plástico', 'papel_carton': 'papel o cartón',
                  'vidrio': 'vidrio', 'metal': 'metal', 'electronicos': 'electrónicos o pilas',
                  'peligrosos': 'residuos peligrosos', 'sanitarios': 'residuos sanitarios'}


    def primera_frase(texto):
        corte = texto.find('. ')
        return texto[:corte + 1] if corte > 0 else texto


    def material_mencionado(texto):
        """Usa el detector de palabras clave de la Fase 1 para saber si el mensaje nombra un material."""
        limpio, raices = fase1.normalizar(texto), fase1.preprocesar(texto)
        puntajes = {i['intencion']: fase1.puntuar(limpio, raices, i) for i in fase1.INTENCIONES_TEMATICAS
                    if i['intencion'] in MATERIALES}
        mejor = max(puntajes, key=puntajes.get)
        return mejor if puntajes[mejor] > 0 else None


    def clasificar_imagen(ruta):
        """Operación 2: foto -> 6 probabilidades (ResNet50 congelada + cabeza entrenada)."""
        return modelo_visual.predict(preprocess_input(cargar(ruta)[None]), verbose=0)[0]


    def responder_multimodal(texto, imagen=None, umbral=UMBRAL_IMG):
        """Procesa el texto, clasifica la imagen si corresponde e interpreta y comunica el resultado."""
        r = {'entrada': texto, 'imagen': Path(imagen).name if imagen else None, 'operaciones': ['texto']}
        intencion, puntaje = identificar_intencion(texto)                      # ---- Operación 1
        r.update(intencion=intencion, puntaje=round(puntaje, 2), clase=None, confianza=None)
        usa_imagen = intencion == 'clasificar_imagen' or (imagen is not None and intencion not in CONVERSACIONALES)
        if not usa_imagen:
            r['respuesta'] = RESPUESTAS[intencion]
            return r
        if imagen is None:
            r['respuesta'] = RESPUESTAS['clasificar_imagen']                  # pide la foto
            return r
        p = clasificar_imagen(imagen)                                          # ---- Operación 2
        orden = np.argsort(p)[::-1]
        c1, c2 = int(orden[0]), int(orden[1])
        r.update(clase=CLASES[c1], confianza=round(float(p[c1]), 3))
        r['operaciones'] += ['imagen', 'comunicacion']                         # ---- Operación 3
        if p[c1] < umbral:
            r['respuesta'] = (f'No estoy seguro: podría ser {CLASES[c1]} ({p[c1]:.0%}) o {CLASES[c2]} ({p[c2]:.0%}). '
                              '¿Puedes enviar otra foto con mejor luz y el objeto completo, o decirme de qué material es?')
            return r
        info = INFO_CLASE[c1]
        respuesta = f'La foto parece {CLASES[c1]} (confianza {p[c1]:.0%}). Va en {info["contenedor"]}. {info["consejo"]}'
        mencionado = material_mencionado(texto)
        if mencionado and mencionado != info['intencion']:
            respuesta += (f' Nota: en tu mensaje mencionas {MATERIALES[mencionado]}, pero la foto no lo parece. '
                          f'Si el objeto sí es de {MATERIALES[mencionado]}: {primera_frase(RESPUESTAS[mencionado])}')
        r['respuesta'] = respuesta
        return r


    # Comprobación: la función completa (foto -> ResNet50 -> cabeza) coincide con la evaluación por características
    assert np.allclose(clasificar_imagen(archivos[te[0]]), P[0], atol=1e-3)
    print('responder_multimodal lista · predicción foto a foto coincide con la evaluación ✔')

    aciertos = np.where(pred_img == y_img_te)[0]


    def foto_de(clase):
        """Foto de prueba de esa clase que el modelo reconoce con mayor confianza."""
        candidatos = [k for k in aciertos if y_img_te[k] == clase]
        return archivos[te[max(candidatos, key=lambda k: confianza[k])]]


    dudosas = np.where(confianza < UMBRAL_IMG)[0]
    k_duda = dudosas[np.argmin(np.abs(confianza[dudosas] - 0.5))] if len(dudosas) else int(np.argmin(confianza))
    CONVERSACION = [
        ('Hola', None),
        ('Te mando una foto, ¿qué tipo de residuo es?', foto_de(1)),
        ('¿En qué contenedor va esto?', foto_de(0)),
        ('Analiza esta imagen, por favor', archivos[te[k_duda]]),
        ('¿Dónde tiro esta botella de vidrio?', foto_de(4)),
        ('Quiero clasificar una foto', None),
        ('¿Qué hago con las pilas usadas?', None),
        ('¿Qué clima habrá mañana?', None),
        ('Gracias, adiós', None),
    ]
    reales = {Path(a).name: CLASES[etiquetas_img[i]] for i, a in enumerate(archivos)}
    dir_demo = EVID / 'conversacion'
    dir_demo.mkdir(exist_ok=True)
    demo = []
    for texto, foto in CONVERSACION:
        r = responder_multimodal(texto, foto)
        if foto is not None:
            shutil.copy(foto, dir_demo / Path(foto).name)
            r['clase_real'] = reales[Path(foto).name]
        demo.append(r)
        print('👤 Usuario   :', texto, f'  [foto: {r["imagen"]}, real: {r["clase_real"]}]' if foto else '')
        detalle = f'{r["intencion"]} {r["puntaje"]:+.2f}' + (f' | {r["clase"]} {r["confianza"]:.0%}' if r['clase'] else '')
        print(f'🤖 ReciclaBot [{detalle}]: {r["respuesta"]}\n')

    import textwrap
    fig, axs = plt.subplots(len(demo), 2, figsize=(11, 1.25 * len(demo)), gridspec_kw={'width_ratios': [1, 7.5]})
    for (ax_img, ax_txt), (texto, foto), r in zip(axs, CONVERSACION, demo):
        ax_img.axis('off'); ax_txt.axis('off')
        if foto is not None:
            ax_img.imshow(plt.imread(foto))
        detalle = f'intención: {r["intencion"]} ({r["puntaje"]:+.2f})'
        if r['clase']:
            detalle += f' · imagen: {r["clase"]} ({r["confianza"]:.0%})'
        ax_txt.text(0, 0.95, f'Usuario: {texto}', fontsize=8.5, fontweight='bold', va='top', color='#1B5E20')
        ax_txt.text(0, 0.68, detalle, fontsize=7.5, va='top', color='#555555')
        ax_txt.text(0, 0.45, '\n'.join(textwrap.wrap('ReciclaBot: ' + r['respuesta'], 125)), fontsize=7.5, va='top',
                    color='#1F4E79')
    plt.tight_layout()
    fig.savefig(EVID / 'conversacion_multimodal.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Integración sobre todas las fotos de prueba (mismo flujo de la operación 3)
    cobertura = float(alta.mean())
    print(f'Integración en {len(te)} fotos de prueba: responde con material y contenedor en {cobertura:.1%} de los casos '
          f'(contenedor correcto en {acc_contenedor_alta:.1%}) y pide aclaración en {1 - cobertura:.1%}.')

    pd.DataFrame({'archivo': [Path(a).name for a in archivos[te]], 'real': [CLASES[i] for i in y_img_te],
                  'predicha': [CLASES[i] for i in pred_img], 'confianza': confianza.round(3),
                  'correcto': pred_img == y_img_te}).to_csv(EVID / 'predicciones_prueba.csv', index=False, encoding='utf-8-sig')
    (EVID / 'reporte_clasificacion_imagenes.txt').write_text(reporte_img, encoding='utf-8')
    (EVID / 'conversacion_multimodal.txt').write_text('\n'.join(
        f"Usuario: {r['entrada']}" + (f"  [foto: {r['imagen']}, real: {r['clase_real']}]" if r['imagen'] else '') +
        f"\nReciclaBot [{r['intencion']} {r['puntaje']:+.2f}" + (f" | {r['clase']} {r['confianza']:.0%}" if r['clase'] else '') +
        f"]: {r['respuesta']}\n" for r in demo), encoding='utf-8')
    cabeza.save(MODELOS / 'cabeza_resnet50_trashnet.keras')

    reporte_dict = classification_report(y_img_te, pred_img, target_names=CLASES, output_dict=True, zero_division=0)
    resultados = {
        'dataset': {'total': int(len(archivos)), 'por_clase': dict(zip(CLASES, np.bincount(etiquetas_img).tolist())),
                    'entrenamiento': int(len(tr)), 'validacion': int(len(va)), 'prueba': int(len(te)),
                    'entrenamiento_aumentado': int(len(X_img_tr)),
                    'particion': {c: particion.loc[c].astype(int).tolist() for c in CLASES}},
        'modelo': {'base': 'ResNet50 (ImageNet, congelada)', 'parametros_entrenables': entrenables,
                   'parametros_congelados': congelados, 'epocas': epocas, 'mejor_epoca': mejor_epoca,
                   'val_accuracy': round(float(h['val_accuracy'][mejor_epoca - 1]), 3),
                   'pesos_clase': {CLASES_CORTAS[k]: round(float(v), 2) for k, v in pesos.items()},
                   'segundos_extraccion': round(segundos_extraccion), 'dispositivo': 'GPU' if GPU else 'CPU'},
        'metricas': {'accuracy': round(acc_img, 3), 'precision_macro': round(prec_img, 3),
                     'recall_macro': round(rec_img, 3), 'f1_macro': round(f1_img, 3)},
        'reporte_clases': {c: {k: round(v, 3) for k, v in reporte_dict[c].items()} for c in CLASES},
        'matriz': matriz_img.tolist(), 'clases': CLASES, 'clases_cortas': CLASES_CORTAS,
        'errores': {'total': len(errores_idx), 'top': [{'archivo': Path(archivos[te[k]]).name, 'real': CLASES[y_img_te[k]],
                                                         'predicha': CLASES[pred_img[k]], 'confianza': round(float(confianza[k]), 3)}
                                                        for k in muestra]},
        'confianza': {'umbral': UMBRAL_IMG, 'baja': int((~alta).sum()), 'pct_baja': round(float((~alta).mean()), 3),
                      'acc_alta': round(float(acc_alta), 3), 'acc_baja': round(float(acc_baja), 3),
                      'errores_seguros': errores_seguros},
        'acc_contenedor': round(acc_contenedor, 3), 'acc_contenedor_alta': round(acc_contenedor_alta, 3),
        'texto': {'accuracy': round(acc_txt, 3), 'f1_macro': round(f1_txt, 3), 'accuracy_fase2': acc_ref},
        'demo': demo,
        'versiones': {'python': sys.version.split()[0], 'tensorflow': tf.__version__, 'sklearn': sklearn.__version__},
    }
    (EVID / 'resultados_imagenes.json').write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding='utf-8')
    with zipfile.ZipFile('Evidencias_Fase3_ReciclaBot.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for archivo in sorted(EVID.rglob('*')) + [MODELOS / 'cabeza_resnet50_trashnet.keras']:
            if archivo.is_file():
                z.write(archivo, arcname=archivo.as_posix())
    print('Evidencias:', sorted(a.name for a in EVID.iterdir()))
    DESCARGAR = False   # Cambia a True para descargar el ZIP desde Colab
    if DESCARGAR:
        from google.colab import files
        files.download('Evidencias_Fase3_ReciclaBot.zip')

    print('RESUMEN PARA EL ANÁLISIS\n')
    print(f'Texto  (Fase 2) · accuracy {acc_txt:.3f} · F1 macro {f1_txt:.3f}')
    print(f'Imagen (Fase 3) · accuracy {acc_img:.3f} · precision {prec_img:.3f} · recall {rec_img:.3f} · F1 macro {f1_img:.3f}')
    print(f'Contenedor correcto: {acc_contenedor:.3f} · confianza < {UMBRAL_IMG:.0%}: {(~alta).mean():.1%} de las fotos')

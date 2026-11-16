# -*- coding: utf-8 -*-
"""
ReciclaBot - Proyecto Fase 2 (MBIA2602 - Desarrollo de aplicaciones con Inteligencia Artificial)
Componente de PLN: dataset de intenciones, preprocesamiento con NLTK, TF-IDF/BoW,
Naive Bayes/SVM, evaluación e integración con el chatbot de la Fase 1.
Mismo código que el notebook Proyecto_Fase2_ReciclaBot.ipynb.

Uso:  pip install -r requirements.txt
      python reciclabot_v2.py
"""
import sys, re, json, unicodedata, warnings
assert sys.version_info >= (3, 10), 'Se requiere Python 3.10 o superior.'
warnings.filterwarnings('ignore')
# En Colab: %pip -q install nltk==3.9.1 scikit-learn pandas seaborn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import sklearn
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report,
                             confusion_matrix)
SEMILLA = 42
np.random.seed(SEMILLA)
print('Python:', sys.version.split()[0], '| NLTK:', nltk.__version__, '| scikit-learn:', sklearn.__version__)

if __name__ == '__main__':
    # ---------------------------------------------------------------------------------
    # CONJUNTO DE DATOS: 17 intenciones x 24 frases. Las 16 primeras provienen del diseño
    # conversacional de la Fase 1; «clasificar_imagen» prepara la integración de la Fase 3.
    # ---------------------------------------------------------------------------------
    INTENCIONES = {
        'saludo': [
            'hola', 'hola, buenos días', 'buenas tardes', 'buenas noches, ¿estás ahí?', 'qué tal', 'hola ReciclaBot',
            'hey, hola', 'buen día', 'saludos', 'hola, ¿cómo estás?', 'qué onda', 'buenas', 'hola de nuevo',
            'hola, ¿me puedes ayudar?', 'muy buenos días', 'hola, buenas tardes', 'hola bot', 'buenos días, ReciclaBot',
            'hola, ¿qué tal?', 'hola, ¿cómo va todo?', 'saludos, buen día', 'hola, aquí estoy otra vez',
            'holaa, ¿hay alguien?', 'buenas noches'],
        'despedida': [
            'adiós', 'hasta luego', 'nos vemos', 'bye', 'me voy, hasta luego', 'hasta mañana', 'eso es todo, adiós', 'chao',
            'nos vemos luego', 'hasta pronto', 'ya me tengo que ir', 'me despido', 'salir', 'cuídate, adiós',
            'ya terminé, bye', 'quiero salir', 'terminar la conversación', 'adiós, ReciclaBot', 'hasta la vista',
            'bueno, me retiro', 'nos vemos después, adiós', 'listo, me voy', 'cerrar el chat', 'hasta la próxima'],
        'agradecimiento': [
            'gracias', 'muchas gracias', 'te lo agradezco', 'gracias por la ayuda', 'excelente, gracias', 'mil gracias',
            'muy amable', 'genial, gracias', 'perfecto, gracias', 'gracias, me sirvió mucho', 'ok, gracias',
            'te agradezco mucho', 'súper, gracias', 'gracias ReciclaBot', 'muy útil, gracias', 'gracias por la información',
            'muchísimas gracias', 'qué buena ayuda, gracias', 'gracias, ya me quedó claro', 'muy bien, gracias',
            'gracias por explicarme', 'te agradezco la orientación', 'eres muy amable, gracias', 'gracias, eso era todo'],
        'ayuda': [
            '¿qué puedes hacer?', 'ayuda', 'menú', '¿en qué me puedes ayudar?', 'muéstrame las opciones',
            '¿qué temas manejas?', 'no sé cómo usarte', '¿cómo funcionas?', 'dame instrucciones', '¿qué sabes hacer?',
            'necesito ayuda con el bot', 'lista de temas', '¿sobre qué puedo preguntar?', 'explícame qué haces',
            'opciones disponibles', 'ayúdame, no sé qué preguntar', '¿cuáles son tus funciones?',
            'quiero ver el menú de opciones', '¿qué tipo de preguntas respondes?', 'instrucciones de uso',
            '¿me muestras los temas disponibles?', '¿para qué sirves?', 'dime qué puedes hacer', 'ayuda, por favor'],
        'organicos': [
            '¿dónde tiro las cáscaras de fruta?', 'tengo restos de comida, ¿a qué bote van?',
            '¿las cáscaras de huevo son orgánicas?', '¿qué hago con los residuos de jardín?', '¿el café molido va en orgánicos?',
            'sobras de comida', '¿las hojas secas van con los orgánicos?', '¿puedo hacer composta con las cáscaras?',
            '¿dónde van los restos de verdura?', '¿los huesos de pollo son orgánicos?', 'tengo pasto cortado, ¿dónde lo tiro?',
            '¿en qué contenedor van los orgánicos?', '¿la tortilla vieja es residuo orgánico?', 'residuos orgánicos de la cocina',
            '¿de qué color es el bote de los orgánicos?', 'restos de fruta y verdura', '¿dónde tiro los restos de comida?',
            '¿el pan duro va en orgánicos?', 'bolsas de té usadas, ¿son orgánicas?', '¿las cáscaras de naranja se pueden compostar?',
            '¿los residuos orgánicos van en el bote verde?', 'tengo desechos de jardín y ramas', 'cáscaras de papa y zanahoria',
            '¿dónde tiro la comida que se echó a perder?'],
        'plastico': [
            '¿cómo separo las botellas de plástico?', '¿el unicel se recicla?', '¿dónde tiro las bolsas de plástico?',
            '¿las botellas de PET van en reciclables?', '¿qué hago con los popotes?', 'tengo envases de shampoo vacíos',
            '¿las tapas de las botellas se reciclan?', '¿los tuppers viejos son reciclables?', '¿debo aplastar las botellas de plástico?',
            'quiero reciclar plastico', '¿el envase de yogurt va en plásticos?', '¿los vasos desechables de plástico se reciclan?',
            '¿hay que enjuagar los envases de plástico?', 'botellas de refresco vacías', '¿qué plásticos sí se pueden reciclar?',
            'tengo muchas botellas de PET', '¿las bolsas del súper se reciclan?', '¿el plástico de burbujas se recicla?',
            'envases de plástico de leche', '¿los cubiertos de plástico van en reciclables?', '¿las botellas de agua van con el plástico?',
            'quiero separar el plástico correctamente', '¿los platos de unicel se reciclan?',
            '¿qué significa el número en las botellas de plástico?'],
        'papel_carton': [
            'tengo cajas de cartón y periódicos viejos', '¿dónde van las revistas?', '¿la caja de pizza sucia se recicla?',
            '¿cómo reciclo el papel?', '¿los cuadernos usados van en papel?', 'tengo mucho cartón de paquetes',
            '¿el papel con grapas se puede reciclar?', '¿dónde tiro los folletos de publicidad?', '¿las cajas de cereal van con el cartón?',
            '¿el papel encerado se recicla?', 'libros viejos que ya no quiero', '¿tengo que aplanar las cajas?',
            '¿el cartón mojado sirve para reciclar?', 'hojas de papel impresas', '¿dónde deposito el periódico?',
            'tengo papel de oficina para reciclar', '¿las cajas de zapatos se reciclan?', '¿el cartón de los paquetes se recicla?',
            'periódicos y revistas viejas', '¿dónde van los sobres de papel?', '¿el papel de regalo se puede reciclar?',
            '¿las bolsas de papel van con el cartón?', 'tengo libretas y hojas usadas', '¿cómo preparo el cartón para reciclarlo?'],
        'vidrio': [
            '¿los frascos de vidrio se reciclan?', '¿qué hago con un espejo roto?', '¿dónde tiro las botellas de vidrio?',
            '¿los focos van con el vidrio?', '¿debo quitar la tapa de los frascos?', 'tengo vasos de vidrio rotos',
            '¿la cerámica se recicla con el vidrio?', '¿el vidrio roto es peligroso de tirar?', 'frascos de mermelada vacíos',
            '¿el vidrio de una ventana se recicla?', '¿se puede reciclar la loza rota?', 'botellas de vino vacías',
            '¿en qué contenedor va el vidrio?', '¿hay que enjuagar los frascos de vidrio?', 'quiero reciclar vidrio',
            'tengo frascos de vidrio vacíos', '¿los vasos de cristal se reciclan?', '¿dónde van los focos fundidos?',
            'botellas de cerveza de vidrio', '¿debo quitar las etiquetas de los frascos de vidrio?', '¿el vidrio va con los reciclables?',
            'se me rompió un plato de vidrio', '¿los frascos de café se reciclan?', 'botellas de vidrio de salsa'],
        'metal': [
            '¿dónde tiro las latas de aluminio?', 'tengo latas de hojalata y chatarra', '¿las latas de atún se reciclan?',
            '¿qué hago con un aerosol vacío?', '¿el aluminio va en reciclables?', '¿debo aplastar las latas?',
            'tengo tubos de cobre viejos', '¿las tapas de metal se reciclan?', '¿dónde deposito la chatarra?', 'latas de refresco vacías',
            '¿el papel aluminio se recicla?', '¿las ollas viejas son chatarra?', '¿hay que enjuagar las latas?',
            '¿qué metales se pueden reciclar?', 'tengo fierro viejo', 'latas de atún y de verduras', '¿dónde tiro las latas de cerveza?',
            'tengo una bicicleta vieja de fierro', '¿el acero inoxidable se recicla?', 'tapas de metal de frascos',
            '¿las latas van con el aluminio?', 'tengo clavos y tornillos viejos', '¿la hojalata se recicla?',
            'cacerolas y sartenes de metal viejos'],
        'electronicos': [
            'tengo pilas usadas y un celular viejo', '¿dónde tiro un cargador que ya no sirve?', '¿las pilas van a la basura normal?',
            '¿qué hago con una computadora vieja?', 'tengo cables y audífonos descompuestos', '¿dónde llevo las baterías usadas?',
            '¿una televisión vieja se recicla?', '¿cómo desecho un celular descompuesto?', 'tengo una impresora que ya no funciona',
            '¿las pilas son residuos peligrosos?', '¿dónde tiro una laptop vieja?', 'aparatos electrónicos que ya no uso',
            '¿qué hago con las pilas AA?', '¿los cables de luz se reciclan?', 'tengo una tablet rota',
            'tengo un celular que ya no sirve', '¿dónde tiro las baterías de litio?', '¿qué hago con un monitor viejo?',
            'tengo un cargador roto', '¿los aparatos electrónicos se reciclan?', '¿dónde dejo las pilas usadas?',
            'tengo un control remoto descompuesto', '¿dónde tiro un teclado y un mouse viejos?', 'una bocina que ya no funciona'],
        'peligrosos': [
            'se me caducaron unos medicamentos', '¿qué hago con el aceite de cocina usado?', '¿dónde tiro la pintura que sobró?',
            'tengo jeringas usadas en casa', '¿los medicamentos vencidos van a la basura?', '¿dónde tiro el aceite del coche?',
            'tengo solvente y thinner sobrante', '¿qué hago con un termómetro de mercurio?', '¿dónde deposito las medicinas caducadas?',
            'pintura vieja que ya no sirve', '¿puedo tirar el thinner al drenaje?', 'tengo insecticida que ya no uso',
            '¿el aceite de cocina se tira al fregadero?', '¿dónde se entregan los medicamentos caducos?', 'residuos químicos de limpieza',
            'medicamentos caducados', '¿dónde tiro las pastillas vencidas?', '¿qué hago con el aceite de motor?',
            'tengo un jarabe caducado', '¿dónde entrego medicinas caducadas?', 'tengo agujas de insulina usadas',
            '¿la pintura en aerosol es residuo peligroso?', '¿dónde tiro el cloro y los químicos de limpieza?',
            '¿qué hago con el insecticida que sobró?'],
        'sanitarios': [
            '¿dónde van los pañales?', '¿el papel higiénico se recicla?', '¿dónde tiro las toallas sanitarias?',
            '¿los cubrebocas van en reciclables?', 'tengo pañales sucios, ¿a qué bote van?', '¿las colillas de cigarro se reciclan?',
            '¿dónde tiro los chicles?', '¿las servilletas usadas son orgánicas?', 'toallitas húmedas usadas',
            '¿los rastrillos desechables se reciclan?', '¿dónde van las curitas usadas?', '¿los hisopos van a reciclables?',
            'papel de baño usado', '¿cómo tiro los residuos sanitarios?', '¿los pañales son reciclables?',
            '¿dónde tiro los pañales usados?', 'pañales y toallitas', '¿el papel de baño se recicla?',
            '¿las toallas femeninas son reciclables?', '¿dónde van los cubrebocas usados?', 'tengo residuos sanitarios, ¿dónde los pongo?',
            '¿los pañuelos desechables usados se reciclan?', '¿las colillas van en orgánicos?', '¿los tampones se reciclan?'],
        'recoleccion': [
            '¿qué día pasa el camión de la basura?', '¿cuál es el horario de recolección?', '¿a qué hora pasa el camión?',
            '¿el camión pasa los domingos?', '¿qué días recogen los reciclables?', 'calendario de recolección',
            '¿hay recolección en días festivos?', '¿cuándo pasa la basura en mi colonia?', '¿cada cuándo recogen la basura?',
            '¿a qué hora debo sacar la basura?', '¿qué día recogen los orgánicos?', 'horario del camión de basura',
            '¿el camión de reciclaje pasa cada semana?', 'no pasó el camión hoy, ¿cuándo vuelve?', '¿quién recoge la basura en mi zona?',
            '¿cuándo pasa el camión de la basura?', '¿a qué hora recogen la basura en mi calle?',
            '¿qué días pasa la recolección de reciclables?', '¿el camión pasa en días festivos?', 'horarios de recolección de basura',
            '¿cuándo recogen la basura orgánica?', '¿a qué hora pasa el camión los sábados?', 'quiero saber el día de recolección',
            '¿el servicio de recolección pasa hoy?'],
        'acopio': [
            '¿hay un centro de acopio cerca?', '¿dónde puedo llevar mis reciclables?', '¿dónde queda el punto limpio más cercano?',
            '¿dónde entrego el PET?', '¿hay máquinas para reciclar botellas?', '¿dónde está el reciclatrón?',
            'centros de acopio en mi ciudad', '¿a dónde llevo lo que separé?', '¿los supermercados reciben reciclables?',
            '¿dónde puedo entregar latas y botellas?', '¿hay contenedores de reciclaje en la plaza?', 'quiero llevar mis residuos a reciclar',
            '¿a qué hora abre el centro de acopio?', '¿dónde reciben cartón?', 'punto de reciclaje cercano',
            '¿dónde hay un centro de reciclaje cerca de mí?', '¿dónde puedo dejar mis reciclables?', '¿a dónde llevo las botellas de PET?',
            'busco un centro de acopio', '¿dónde entrego el cartón para reciclar?', '¿hay un punto limpio en mi colonia?',
            '¿dónde reciben latas de aluminio?', '¿dónde está el centro de acopio más cercano?', 'quiero entregar mis reciclables'],
        'consejos': [
            'dame consejos para generar menos basura', '¿cómo puedo reducir mi basura?', '¿qué puedo reutilizar en casa?',
            'tips para reciclar mejor', '¿cómo evito usar tanto plástico?', '¿qué son las tres erres?', 'quiero ser más sustentable',
            '¿cómo reduzco el desperdicio en mi casa?', 'ideas para reutilizar frascos y cajas', '¿cómo empiezo a separar la basura en casa?',
            'recomendaciones para reciclar', '¿qué puedo hacer para contaminar menos?', 'consejos para comprar con menos empaques',
            '¿cómo ahorro bolsas de plástico?', 'quiero generar menos residuos', 'dame tips para reducir residuos',
            '¿cómo reutilizo las botellas de plástico?', '¿qué puedo hacer para reciclar mejor?', 'consejos para separar la basura en casa',
            '¿cómo evito generar tanta basura?', 'ideas para reducir el plástico en casa', 'recomendaciones para reutilizar envases',
            '¿cómo puedo ser más ecológico en casa?', 'tips para generar menos basura'],
        'importancia': [
            '¿por qué es importante reciclar?', '¿qué es el reciclaje?', '¿para qué sirve separar la basura?', '¿de verdad sirve reciclar?',
            '¿qué beneficios tiene reciclar?', '¿reciclar ayuda al medio ambiente?', '¿qué pasa con la basura que no se recicla?',
            '¿reciclar reduce la contaminación?', 'dame razones para reciclar', '¿qué impacto tiene la basura en el planeta?',
            '¿por qué separar los residuos?', '¿cuánto tarda en degradarse el plástico?', '¿qué se hace con los materiales reciclados?',
            'convénceme de reciclar', '¿por qué no tirar todo junto?', '¿qué importancia tiene reciclar?', '¿para qué sirve reciclar?',
            '¿por qué debo separar mi basura?', '¿qué beneficios tiene separar los residuos?', '¿qué le pasa al planeta si no reciclamos?',
            '¿reciclar de verdad ayuda?', '¿cuál es el beneficio de reciclar?', '¿qué pasa si tiro todo junto?',
            '¿por qué es importante separar la basura?'],
        'clasificar_imagen': [
            'te envío una foto del residuo, ¿qué es?', '¿puedes ver qué residuo es en esta imagen?', 'quiero subir una foto para saber dónde va',
            'analiza esta imagen, por favor', '¿de qué material es lo que sale en la foto?', 'mira la foto, ¿esto se recicla?',
            'clasifica esta imagen', 'aquí está la foto del envase, ¿qué es?', 'dime qué residuo aparece en la imagen',
            'adjunto una foto del objeto', 'reconoce el material de esta fotografía', 'te comparto una imagen de mi basura',
            '¿qué ves en esta foto?', 'identifica el residuo de la imagen', 'quiero clasificar una foto',
            'te envío una imagen de un envase', '¿me puedes decir qué es esto en la foto?', 'quiero mandarte una foto de un residuo',
            '¿puedes analizar una fotografía?', 'subo una imagen para que la clasifiques', 'mira esta imagen y dime en qué contenedor va',
            'te adjunto la foto de la basura', '¿qué material ves en esta imagen?', 'identifica lo que aparece en la foto'],
    }

    frases = [f for lista in INTENCIONES.values() for f in lista]
    etiquetas = [i for i, lista in INTENCIONES.items() for _ in lista]
    CLASES = list(INTENCIONES)
    dataset = pd.DataFrame({'frase': frases, 'intencion': etiquetas})

    from pathlib import Path
    Path('datos').mkdir(exist_ok=True)
    dataset.to_csv('datos/intenciones_fase2.csv', index=False, encoding='utf-8-sig')
    print(f'{len(frases)} frases · {len(CLASES)} intenciones · {len(frases) // len(CLASES)} frases por intención')
    print(dataset.groupby('intencion', sort=False)['frase'].agg(['count', 'first']).to_string())

    stemmer = SnowballStemmer('spanish')
    tokenizador = RegexpTokenizer(r'\w+')


    def normalizar(texto):
        """Minúsculas, sin acentos ni espacios repetidos (técnica 2)."""
        texto = unicodedata.normalize('NFD', texto.lower().strip())
        texto = ''.join(c for c in texto if unicodedata.category(c) != 'Mn')
        return re.sub(r'\s+', ' ', texto)


    def tokenizar(texto):
        """Separa en palabras y descarta signos de puntuación (técnica 1)."""
        return tokenizador.tokenize(texto.lower())


    SW_COMPLETA = {normalizar(p) for p in stopwords.words('spanish')}
    CONSERVAR = {'como', 'donde', 'cuando', 'que', 'cual', 'por', 'para', 'no', 'hasta'}   # distinguen intenciones
    SW = SW_COMPLETA - CONSERVAR


    def preprocesar(texto, sw=SW, stem=True):
        """Aplica las 4 técnicas y devuelve las raíces unidas por espacios."""
        tokens = [normalizar(t) for t in tokenizar(texto)]          # 1 tokenización + 2 normalización
        tokens = [t for t in tokens if t not in sw]                 # 3 eliminación de stopwords
        if stem:
            tokens = [stemmer.stem(t) for t in tokens]              # 4 stemming
        return ' '.join(tokens)


    ejemplos_prepro = ['¿Cómo reciclo las botellas de plástico?', '¿Dónde tiro las pilas usadas?',
                       'No sé en qué contenedor van los cartones']
    demo_prepro = []
    for ej in ejemplos_prepro:
        p1 = tokenizar(ej)
        p2 = [normalizar(t) for t in p1]
        p3 = [t for t in p2 if t not in SW]
        p4 = [stemmer.stem(t) for t in p3]
        demo_prepro.append({'original': ej, 'tokenizacion': p1, 'normalizacion': p2, 'sin_stopwords': p3, 'stemming': p4,
                            'con_lista_completa': [t for t in p2 if t not in SW_COMPLETA]})
        print('Original        :', ej)
        print('1 Tokenización  :', p1)
        print('2 Normalización :', p2)
        print('3 Sin stopwords :', p3, '  (lista completa:', [t for t in p2 if t not in SW_COMPLETA], ')')
        print('4 Stemming      :', p4, '\n')
    print(f'Stopwords de NLTK: {len(SW_COMPLETA)} · lista ajustada: {len(SW)} (se conservan {sorted(CONSERVAR)})')

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    variantes_prep = {
        'sin preprocesar': lambda t: t.lower(),
        'stopwords completas': lambda t: preprocesar(t, SW_COMPLETA),
        'propuesto (4 técnicas)': preprocesar,
    }
    representaciones = {'BoW': CountVectorizer, 'TF-IDF': TfidfVectorizer}
    clasificadores = {'Naive Bayes': MultinomialNB, 'SVM lineal': LinearSVC}

    filas = []
    for nombre_p, P in variantes_prep.items():
        X_p = [P(t) for t in frases]
        for nombre_v, V in representaciones.items():
            for nombre_c, C in clasificadores.items():
                pipe = make_pipeline(V(ngram_range=(1, 2)), C())
                f1s = cross_val_score(pipe, X_p, etiquetas, cv=skf, scoring='f1_macro')
                accs = cross_val_score(pipe, X_p, etiquetas, cv=skf, scoring='accuracy')
                filas.append({'preprocesamiento': nombre_p, 'representacion': nombre_v, 'clasificador': nombre_c,
                              'f1_macro': round(f1s.mean(), 3), 'desv_f1': round(f1s.std(), 3), 'accuracy': round(accs.mean(), 3)})
    comparacion = pd.DataFrame(filas)
    print(comparacion.to_string(index=False))
    mejor = comparacion.sort_values('f1_macro', ascending=False).iloc[0]
    print('\nMejor combinación:', mejor['preprocesamiento'], '·', mejor['representacion'], '·', mejor['clasificador'],
          '· F1 macro =', mejor['f1_macro'])

    X = [preprocesar(t) for t in frases]
    X_tr, X_te, y_tr, y_te, f_tr, f_te = train_test_split(X, etiquetas, frases, test_size=0.25,
                                                          stratify=etiquetas, random_state=SEMILLA)
    print(f'Entrenamiento: {len(X_tr)} frases · Prueba: {len(X_te)} frases\n')

    modelos = {
        'TF-IDF + SVM': make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC()),
        'TF-IDF + Naive Bayes': make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), MultinomialNB()),
    }
    metricas = {}
    predicciones = {}
    for nombre, pipe in modelos.items():
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        predicciones[nombre] = pred
        p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average='macro', zero_division=0)
        metricas[nombre] = {'accuracy': round(accuracy_score(y_te, pred), 3), 'precision_macro': round(p, 3),
                            'recall_macro': round(r, 3), 'f1_macro': round(f1, 3)}
        print(f'{nombre:22s} accuracy={metricas[nombre]["accuracy"]:.3f}  precision={p:.3f}  recall={r:.3f}  F1={f1:.3f}')

    modelo_svm = modelos['TF-IDF + SVM']
    pred_svm = predicciones['TF-IDF + SVM']
    print('\nVocabulario TF-IDF (unigramas + bigramas):', len(modelo_svm[0].vocabulary_), 'términos\n')
    reporte = classification_report(y_te, pred_svm, labels=CLASES, zero_division=0, digits=3)
    print('Reporte por intención · TF-IDF + SVM\n' + reporte)

    matriz = confusion_matrix(y_te, pred_svm, labels=CLASES)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues', cbar=False, xticklabels=CLASES, yticklabels=CLASES,
                linewidths=0.5, linecolor='white', annot_kws={'size': 8}, ax=ax)
    ax.set_xlabel('Intención predicha'); ax.set_ylabel('Intención real')
    ax.set_title('Matriz de confusión · TF-IDF + SVM (conjunto de prueba)')
    plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
    plt.tight_layout()
    Path('evidencias').mkdir(exist_ok=True)
    fig.savefig('evidencias/matriz_confusion.png', dpi=200)
    plt.close(fig)

    errores = [{'frase': f, 'real': r, 'predicha': p} for f, r, p in zip(f_te, y_te, pred_svm) if r != p]
    print(f'Frases de prueba mal clasificadas por TF-IDF + SVM: {len(errores)} de {len(y_te)}\n')
    for e in errores:
        print(f"«{e['frase']}»  real: {e['real']}  →  predicha: {e['predicha']}")
    errores_nb = [{'frase': f, 'real': r, 'predicha': p} for f, r, p in zip(f_te, y_te, predicciones['TF-IDF + Naive Bayes']) if r != p]
    print(f'\nErrores de Naive Bayes con la misma partición: {len(errores_nb)}')

    puntajes_te = modelo_svm.decision_function(X_te)
    max_te = puntajes_te.max(axis=1)
    aciertos_mask = np.array(y_te) == pred_svm
    FUERA_DOMINIO = ['¿Qué clima habrá mañana?', 'Necesito deshacerme de un colchón viejo', '¿Cuánto cuesta un boleto de avión?',
                     'Recomiéndame una película', 'Quiero pedir una pizza', '¿Cómo está el tráfico hoy?',
                     'Cuéntame un chiste', '¿A qué hora juega México?']
    max_fd = modelo_svm.decision_function([preprocesar(t) for t in FUERA_DOMINIO]).max(axis=1)

    print(f'Aciertos en prueba: puntaje máximo mínimo = {max_te[aciertos_mask].min():+.2f} · '
          f'percentil 10 = {np.percentile(max_te[aciertos_mask], 10):+.2f} · mediana = {np.median(max_te[aciertos_mask]):+.2f}')
    print(f'Errores en prueba : mediana = {np.median(max_te[~aciertos_mask]):+.2f}' if (~aciertos_mask).any() else 'Sin errores')
    print('Frases fuera de dominio (puntaje máximo):')
    for t, s in zip(FUERA_DOMINIO, max_fd):
        print(f'  {s:+.2f}  {t}')

    UMBRAL = -0.30   # ajustado con la distribución anterior: por debajo se responde «desconocida»
    acept_in = (max_te[aciertos_mask] >= UMBRAL).mean()
    rech_fd = (max_fd < UMBRAL).mean()
    print(f'\nUMBRAL = {UMBRAL:+.2f} → conserva {acept_in:.0%} de los aciertos de prueba y rechaza {rech_fd:.0%} de las frases fuera de dominio')

    # Modelo final: se reentrena con todas las frases para usarlo en el chatbot
    modelo_final = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC()).fit(X, etiquetas)

    RESPUESTAS = {'organicos': 'Los residuos orgánicos (cáscaras, restos de comida, café, cascarón y residuos de jardín) van '
                  'en el contenedor de orgánicos, que normalmente se identifica con el color verde. Escúrrelos '
                  'bien y no los mezcles con plástico, papel ni bolsas. Si tienes espacio, puedes aprovecharlos '
                  'para hacer composta. Confirma el color del contenedor y el día de recolección con tu '
                  'municipio.',
     'plastico': 'Los plásticos reciclables (botellas PET, envases de HDPE como los de champú o detergente y las '
                 'tapas) van en inorgánicos reciclables: enjuágalos, aplástalos y sepáralos de otros materiales. '
                 'Las bolsas, los popotes y el unicel tienen poca aceptación en los centros de acopio; pregunta '
                 'si los reciben y, si no, deposítalos en inorgánicos no reciclables.',
     'papel_carton': 'El papel, el cartón, los periódicos, las revistas y las cajas van en inorgánicos '
                     'reciclables, siempre limpios y secos. Dobla o aplana las cajas para ahorrar espacio. El '
                     'papel manchado de grasa (como las cajas de pizza sucias), el papel encerado y las '
                     'servilletas usadas no se reciclan: van en inorgánicos no reciclables.',
     'vidrio': 'Las botellas y los frascos de vidrio van en inorgánicos reciclables: enjuágalos y retira las '
               'tapas. No los mezcles con focos, espejos, cerámica, loza ni vidrio de ventanas, que tienen otra '
               'composición y no se reciclan con el vidrio común; envuélvelos para evitar cortaduras y '
               'deposítalos en inorgánicos no reciclables (los focos ahorradores van a un punto de manejo '
               'especial).',
     'metal': 'Las latas de aluminio y hojalata, las tapas metálicas y la chatarra pequeña van en inorgánicos '
              'reciclables. Enjuaga y aplasta las latas para reducir volumen. Los aerosoles solo se reciclan si '
              'están completamente vacíos; si contienen restos de pintura o químicos, trátalos como residuo '
              'peligroso.',
     'electronicos': 'Las pilas, baterías, celulares, cargadores, cables y demás aparatos electrónicos son '
                     'residuos de manejo especial: no van en la basura común porque contienen metales pesados. '
                     'Guárdalos en una bolsa o caja aparte y llévalos a un punto de acopio de electrónicos (por '
                     'ejemplo, jornadas como el Reciclatrón en la Ciudad de México) o a los contenedores de '
                     'pilas que hay en escuelas, plazas y tiendas participantes.',
     'peligrosos': 'Los medicamentos caducos, aceites, pinturas, solventes, jeringas y productos químicos son '
                   'residuos peligrosos: nunca los tires al drenaje ni a la basura común. Los medicamentos se '
                   'entregan en los contenedores del programa SINGREM que hay en farmacias; el aceite de cocina '
                   'usado, en frascos cerrados, en centros de acopio; y las pinturas, solventes y jeringas, en '
                   'las jornadas de residuos peligrosos de tu municipio.',
     'sanitarios': 'Los pañales, el papel higiénico, las toallas sanitarias, las toallitas húmedas, los '
                   'cubrebocas, las colillas y los chicles son residuos sanitarios, es decir, inorgánicos no '
                   'reciclables. Colócalos en una bolsa cerrada e identificada y deposítalos en el contenedor de '
                   'no reciclables; nunca los mezcles con los orgánicos ni con los reciclables.',
     'recoleccion': 'Los días y horarios de recolección dependen de tu colonia y municipio, y ReciclaBot no '
                    'tiene acceso a esa información. Consulta el calendario de recolección en el sitio web o las '
                    'redes sociales de tu alcaldía o municipio, o pregunta al personal del camión. En muchas '
                    'localidades los orgánicos y los inorgánicos se recogen en días distintos.',
     'acopio': 'Para entregar tus reciclables busca los centros de acopio, puntos limpios o jornadas de '
               'reciclaje de tu municipio; además, algunos supermercados y plazas tienen máquinas o contenedores '
               'para PET, latas y pilas. Lleva los materiales limpios, secos y separados por tipo. Revisa el '
               'directorio de centros de acopio de tu localidad para ubicar el más cercano.',
     'consejos': 'Tres acciones sencillas: 1) Reduce: lleva bolsa y termo reutilizables y evita productos con '
                 'exceso de empaque. 2) Reutiliza: los frascos, las cajas y las bolsas pueden tener una segunda '
                 'vida antes de desecharse. 3) Separa desde casa: orgánicos, reciclables y no reciclables en '
                 'contenedores distintos. Comprar a granel y hacer composta reducen todavía más tu basura.',
     'importancia': 'Separar y reciclar reduce la cantidad de residuos que llegan a los rellenos sanitarios, '
                    'permite recuperar materiales como PET, aluminio, papel y vidrio, y disminuye la '
                    'contaminación y el consumo de recursos naturales. La separación correcta desde casa es el '
                    'primer paso para que el reciclaje sea posible: un material contaminado con restos de comida '
                    'muchas veces ya no se puede recuperar.',
     'ayuda': 'Puedo orientarte sobre cómo separar: orgánicos, plásticos, papel y cartón, vidrio, metales, '
              'electrónicos y pilas, residuos peligrosos y residuos sanitarios. También sobre dónde llevar los '
              'reciclables, la recolección y consejos para generar menos basura. Escribe "salir" para terminar.',
     'despedida': '¡Hasta luego! Gracias por usar ReciclaBot. Recuerda: separar bien es reciclar mejor.',
     'agradecimiento': '¡Con gusto! Cada residuo bien separado cuenta. ¿Tienes otra duda sobre reciclaje?',
     'saludo': '¡Hola! Soy ReciclaBot, tu asistente para separar correctamente los residuos en casa. Pregúntame, '
               'por ejemplo, "¿dónde tiro las pilas?" o "¿cómo separo el plástico?". Escribe "ayuda" para ver '
               'todos los temas.',
     'vacio': 'No escribiste ninguna consulta. Cuéntame qué residuo quieres separar o escribe "ayuda" para ver '
              'los temas.',
     'desconocida': 'No logré identificar tu consulta. Puedo ayudarte con orgánicos, plásticos, papel y cartón, '
                    'vidrio, metales, electrónicos, residuos peligrosos, residuos sanitarios, centros de acopio, '
                    'recolección y consejos. Intenta mencionar el material, por ejemplo: "¿dónde tiro los '
                    'frascos de vidrio?".',
     'clasificar_imagen': 'La identificación de residuos por fotografía estará disponible en la siguiente fase '
                          'del proyecto: podrás enviar una imagen y te diré de qué material es y en qué '
                          'contenedor va. Por ahora, descríbeme el residuo con palabras (por ejemplo, "frasco de '
                          'vidrio").'}


    def identificar_intencion_v2(texto, modelo=None):
        """Entrada del usuario -> (intención, puntaje). Regla de texto vacío + clasificador + umbral."""
        modelo = modelo or modelo_final
        if not normalizar(texto):
            return 'vacio', 0.0
        puntajes = modelo.decision_function([preprocesar(texto)])[0]
        i = int(np.argmax(puntajes))
        intencion, puntaje = modelo.classes_[i], float(puntajes[i])
        if puntaje < UMBRAL:
            return 'desconocida', puntaje
        return intencion, puntaje


    def responder_v2(texto, imagen=None):
        """Secuencia entrada -> preprocesamiento -> clasificación -> respuesta de la base de conocimiento."""
        intencion, puntaje = identificar_intencion_v2(texto)
        if intencion == 'clasificar_imagen' and imagen is not None:
            # Punto de integración de la Fase 3: aquí se invocará al clasificador visual (CNN)
            return {'entrada': texto, 'intencion': intencion, 'puntaje': puntaje,
                    'respuesta': 'El clasificador de imágenes se integrará en el siguiente avance.'}
        return {'entrada': texto, 'intencion': intencion, 'puntaje': puntaje, 'respuesta': RESPUESTAS[intencion]}


    DEMO = ['Hola', '¿Dónde van los frascos de vidrio?', 'Tengo unas pilas viejas, ¿a dónde las llevo?',
            'Te mando una foto de mi basura', '¿Qué clima habrá mañana?', '¿Cómo puedo generar menos basura?', 'Gracias, adiós']
    demo_conversacion = []
    for turno in DEMO:
        s = responder_v2(turno)
        demo_conversacion.append(s)
        print(f'Usuario   : {turno}')
        print(f'ReciclaBot [{s["intencion"]} {s["puntaje"]:+.2f}]: {s["respuesta"]}\n')

    import subprocess
    # El motor de reglas de la Fase 1 vive en la carpeta fase1_chatbot_reglas del repositorio.
    candidatos = [Path('../fase1_chatbot_reglas'), Path('fase1_chatbot_reglas'), Path('repo_reciclabot/fase1_chatbot_reglas')]
    ruta_fase1 = next((c for c in candidatos if (c / 'reciclabot.py').exists()), None)
    if ruta_fase1 is None:   # en Colab: se clona el repositorio
        subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/luisGuerrero1340/Reciclabot.git', 'repo_reciclabot'])
        ruta_fase1 = Path('repo_reciclabot/fase1_chatbot_reglas')
    sys.path.insert(0, str(ruta_fase1))
    import reciclabot as fase1                          # motor de reglas de la Fase 1

    # Las mismas 12 conversaciones (30 turnos) de la Fase 1, con su intención esperada
    CONVERSACIONES = [
        [('Hola', 'saludo'), ('¿Dónde tiro las cáscaras de fruta?', 'organicos'), ('Gracias', 'agradecimiento')],
        [('Buenos días', 'saludo'), ('¿Cómo separo las botellas de plástico?', 'plastico'),
         ('¿Y las bolsas de plástico?', 'plastico'), ('Adiós', 'despedida')],
        [('Tengo cajas de cartón y periódicos viejos', 'papel_carton'), ('¿Qué hago con una caja de pizza sucia?', 'papel_carton')],
        [('¿Los frascos de vidrio se reciclan?', 'vidrio'), ('¿Y los focos?', 'vidrio'), ('salir', 'despedida')],
        [('¿DÓNDE TIRO LAS LATAS DE ALUMINIO?', 'metal'), ('gracias', 'agradecimiento')],
        [('Tengo pilas usadas y un celular viejo', 'electronicos'), ('¿Dónde las puedo llevar?', 'acopio')],
        [('Se me caducaron unos medicamentos', 'peligrosos'), ('¿Y el aceite de cocina usado?', 'peligrosos')],
        [('¿Dónde van los pañales y el papel higiénico?', 'sanitarios'), ('Hasta luego', 'despedida')],
        [('¿Qué día pasa el camión de la basura?', 'recoleccion'), ('¿Hay un centro de acopio cerca?', 'acopio')],
        [('¿Qué puedes hacer?', 'ayuda'), ('Dame consejos para generar menos basura', 'consejos'), ('Perfecto, gracias', 'agradecimiento')],
        [('   ', 'vacio'), ('¿Por qué es importante reciclar?', 'importancia')],
        [('¿Qué clima habrá mañana?', 'desconocida'), ('Quiero tirar plastco', 'desconocida'),
         ('¿Dónde tiro botellas de plástico y latas?', 'plastico')],
    ]
    filas_cmp = []
    for n, conv in enumerate(CONVERSACIONES, 1):
        for entrada, esperada in conv:
            r1 = fase1.identificar_intencion(entrada)[0]
            r2, p2 = identificar_intencion_v2(entrada)
            filas_cmp.append({'conversacion': n, 'entrada': entrada, 'esperada': esperada, 'fase1_reglas': r1,
                              'fase2_clasificador': r2, 'puntaje_fase2': round(p2, 2),
                              'ok_fase1': r1 == esperada, 'ok_fase2': r2 == esperada})
    comparacion_fases = pd.DataFrame(filas_cmp)
    print(comparacion_fases[['conversacion', 'entrada', 'esperada', 'fase1_reglas', 'fase2_clasificador', 'puntaje_fase2']].to_string(index=False))
    print(f"\nTurnos correctos · Fase 1 (reglas): {comparacion_fases['ok_fase1'].sum()}/{len(comparacion_fases)} · "
          f"Fase 2 (clasificador): {comparacion_fases['ok_fase2'].sum()}/{len(comparacion_fases)}")
    # Nota: las frases que coinciden con el dataset de entrenamiento no miden generalización; véanse las frases nuevas de la sección siguiente.

    NUEVAS = [('¿En qué bote van las cáscaras de plátano?', 'organicos'), ('Tengo un montón de botellas de refresco', 'plastico'),
              ('¿Las cajas de huevo de cartón se reciclan?', 'papel_carton'), ('Se me rompió un vaso de vidrio', 'vidrio'),
              ('¿Qué hago con las latas de sardinas?', 'metal'), ('Mi celular ya no prende, ¿dónde lo tiro?', 'electronicos'),
              ('Tengo medicinas que ya caducaron', 'peligrosos'), ('¿Dónde tiro los pañales del bebé?', 'sanitarios'),
              ('¿Mañana pasa el camión de la basura?', 'recoleccion'), ('¿Dónde dejo mis botellas para reciclar?', 'acopio'),
              ('¿Cómo uso menos bolsas de plástico?', 'consejos'), ('¿Sirve de algo reciclar?', 'importancia'),
              ('Te paso una foto para que me digas qué es', 'clasificar_imagen'), ('Buenas tardes, ¿me ayudas?', 'saludo'),
              ('Muchas gracias por la ayuda', 'agradecimiento'), ('Nos vemos, que estés bien', 'despedida'), ('¿Qué temas sabes?', 'ayuda')]
    TYPOS = [('Quiero tirar plastco', 'plastico'), ('donde tiro el vidiro', 'vidrio'), ('tengo pilaz usadas', 'electronicos'),
             ('cascaras de frta', 'organicos')]

    def evaluar_lista(lista, nombre):
        ok = 0
        print(f'--- {nombre} ---')
        for texto, esperada in lista:
            it, pj = identificar_intencion_v2(texto)
            ok += it == esperada
            print(f'{"OK " if it == esperada else "REV"} {texto:46s} → {it:18s} {pj:+.2f}  (esperada: {esperada})')
        print(f'{ok}/{len(lista)} correctas\n')
        return ok

    ok_nuevas = evaluar_lista(NUEVAS, 'Frases nuevas del dominio')
    ok_typos = evaluar_lista(TYPOS, 'Frases con error ortográfico (modelo de palabras)')
    print('--- Frases fuera de dominio ---')
    ok_fd = 0
    for texto in FUERA_DOMINIO:
        it, pj = identificar_intencion_v2(texto)
        ok_fd += it == 'desconocida'
        print(f'{"OK " if it == "desconocida" else "REV"} {texto:46s} → {it:18s} {pj:+.2f}')
    print(f'{ok_fd}/{len(FUERA_DOMINIO)} rechazadas como desconocida\n')

    # Experimento adicional: TF-IDF de n-gramas de caracteres tolera errores ortográficos
    modelo_char = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5)), LinearSVC())
    modelo_char.fit([preprocesar(t, stem=False) for t in frases], etiquetas)
    f1_char = cross_val_score(make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5)), LinearSVC()),
                              [preprocesar(t, stem=False) for t in frases], etiquetas, cv=skf, scoring='f1_macro').mean()
    print(f'--- TF-IDF de caracteres (2 a 5) + SVM · F1 macro (validación cruzada) = {f1_char:.3f} ---')
    ok_char = 0
    for texto, esperada in TYPOS:
        pred = modelo_char.predict([preprocesar(texto, stem=False)])[0]
        ok_char += pred == esperada
        print(f'{"OK " if pred == esperada else "REV"} {texto:46s} → {pred:18s} (esperada: {esperada})')
    print(f'{ok_char}/{len(TYPOS)} correctas con n-gramas de caracteres')

    import zipfile
    carpeta = Path('evidencias')
    carpeta.mkdir(exist_ok=True)
    comparacion.to_csv(carpeta / 'comparacion_modelos.csv', index=False, encoding='utf-8-sig')
    comparacion_fases.to_csv(carpeta / 'comparacion_fase1_fase2.csv', index=False, encoding='utf-8-sig')
    (carpeta / 'reporte_clasificacion.txt').write_text(reporte, encoding='utf-8')
    (carpeta / 'errores_prueba.txt').write_text('\n'.join(f"{e['frase']} | real: {e['real']} | predicha: {e['predicha']}" for e in errores) or 'Sin errores', encoding='utf-8')
    (carpeta / 'conversacion_demo.txt').write_text('\n'.join(f"Usuario: {s['entrada']}\nReciclaBot [{s['intencion']} {s['puntaje']:+.2f}]: {s['respuesta']}\n" for s in demo_conversacion), encoding='utf-8')
    reporte_dict = classification_report(y_te, pred_svm, labels=CLASES, zero_division=0, output_dict=True)
    resultados = {
        'dataset': {'frases': len(frases), 'intenciones': len(CLASES), 'por_intencion': len(frases) // len(CLASES),
                    'entrenamiento': len(X_tr), 'prueba': len(X_te), 'vocabulario_tfidf': len(modelo_svm[0].vocabulary_),
                    'stopwords_nltk': len(SW_COMPLETA), 'stopwords_usadas': len(SW), 'conservadas': sorted(CONSERVAR)},
        'ejemplos': {i: lista[:3] for i, lista in INTENCIONES.items()},
        'preprocesamiento': demo_prepro,
        'comparacion_cv': comparacion.to_dict(orient='records'),
        'metricas_prueba': metricas,
        'reporte_svm': {k: v for k, v in reporte_dict.items() if k in CLASES},
        'matriz': matriz.tolist(), 'clases': CLASES,
        'errores_svm': errores, 'errores_nb': errores_nb,
        'umbral': {'valor': UMBRAL, 'min_aciertos': float(max_te[aciertos_mask].min()),
                   'p10_aciertos': float(np.percentile(max_te[aciertos_mask], 10)), 'mediana_aciertos': float(np.median(max_te[aciertos_mask])),
                   'fuera_dominio': [{'frase': t, 'puntaje': float(s)} for t, s in zip(FUERA_DOMINIO, max_fd)],
                   'conserva_aciertos': float(acept_in), 'rechaza_fuera': float(rech_fd)},
        'comparacion_fases': comparacion_fases.to_dict(orient='records'),
        'ok_fase1': int(comparacion_fases['ok_fase1'].sum()), 'ok_fase2': int(comparacion_fases['ok_fase2'].sum()),
        'nuevas': [{'frase': t, 'esperada': e, 'predicha': identificar_intencion_v2(t)[0], 'puntaje': round(identificar_intencion_v2(t)[1], 2)} for t, e in NUEVAS],
        'typos': [{'frase': t, 'esperada': e, 'predicha': identificar_intencion_v2(t)[0], 'predicha_char': modelo_char.predict([preprocesar(t, stem=False)])[0]} for t, e in TYPOS],
        'fuera_dominio': [{'frase': t, 'predicha': identificar_intencion_v2(t)[0], 'puntaje': round(identificar_intencion_v2(t)[1], 2)} for t in FUERA_DOMINIO],
        'f1_char': round(float(f1_char), 3), 'ok_nuevas': ok_nuevas, 'ok_typos': ok_typos, 'ok_char': ok_char, 'ok_fd': ok_fd,
        'demo': demo_conversacion,
        'versiones': {'python': sys.version.split()[0], 'nltk': nltk.__version__, 'sklearn': sklearn.__version__},
    }
    (carpeta / 'resultados.json').write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding='utf-8')
    with zipfile.ZipFile('Evidencias_Fase2_ReciclaBot.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for archivo in list(carpeta.iterdir()) + [Path('datos/intenciones_fase2.csv')]:
            z.write(archivo, arcname=str(archivo))
    print('Evidencias generadas en Evidencias_Fase2_ReciclaBot.zip:', sorted(a.name for a in carpeta.iterdir()))
    DESCARGAR = False   # Cambia a True para descargar el ZIP desde Colab
    if DESCARGAR:
        from google.colab import files
        files.download('Evidencias_Fase2_ReciclaBot.zip')

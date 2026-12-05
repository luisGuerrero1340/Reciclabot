"""Base de conocimiento de ReciclaBot.

Consolida las respuestas diseñadas en la Fase 1, la información por clase visual de la Fase 3 y la
información que usa el agente (categoría de cada material, dónde llevarlo y advertencias de seguridad).
La información es orientativa: las reglas de separación dependen de cada municipio.
"""

# ---------------------------------------------------------------- Respuestas por intención (Fase 1 + Fase 2)
RESPUESTAS = {
    'organicos': 'Los residuos orgánicos (cáscaras, restos de comida, café, cascarón y residuos de jardín) van en el '
                 'contenedor de orgánicos, que normalmente se identifica con el color verde. Escúrrelos bien y no '
                 'los mezcles con plástico, papel ni bolsas. Si tienes espacio, puedes aprovecharlos para hacer '
                 'composta. Confirma el color del contenedor y el día de recolección con tu municipio.',
    'plastico': 'Los plásticos reciclables (botellas PET, envases de HDPE como los de champú o detergente y las '
                'tapas) van en inorgánicos reciclables: enjuágalos, aplástalos y sepáralos de otros materiales. Las '
                'bolsas, los popotes y el unicel tienen poca aceptación en los centros de acopio; pregunta si los '
                'reciben y, si no, deposítalos en inorgánicos no reciclables.',
    'papel_carton': 'El papel, el cartón, los periódicos, las revistas y las cajas van en inorgánicos reciclables, '
                    'siempre limpios y secos. Dobla o aplana las cajas para ahorrar espacio. El papel manchado de '
                    'grasa (como las cajas de pizza sucias), el papel encerado y las servilletas usadas no se '
                    'reciclan: van en inorgánicos no reciclables.',
    'vidrio': 'Las botellas y los frascos de vidrio van en inorgánicos reciclables: enjuágalos y retira las tapas. '
              'No los mezcles con focos, espejos, cerámica, loza ni vidrio de ventanas, que tienen otra composición '
              'y no se reciclan con el vidrio común; envuélvelos para evitar cortaduras y deposítalos en inorgánicos '
              'no reciclables (los focos ahorradores van a un punto de manejo especial).',
    'metal': 'Las latas de aluminio y hojalata, las tapas metálicas y la chatarra pequeña van en inorgánicos '
             'reciclables. Enjuaga y aplasta las latas para reducir volumen. Los aerosoles solo se reciclan si están '
             'completamente vacíos; si contienen restos de pintura o químicos, trátalos como residuo peligroso.',
    'electronicos': 'Las pilas, baterías, celulares, cargadores, cables y demás aparatos electrónicos son residuos '
                    'de manejo especial: no van en la basura común porque contienen metales pesados. Guárdalos en '
                    'una bolsa o caja aparte y llévalos a un punto de acopio de electrónicos (por ejemplo, jornadas '
                    'como el Reciclatrón en la Ciudad de México) o a los contenedores de pilas que hay en escuelas, '
                    'plazas y tiendas participantes.',
    'peligrosos': 'Los medicamentos caducos, aceites, pinturas, solventes, jeringas y productos químicos son '
                  'residuos peligrosos: nunca los tires al drenaje ni a la basura común. Los medicamentos se '
                  'entregan en los contenedores del programa SINGREM que hay en farmacias; el aceite de cocina '
                  'usado, en frascos cerrados, en centros de acopio; y las pinturas, solventes y jeringas, en las '
                  'jornadas de residuos peligrosos de tu municipio.',
    'sanitarios': 'Los pañales, el papel higiénico, las toallas sanitarias, las toallitas húmedas, los cubrebocas, '
                  'las colillas y los chicles son residuos sanitarios, es decir, inorgánicos no reciclables. '
                  'Colócalos en una bolsa cerrada e identificada y deposítalos en el contenedor de no reciclables; '
                  'nunca los mezcles con los orgánicos ni con los reciclables.',
    'recoleccion': 'Los días y horarios de recolección dependen de tu colonia y municipio, y ReciclaBot no tiene '
                   'acceso a esa información. Consulta el calendario de recolección en el sitio web o las redes '
                   'sociales de tu alcaldía o municipio, o pregunta al personal del camión. En muchas localidades '
                   'los orgánicos y los inorgánicos se recogen en días distintos.',
    'acopio': 'Para entregar tus reciclables busca los centros de acopio, puntos limpios o jornadas de reciclaje de '
              'tu municipio; además, algunos supermercados y plazas tienen máquinas o contenedores para PET, latas y '
              'pilas. Lleva los materiales limpios, secos y separados por tipo. Revisa el directorio de centros de '
              'acopio de tu localidad para ubicar el más cercano.',
    'consejos': 'Tres acciones sencillas: 1) Reduce: lleva bolsa y termo reutilizables y evita productos con exceso '
                'de empaque. 2) Reutiliza: los frascos, las cajas y las bolsas pueden tener una segunda vida antes '
                'de desecharse. 3) Separa desde casa: orgánicos, reciclables y no reciclables en contenedores '
                'distintos. Comprar a granel y hacer composta reducen todavía más tu basura.',
    'importancia': 'Separar y reciclar reduce la cantidad de residuos que llegan a los rellenos sanitarios, permite '
                   'recuperar materiales como PET, aluminio, papel y vidrio, y disminuye la contaminación y el '
                   'consumo de recursos naturales. La separación correcta desde casa es el primer paso para que el '
                   'reciclaje sea posible: un material contaminado con restos de comida muchas veces ya no se puede '
                   'recuperar.',
    'ayuda': 'Puedo orientarte sobre cómo separar orgánicos, plásticos, papel y cartón, vidrio, metales, electrónicos '
             'y pilas, residuos peligrosos y residuos sanitarios; también sobre dónde llevar los reciclables, la '
             'recolección y consejos para generar menos basura. Además, puedes adjuntar una foto del residuo y te '
             'digo de qué material parece y en qué contenedor va.',
    'despedida': '¡Hasta luego! Gracias por usar ReciclaBot. Recuerda: separar bien es reciclar mejor.',
    'agradecimiento': '¡Con gusto! Cada residuo bien separado cuenta. ¿Tienes otra duda sobre reciclaje?',
    'saludo': '¡Hola! Soy ReciclaBot, tu asistente para separar correctamente los residuos en casa. Pregúntame, por '
              'ejemplo, "¿dónde tiro las pilas?", o adjunta una foto del residuo y te digo en qué contenedor va.',
    'vacio': 'No escribiste ninguna consulta. Cuéntame qué residuo quieres separar o adjunta una foto.',
    'desconocida': 'No logré identificar tu consulta. Puedo ayudarte con orgánicos, plásticos, papel y cartón, '
                   'vidrio, metales, electrónicos, residuos peligrosos, residuos sanitarios, centros de acopio, '
                   'recolección y consejos. Intenta mencionar el material, por ejemplo: "¿dónde tiro los frascos de '
                   'vidrio?", o adjunta una foto del residuo.',
    'clasificar_imagen': '¡Claro! Adjunta la foto del residuo (JPG o PNG) y te digo de qué material parece, en qué '
                         'contenedor va y cómo prepararlo.',
}

# ---------------------------------------------------------------- Categorías de los materiales
MATERIALES = ['organicos', 'plastico', 'papel_carton', 'vidrio', 'metal', 'electronicos', 'peligrosos', 'sanitarios']
NOMBRE = {'organicos': 'residuos orgánicos', 'plastico': 'plástico', 'papel_carton': 'papel o cartón',
          'vidrio': 'vidrio', 'metal': 'metal', 'electronicos': 'electrónicos o pilas',
          'peligrosos': 'residuos peligrosos', 'sanitarios': 'residuos sanitarios o no reciclables'}
CONTENEDOR = {'organicos': 'Orgánicos', 'plastico': 'Inorgánicos reciclables', 'papel_carton': 'Inorgánicos reciclables',
              'vidrio': 'Inorgánicos reciclables', 'metal': 'Inorgánicos reciclables',
              'electronicos': 'Manejo especial', 'peligrosos': 'Residuos peligrosos',
              'sanitarios': 'Inorgánicos no reciclables'}

CONTENEDOR_DETALLE = {'organicos': 'el contenedor de orgánicos', 'plastico': 'inorgánicos reciclables (plásticos)',
                      'papel_carton': 'inorgánicos reciclables (papel y cartón)',
                      'vidrio': 'inorgánicos reciclables (vidrio)', 'metal': 'inorgánicos reciclables (metales)',
                      'electronicos': 'un punto de acopio de electrónicos (manejo especial)',
                      'peligrosos': 'un punto de residuos peligrosos', 'sanitarios': 'inorgánicos no reciclables'}
# El clasificador visual (TrashNet) sólo reconoce estos materiales; los demás dependen del texto
MATERIALES_VISUALES = {'papel_carton', 'vidrio', 'metal', 'plastico', 'sanitarios'}
MATERIALES_SOLO_TEXTO = {'organicos', 'electronicos', 'peligrosos'}

# Dónde llevar cada material (lo usa el agente cuando la pregunta de seguimiento es «¿dónde lo llevo?»)
DONDE_LLEVAR = {
    'organicos': 'Los orgánicos no se llevan a un centro de acopio: entrégalos en la recolección de orgánicos de tu '
                 'municipio o aprovéchalos para hacer composta en casa.',
    'plastico': 'Lleva los plásticos limpios y aplastados a un centro de acopio, punto limpio o máquina de reciclaje '
                'de PET; algunos supermercados tienen contenedores para botellas.',
    'papel_carton': 'Lleva el papel y el cartón limpios, secos y aplanados a un centro de acopio o entrégalos en la '
                    'recolección de reciclables de tu municipio.',
    'vidrio': 'Lleva las botellas y frascos limpios y sin tapa a un centro de acopio o contenedor de vidrio. Los focos '
              'ahorradores van a un punto de manejo especial.',
    'metal': 'Lleva las latas limpias y aplastadas a un centro de acopio, máquina de reciclaje o chatarrería.',
    'electronicos': 'Lleva las pilas y los aparatos electrónicos a un punto de acopio de electrónicos (jornadas como '
                    'el Reciclatrón) o a los contenedores de pilas de escuelas, plazas y tiendas participantes.',
    'peligrosos': 'Entrega los medicamentos caducos en los contenedores SINGREM de las farmacias; el aceite usado, en '
                  'frascos cerrados, en un centro de acopio; y pinturas, solventes o jeringas, en las jornadas de '
                  'residuos peligrosos de tu municipio.',
    'sanitarios': 'Los residuos sanitarios no se llevan a centros de acopio: van en una bolsa cerrada con la basura '
                  'no reciclable de la recolección municipal.',
}

# Advertencias de seguridad que la capa reactiva del agente agrega siempre que aparece el material
ADVERTENCIAS = {
    'electronicos': '⚠️ Contiene metales pesados: no lo tires a la basura común ni lo quemes.',
    'peligrosos': '⚠️ Residuo peligroso: no lo tires al drenaje ni a la basura común, y mantenlo fuera del alcance '
                  'de niñas y niños.',
}

# ---------------------------------------------------------------- Clases del clasificador visual (TrashNet)
CLASES_VISUALES = ['cartón', 'vidrio', 'metal', 'papel', 'plástico', 'basura (no reciclable)']
INFO_CLASE = [
    {'material': 'papel_carton', 'consejo': 'Aplánalo y verifica que esté limpio y seco.'},
    {'material': 'vidrio', 'consejo': 'Enjuágalo y retira la tapa; no lo mezcles con focos, espejos ni cerámica.'},
    {'material': 'metal', 'consejo': 'Enjuágalo y, si es una lata, aplástala.'},
    {'material': 'papel_carton', 'consejo': 'Debe estar limpio y seco; el papel con grasa o encerado no se recicla.'},
    {'material': 'plastico', 'consejo': 'Vacíalo, enjuágalo y aplástalo.'},
    {'material': 'sanitarios', 'consejo': 'Si tiene alguna parte reciclable, sepárala antes de tirarlo.'},
]

# ---------------------------------------------------------------- Palabras clave de materiales (detector de la Fase 1)
CLAVES_MATERIAL = {
    'organicos': ['organico', 'organicos', 'cascara', 'cascaras', 'restos de comida', 'comida', 'fruta', 'frutas',
                  'verdura', 'verduras', 'cafe', 'cascaron', 'huesos', 'tortilla', 'jardin', 'pasto', 'hojas secas',
                  'composta'],
    'plastico': ['plastico', 'plasticos', 'pet', 'botella', 'botellas', 'botella de plastico', 'envase', 'envases',
                 'bolsa', 'bolsas', 'unicel', 'popote', 'popotes', 'tapa', 'tapas', 'tupper', 'polietileno', 'pvc'],
    'papel_carton': ['papel', 'carton', 'periodico', 'periodicos', 'revista', 'revistas', 'caja', 'cajas', 'cuaderno',
                     'cuadernos', 'libro', 'libros', 'hojas de papel', 'folleto', 'folletos'],
    'vidrio': ['vidrio', 'vidrios', 'frasco', 'frascos', 'cristal', 'botella de vidrio', 'envase de vidrio', 'foco',
               'focos', 'espejo', 'espejos', 'ceramica', 'loza', 'ventana'],
    'metal': ['lata', 'latas', 'aluminio', 'metal', 'metales', 'hojalata', 'chatarra', 'cobre', 'fierro', 'hierro',
              'acero', 'aerosol', 'aerosoles'],
    'electronicos': ['pila', 'pilas', 'bateria', 'baterias', 'celular', 'celulares', 'telefono', 'computadora',
                     'laptop', 'cargador', 'cargadores', 'electronico', 'electronicos', 'cable', 'cables',
                     'television', 'televisor', 'pantalla', 'impresora', 'audifonos', 'tablet'],
    'peligrosos': ['medicina', 'medicinas', 'medicamento', 'medicamentos', 'pastillas', 'jarabe', 'aceite', 'pintura',
                   'pinturas', 'solvente', 'solventes', 'quimico', 'quimicos', 'jeringa', 'jeringas', 'aguja',
                   'agujas', 'insecticida', 'termometro', 'gasolina', 'thinner'],
    'sanitarios': ['pañal', 'pañales', 'papel higienico', 'toalla sanitaria', 'toallas sanitarias', 'toallitas',
                   'cubrebocas', 'colilla', 'colillas', 'cigarro', 'cigarros', 'chicle', 'chicles', 'servilleta',
                   'servilletas', 'curita', 'curitas', 'hisopo', 'hisopos', 'rastrillo'],
}

INTENCIONES_CONVERSACIONALES = {'saludo', 'despedida', 'agradecimiento', 'ayuda'}
INTENCIONES_SEGUIMIENTO = {'acopio', 'recoleccion', 'consejos', 'desconocida'}


def primera_frase(texto):
    corte = texto.find('. ')
    return texto[:corte + 1] if corte > 0 else texto

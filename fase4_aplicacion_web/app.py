"""ReciclaBot · aplicación web (Streamlit).

Interfaz del asistente para la separación de residuos. No ejecuta los modelos directamente: consume los
servicios de inferencia de la API REST de Flask (`api.py`):
  1. si existe RECICLABOT_API_URL (variable de entorno o secreto de Streamlit) y responde, usa esa API;
  2. si no, levanta la API dentro del mismo proceso y la consume por HTTP en localhost;
  3. como último respaldo llama a los servicios sin HTTP.

Ejecutar:  streamlit run app.py
"""
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from reciclabot_ia import config
from reciclabot_ia.cliente import ClienteDirecto, ClienteHTTP, ErrorCliente, iniciar_api_integrada
from reciclabot_ia.conocimiento import ADVERTENCIAS, CONTENEDOR, MATERIALES, NOMBRE, RESPUESTAS

st.set_page_config(page_title='ReciclaBot · separa bien tus residuos', page_icon='♻️', layout='wide')

RAIZ = Path(__file__).resolve().parent
TIPOS = sorted(config.EXTENSIONES)
EJEMPLOS = {'Botella de vidrio': 'vidrio.jpg', 'Caja de cartón': 'carton.jpg', 'Lata de metal': 'metal.jpg',
            'Hoja de papel': 'papel.jpg', 'Envase de plástico': 'plastico.jpg', 'Envoltura (basura)': 'basura.jpg',
            'Foto dudosa (lata)': 'dudosa_lata.jpg'}
SUGERENCIAS = ['¿Dónde tiro las pilas?', '¿Cómo separo el plástico?', 'Se me caducaron unos medicamentos',
               'Dame consejos para generar menos basura']
ICONOS = {'organicos': '🍌', 'plastico': '🧴', 'papel_carton': '📦', 'vidrio': '🍾', 'metal': '🥫',
          'electronicos': '🔋', 'peligrosos': '☣️', 'sanitarios': '🧻'}
BIENVENIDA = ('¡Hola! Soy **ReciclaBot**. Escríbeme tu duda sobre cómo separar un residuo o adjunta una foto con el '
              'clip 📎 y te digo de qué material parece, en qué contenedor va y cómo prepararlo.')


# =====================================================================
# 1. Conexión con los servicios de inferencia
# =====================================================================
def _url_configurada():
    url = os.environ.get('RECICLABOT_API_URL')
    if not url:
        try:
            url = st.secrets.get('RECICLABOT_API_URL')
        except Exception:                                   # no hay archivo de secretos
            url = None
    return (url or '').strip() or None


@st.cache_resource(show_spinner='Preparando los servicios de ReciclaBot…')
def conectar():
    """Se ejecuta una vez por servidor: decide con qué servicio de inferencia trabaja la interfaz."""
    aviso = None
    url = _url_configurada()
    if url and os.environ.get('RECICLABOT_MODO') != 'directo':
        cliente = ClienteHTTP(url)
        try:
            cliente.salud()
            return cliente, {'modo': 'API externa', 'url': url, 'aviso': None}
        except ErrorCliente:
            aviso = 'La API externa configurada no respondió; se usa el servicio integrado.'
    if os.environ.get('RECICLABOT_MODO') != 'directo':
        local = iniciar_api_integrada()
        if local:
            return ClienteHTTP(local), {'modo': 'API integrada', 'url': local, 'aviso': aviso}
        aviso = 'No se pudo iniciar la API integrada; se usan los servicios sin HTTP.'
    return ClienteDirecto(), {'modo': 'Servicios directos', 'url': None, 'aviso': aviso}


def llamar(operacion, *args, **kwargs):
    """Llama al servicio; si la conexión falla, se reconecta una vez (p. ej. la API externa dejó de responder)."""
    cliente, _ = conectar()
    try:
        return getattr(cliente, operacion)(*args, **kwargs)
    except ErrorCliente as error:
        if not error.recuperable:
            raise
        conectar.clear()
        cliente, _ = conectar()
        return getattr(cliente, operacion)(*args, **kwargs)


# =====================================================================
# 2. Estado de la sesión (sobrevive a cada rerun; no se guarda en disco)
# =====================================================================
def iniciar_sesion():
    st.session_state.setdefault('mensajes', [{'rol': 'assistant', 'texto': BIENVENIDA}])
    st.session_state.setdefault('contexto', {})
    st.session_state.setdefault('fotos', 0)
    st.session_state.setdefault('valorados', set())
    st.session_state.setdefault('analisis', {})


def validar_archivo(nombre, contenido):
    """Validación en la interfaz antes de llamar a la API (la API vuelve a validar)."""
    if '.' not in nombre or nombre.rsplit('.', 1)[1].lower() not in config.EXTENSIONES:
        return f'Ese tipo de archivo no se puede analizar. Usa una imagen {", ".join(TIPOS).upper()}.'
    if len(contenido) > config.MAX_MB * 1024 * 1024:
        return f'La imagen pesa {len(contenido) / 1e6:.1f} MB; el máximo es {config.MAX_MB} MB.'
    return None


def procesar_turno(texto, nombre=None, contenido=None):
    """Agrega el turno del usuario, consulta al agente y agrega la respuesta (o el error) al historial."""
    texto = (texto or '').strip()
    if not texto and contenido is None:
        return
    st.session_state.mensajes.append({'rol': 'user', 'texto': texto, 'imagen': contenido, 'nombre': nombre})
    problema = validar_archivo(nombre, contenido) if contenido is not None else None
    if not problema and len(texto) > config.MAX_CARACTERES:
        problema = f'Tu mensaje tiene {len(texto)} caracteres; el máximo es {config.MAX_CARACTERES}.'
    if problema:
        st.session_state.mensajes.append({'rol': 'assistant', 'error': problema})
        return
    try:
        with st.spinner('ReciclaBot está analizando tu consulta…'):
            r = llamar('agente', texto, nombre, contenido, st.session_state.contexto)
    except ErrorCliente as error:
        detalle = f' (referencia {error.id})' if error.id else ''
        st.session_state.mensajes.append({'rol': 'assistant', 'error': error.mensaje + detalle})
        return
    st.session_state.contexto = r.get('contexto', {})
    st.session_state.fotos += contenido is not None
    st.session_state.mensajes.append({'rol': 'assistant', 'texto': r['respuesta'], 'resultado': r})


# =====================================================================
# 3. Componentes de la interfaz
# =====================================================================
def tabla_probabilidades(probabilidades):
    datos = pd.DataFrame({'clase': list(probabilidades), 'probabilidad': list(probabilidades.values())})
    st.bar_chart(datos.sort_values('probabilidad', ascending=False), x='clase', y='probabilidad', horizontal=True,
                 height=230, color='#2E7D32')


def mostrar_respuesta(m, mostrar_traza):
    if m.get('error'):
        st.error('No pude completar la operación. ' + m['error'], icon='⚠️')
        return
    st.markdown(m['texto'])
    r = m.get('resultado')
    if not r:
        return
    if r.get('advertencia'):
        st.warning(r['advertencia'])
    datos = []
    if r.get('material'):
        datos.append(f"{ICONOS.get(r['material'], '🏷️')} **{r['material_nombre'].capitalize()}** → {r['contenedor']}")
    if r.get('vision'):
        v = r['vision']
        datos.append(f"📷 {v['clase']} · confianza {v['confianza']:.0%} ({v['nivel_confianza']})")
    if r.get('intencion') and r['intencion'] != 'desconocida':
        datos.append(f"💬 intención «{r['intencion']}»")
    datos.append(f"⏱️ {r['tiempo_ms']:.0f} ms")
    st.caption(' · '.join(datos))
    if mostrar_traza:
        with st.expander('¿Cómo lo decidió el agente?'):
            for paso in r['traza']:
                st.markdown(f"- **{paso['capa'].capitalize()}:** {paso['detalle']}")
            if r.get('vision'):
                tabla_probabilidades(r['vision']['probabilidades'])
            st.caption('Componentes usados: ' + ', '.join(r['componentes']) + f" · referencia {r['id']}")
    valor = st.feedback('thumbs', key=f"valoracion_{r['id']}")
    if valor is not None and r['id'] not in st.session_state.valorados:
        st.session_state.valorados.add(r['id'])
        try:
            llamar('valorar', r['id'], valor == 1)
        except ErrorCliente:
            pass


def pestana_asistente(mostrar_traza):
    st.subheader('Pregunta o envía una foto')
    zona = st.container(height=470)

    st.caption('Prueba con una pregunta frecuente o con una foto de ejemplo:')
    columnas = st.columns(len(SUGERENCIAS))
    pendiente = None
    for columna, sugerencia in zip(columnas, SUGERENCIAS):
        if columna.button(sugerencia, use_container_width=True):
            pendiente = (sugerencia, None, None)
    c1, c2 = st.columns([3, 1])
    ejemplo = c1.selectbox('Foto de ejemplo', list(EJEMPLOS), label_visibility='collapsed')
    if c2.button('Enviar foto de ejemplo', use_container_width=True):
        ruta = RAIZ / 'ejemplos' / EJEMPLOS[ejemplo]
        pendiente = ('¿Qué residuo es y dónde va?', ruta.name, ruta.read_bytes())

    entrada = st.chat_input('Escribe tu duda o adjunta una foto del residuo…', accept_file=True, file_type=TIPOS,
                            max_chars=config.MAX_CARACTERES)
    if entrada:
        archivo = entrada.files[0] if entrada.files else None
        pendiente = (entrada.text, archivo.name if archivo else None, archivo.getvalue() if archivo else None)
    if pendiente:
        procesar_turno(*pendiente)

    with zona:
        for m in st.session_state.mensajes:
            with st.chat_message(m['rol'], avatar='♻️' if m['rol'] == 'assistant' else '🧑'):
                if m['rol'] == 'user':
                    if m.get('imagen'):
                        try:
                            st.image(m['imagen'], caption=m.get('nombre'), width=220)
                        except Exception:
                            st.caption(f"📎 {m.get('nombre')} (no se pudo mostrar)")
                    if m.get('texto'):
                        st.markdown(m['texto'])
                else:
                    mostrar_respuesta(m, mostrar_traza)


def pestana_clasificador():
    st.subheader('Clasificador visual de residuos')
    st.info('Red neuronal convolucional ResNet50 con transferencia de aprendizaje, entrenada con TrashNet. Reconoce '
            '6 materiales: cartón, vidrio, metal, papel, plástico y basura no reciclable.')
    c1, c2 = st.columns(2)
    archivo = c1.file_uploader('Sube una foto del residuo', type=TIPOS)
    if c1.toggle('Usar la cámara del dispositivo'):
        foto = c1.camera_input('Toma una foto del residuo')
        archivo = foto or archivo
    if archivo is None:
        c2.caption('Consejo: fotografía un solo objeto, completo, con buena luz y sobre un fondo liso.')
        return
    contenido = archivo.getvalue()
    problema = validar_archivo(archivo.name, contenido)
    if problema:
        c2.error(problema, icon='⚠️')
        return
    clave = hashlib.md5(contenido).hexdigest()
    if clave not in st.session_state.analisis:              # cada foto se analiza una sola vez por sesión
        try:
            with st.spinner('Analizando la imagen…'):
                st.session_state.analisis[clave] = llamar('clasificar_imagen', archivo.name, contenido)
            st.session_state.fotos += 1
        except ErrorCliente as error:
            c2.error('No pude completar la operación. ' + error.mensaje, icon='⚠️')
            return
    r = st.session_state.analisis[clave]
    c1.image(contenido, caption=archivo.name, use_container_width=True)
    with c2:
        if r['nivel_confianza'] == 'alta':
            st.success(f"**{r['clase'].capitalize()}** · confianza {r['confianza']:.0%}")
        elif r['nivel_confianza'] == 'media':
            st.warning(f"Probablemente **{r['clase']}** ({r['confianza']:.0%}); también podría ser "
                       f"{r['segunda_clase']} ({r['segunda_confianza']:.0%}). Verifica el material.")
        else:
            st.error(f"No estoy seguro: {r['clase']} ({r['confianza']:.0%}) o {r['segunda_clase']} "
                     f"({r['segunda_confianza']:.0%}). Prueba con otra foto o pregunta en el asistente.")
        if r['nivel_confianza'] != 'baja':
            st.markdown(f"**Material:** {ICONOS.get(r['material'], '')} {r['material_nombre'].capitalize()}  \n"
                        f"**Contenedor:** {r['contenedor']}")
            st.markdown(f"**Cómo prepararlo:** {r['consejo']}")
        tabla_probabilidades(r['probabilidades'])
        st.caption(f"{r['aviso']} · inferencia en {r['tiempo_ms']:.0f} ms")


def pestana_guia():
    st.subheader('Guía rápida de separación')
    st.caption('Información orientativa: las reglas, los colores de los contenedores y los horarios dependen de cada municipio.')
    columnas = st.columns(2)
    for i, material in enumerate(MATERIALES):
        with columnas[i % 2].container(border=True):
            st.markdown(f"#### {ICONOS[material]} {NOMBRE[material].capitalize()}")
            st.markdown(f"**Contenedor:** {CONTENEDOR[material]}")
            st.write(RESPUESTAS[material])
            if material in ADVERTENCIAS:
                st.warning(ADVERTENCIAS[material])


def _leer_json(nombre):
    ruta = RAIZ / 'evidencias' / nombre
    return json.loads(ruta.read_text(encoding='utf-8')) if ruta.exists() else None


def pestana_funcionamiento():
    st.subheader('Cómo funciona ReciclaBot')
    diagrama = RAIZ / 'docs' / 'arquitectura_final.png'
    if diagrama.exists():
        st.image(str(diagrama), use_container_width=True)
    st.markdown('''
**1. Chatbot de PLN.** El mensaje se tokeniza, se normaliza, se le quitan las palabras vacías y se reduce a raíces
(NLTK). Se representa con TF-IDF de palabras y de n-gramas de caracteres, y una SVM lineal lo clasifica en una de
17 intenciones o lo rechaza si está fuera del tema.

**2. Clasificador visual.** La foto se redimensiona a 224 × 224 y pasa por ResNet50 preentrenada en ImageNet
(congelada) y una capa final entrenada con TrashNet, que entrega la probabilidad de 6 materiales.

**3. Agente inteligente híbrido.** Recibe lo que percibieron los dos modelos y la memoria de la conversación.
Su capa **reactiva** aplica reglas inmediatas (saludos, pedir la foto, advertencias de seguridad) y su capa
**deliberativa** compara el texto con la imagen, pondera la confianza y decide: responder, responder con cautela,
pedir aclaración o usar el contexto. Cada respuesta incluye la traza de la decisión.

**4. Servicios.** La interfaz (Streamlit) consume los modelos a través de una API REST (Flask) con los endpoints
`/chatbot`, `/predict-image`, `/agente`, `/health` y `/metrics`.
''')
    chatbot, vision = _leer_json('metricas_chatbot.json'), _leer_json('metricas_vision.json')
    if chatbot or vision:
        st.markdown('#### Métricas de los modelos (conjuntos de prueba)')
        columnas = st.columns(4)
        if chatbot:
            columnas[0].metric('Chatbot · accuracy', f"{chatbot['prueba_final']['accuracy']:.3f}")
            columnas[1].metric('Chatbot · F1 macro', f"{chatbot['prueba_final']['f1_macro']:.3f}")
        if vision:
            columnas[2].metric('Visión · accuracy', f"{vision['clasificador']['exactitud']:.3f}")
            columnas[3].metric('Visión · F1 macro', f"{vision['clasificador']['f1_macro']:.3f}")
            alta = vision['politica']['bandas']['alta']
            st.caption(f"Con confianza alta (≥ {vision['umbrales']['alta']:.2f}) el clasificador visual responde el "
                       f"{alta['proporcion']:.0%} de las fotos de prueba con {alta['exactitud']:.1%} de exactitud; en el "
                       'resto el agente responde con cautela o pide otra foto.')
        st.caption('Detalle, matrices de confusión y pruebas: carpeta `evidencias/` del repositorio.')


def pestana_uso_responsable():
    st.subheader('Uso responsable')
    st.warning('ReciclaBot es un prototipo educativo. Su información es orientativa y no sustituye las indicaciones '
               'de tu municipio ni de las autoridades ambientales.')
    st.markdown(f'''
- **Privacidad.** Las fotos se procesan en memoria y no se guardan. El registro del servicio sólo conserva
  metadatos (hora, intención, clase, confianza y tiempo de respuesta), nunca tu texto ni tu imagen. El historial
  vive en tu sesión y se borra con «Nueva conversación» o al cerrar la pestaña.
- **No subas** fotos con rostros, documentos o datos personales: el modelo sólo necesita ver el residuo.
- **El modelo se equivoca.** Reconoce 6 materiales fotografiados sobre fondo liso; con fotos reales puede fallar,
  incluso con confianza alta. Por eso muestra su confianza, pide otra foto cuando duda y nunca reemplaza tu criterio.
- **Residuos peligrosos.** Para pilas, medicamentos, aceites, pinturas o jeringas el asistente siempre agrega una
  advertencia; ante la duda, trátalos como residuo peligroso y consulta a tu municipio.
- **Límites.** Máximo {config.MAX_MB} MB por imagen ({", ".join(TIPOS).upper()}) y {config.MAX_CARACTERES}
  caracteres por mensaje. No conoce horarios ni reglas específicas de cada localidad.
- **Tu opinión cuenta.** Los botones 👍 👎 de cada respuesta alimentan el monitoreo para detectar fallas.
''')


def pestana_monitoreo():
    st.subheader('Monitoreo del servicio')
    st.caption('Contadores en memoria del servicio de inferencia (se reinician con el servidor).')
    st.button('Actualizar')
    try:
        m = llamar('metricas')
    except ErrorCliente as error:
        st.error('No pude consultar el monitoreo. ' + error.mensaje, icon='⚠️')
        return
    columnas = st.columns(4)
    columnas[0].metric('Solicitudes', m['solicitudes'])
    columnas[1].metric('Errores', m['errores'], f"{m['tasa_error']:.1%} del total", delta_color='off')
    columnas[2].metric('Minutos activo', round(m['segundos_activo'] / 60, 1))
    valoraciones = m.get('valoraciones', {})
    columnas[3].metric('Valoraciones 👍 / 👎', f"{valoraciones.get('util', 0)} / {valoraciones.get('no_util', 0)}")
    if m['endpoints']:
        tabla = pd.DataFrame(m['endpoints']).T.rename_axis('endpoint').reset_index()
        st.dataframe(tabla, hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    if m.get('intenciones'):
        c1.markdown('**Intenciones detectadas**')
        c1.bar_chart(pd.Series(m['intenciones'], name='consultas').sort_values(), horizontal=True, color='#1F4E79')
    if m.get('clases_visuales'):
        c2.markdown('**Clases visuales y nivel de confianza**')
        c2.bar_chart(pd.Series(m['clases_visuales'], name='fotos').sort_values(), horizontal=True, color='#2E7D32')
        c2.caption('Confianza: ' + ', '.join(f'{k} {v}' for k, v in m.get('niveles_confianza', {}).items()))
    if m.get('ultimos_errores'):
        st.markdown('**Últimos errores registrados**')
        st.dataframe(pd.DataFrame(m['ultimos_errores']), hide_index=True, use_container_width=True)


# =====================================================================
# 4. Página
# =====================================================================
iniciar_sesion()
cliente, conexion = conectar()

st.markdown('<style>.block-container{padding-top:2.2rem;padding-bottom:1rem} h1{padding-bottom:0.2rem}</style>',
            unsafe_allow_html=True)
st.title('♻️ ReciclaBot')
st.caption('Asistente inteligente para separar correctamente los residuos de casa · chatbot de PLN + clasificador '
           'visual + agente inteligente')

with st.sidebar:
    st.header('Estado del servicio')
    try:
        salud = cliente.salud()
        st.success(f"Servicio de inferencia activo · {conexion['modo']}", icon='✅')
        vision = salud['modelos']['vision']
        st.caption(f"Versión {salud['version']} · clasificador visual "
                   + ('cargado' if vision['cargado'] else 'cargándose (la primera foto puede tardar unos segundos)'))
    except ErrorCliente as error:
        st.error('El servicio de inferencia no responde. ' + error.mensaje, icon='⚠️')
    if conexion.get('aviso'):
        st.warning(conexion['aviso'])
    st.divider()
    st.header('Tu sesión')
    mostrar_traza = st.toggle('Mostrar cómo decidió el agente', value=True)
    espacio_metricas = st.container()
    if st.button('Nueva conversación', use_container_width=True):
        for clave in ('mensajes', 'contexto', 'fotos', 'valorados', 'analisis'):
            st.session_state.pop(clave, None)
        st.rerun()
    st.info('🔒 Tus fotos se procesan en memoria y no se guardan.')

pestanas = st.tabs(['💬 Asistente', '📷 Clasificar una foto', '🗂️ Guía de separación', '🧠 Cómo funciona',
                    '⚖️ Uso responsable', '📈 Monitoreo'])
with pestanas[0]:
    pestana_asistente(mostrar_traza)
with pestanas[1]:
    pestana_clasificador()
with pestanas[2]:
    pestana_guia()
with pestanas[3]:
    pestana_funcionamiento()
with pestanas[4]:
    pestana_uso_responsable()
with pestanas[5]:
    pestana_monitoreo()

# Las métricas de la sesión van al final para incluir lo ocurrido en esta ejecución
with espacio_metricas:
    c1, c2 = st.columns(2)
    c1.metric('Mensajes', sum(m['rol'] == 'user' for m in st.session_state.mensajes))
    c2.metric('Fotos analizadas', st.session_state.fotos)
    material = st.session_state.contexto.get('ultimo_material')
    if material:
        st.caption(f'Tema de la conversación: {NOMBRE[material]}')

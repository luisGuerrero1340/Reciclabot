"""Genera los diagramas de la documentación final: arquitectura, flujo del agente y despliegue.

Uso:  python docs/generar_diagramas.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DOCS = Path(__file__).resolve().parent
EVIDENCIAS = DOCS.parent / 'evidencias'
CHAT = json.loads((EVIDENCIAS / 'metricas_chatbot.json').read_text(encoding='utf-8'))
VIS = json.loads((EVIDENCIAS / 'metricas_vision.json').read_text(encoding='utf-8'))
plt.rcParams['font.family'] = 'DejaVu Sans'

AZUL, AZUL_C = '#1F4E79', '#DEEAF6'
VERDE, VERDE_C = '#1B5E20', '#E8F5E9'
NARANJA, NARANJA_C = '#B45309', '#FFF4E0'
MORADO, MORADO_C = '#4A148C', '#EDE7F6'
ROJO, ROJO_C = '#8B2F2F', '#FBEAEA'
GRIS, GRIS_C = '#424242', '#F3F3F3'


def caja(ax, x, y, w, h, titulo, lineas=(), fc=AZUL_C, ec=AZUL, fs_t=8, fs_l=6.6, sep=0.045, centrar=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.012', fc=fc, ec=ec, lw=1.4, zorder=3))
    ax.text(x + w / 2, y + h - 0.016, titulo, ha='center', va='top', fontsize=fs_t, fontweight='bold', color=ec,
            zorder=4, linespacing=1.15)
    if lineas:
        if centrar:
            ax.text(x + w / 2, y + h - 0.016 - sep, '\n'.join(lineas), ha='center', va='top', fontsize=fs_l,
                    color='#1a1a1a', linespacing=1.35, zorder=4)
        else:
            ax.text(x + 0.010, y + h - 0.016 - sep, '\n'.join(lineas), ha='left', va='top', fontsize=fs_l,
                    color='#1a1a1a', linespacing=1.35, zorder=4)


def marco(ax, x, y, w, h, titulo, color=GRIS):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.015', fc='none', ec=color, lw=1.0,
                                ls=(0, (4, 3)), zorder=1))
    ax.text(x + 0.008, y + h - 0.012, titulo, ha='left', va='top', fontsize=6.8, color=color, fontweight='bold',
            fontstyle='italic', zorder=2)


def flecha(ax, p1, p2, texto='', dx=0.0, dy=0.0, fs=6.0, estilo='-|>', color=GRIS, ls='-', curva=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=estilo, mutation_scale=10, color=color, lw=1.2, zorder=2,
                                 shrinkA=0, shrinkB=0, ls=ls, connectionstyle=f'arc3,rad={curva}'))
    if texto:
        ax.text((p1[0] + p2[0]) / 2 + dx, (p1[1] + p2[1]) / 2 + dy, texto, ha='center', va='center', fontsize=fs,
                color=color, zorder=5, linespacing=1.15, bbox=dict(fc='white', ec='none', pad=0.8))


def lienzo(ancho, alto, titulo):
    fig, ax = plt.subplots(figsize=(ancho, alto), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.text(0.5, 0.985, titulo, ha='center', va='center', fontsize=10.5, fontweight='bold', color='#111111')
    return fig, ax


def guardar(fig, nombre):
    fig.savefig(DOCS / nombre, bbox_inches='tight', facecolor='white', pad_inches=0.08)
    plt.close(fig)
    print('  ', nombre)


# ---------------------------------------------------------------------------------------------------------
def arquitectura():
    fig, ax = lienzo(9.6, 6.0, 'Arquitectura final de ReciclaBot')
    d, p, c = CHAT['dataset'], CHAT['prueba_final'], VIS['clasificador']

    # Usuario
    caja(ax, 0.005, 0.52, 0.125, 0.25, 'USUARIO', ['Navegador o', 'celular.', '', 'Escribe su duda', 'y/o adjunta', 'una foto.'],
         fc=VERDE_C, ec=VERDE, sep=0.05, centrar=True)

    # Presentación
    marco(ax, 0.155, 0.44, 0.225, 0.50, 'Capa de presentación')
    caja(ax, 0.165, 0.47, 0.205, 0.42, 'APLICACIÓN WEB\nStreamlit · app.py',
         ['• Chat con texto y foto', '• Clasificar una foto', '  (archivo o cámara)', '• Guía de separación',
          '• Cómo funciona / métricas', '• Uso responsable', '• Monitoreo', '',
          'Valida entradas, guarda la', 'memoria en la sesión y', 'traduce los errores.'], sep=0.085)

    # Servicios
    marco(ax, 0.405, 0.44, 0.215, 0.50, 'Capa de servicios')
    caja(ax, 0.415, 0.47, 0.195, 0.42, 'API REST · api.py\nFlask + waitress',
         ['POST /chatbot', 'POST /predict-image', 'POST /agente', 'POST /feedback', 'GET  /health',
          'GET  /metrics', '', 'Valida (400, 413, 415, 422),', 'responde siempre JSON y', 'registra cada solicitud.'],
         fc=MORADO_C, ec=MORADO, sep=0.085)

    # Inteligencia
    marco(ax, 0.645, 0.20, 0.350, 0.74, 'Capa de inteligencia · paquete reciclabot_ia')
    caja(ax, 0.655, 0.66, 0.330, 0.235, 'AGENTE HÍBRIDO · agente.py',
         ['Percepción: texto, imagen y memoria', 'Capa reactiva: reglas R1–R4 (inmediatas)',
          'Capa deliberativa: fusiona evidencia y pondera', 'la confianza → responder, responder con',
          'cautela, pedir aclaración o rechazar', 'Salida: respuesta + traza de la decisión'],
         fc=ROJO_C, ec=ROJO, sep=0.042, fs_l=6.4)
    caja(ax, 0.655, 0.405, 0.158, 0.215, 'CHATBOT DE PLN\ntexto.py',
         ['NLTK: tokens, stop-', 'words y stemming', 'TF-IDF palabras +', 'caracteres · SVM',
          f"Acc. {p['accuracy']:.3f} · F1 {p['f1_macro']:.3f}"], sep=0.075, fs_l=6.2)
    caja(ax, 0.827, 0.405, 0.158, 0.215, 'VISIÓN (CNN)\nvision.py',
         ['ResNet50 (ImageNet)', '+ capa densa', 'entrenada con', 'TrashNet · 6 clases',
          f"Acc. {c['exactitud']:.3f} · F1 {c['f1_macro']:.3f}"], sep=0.075, fs_l=6.2)
    caja(ax, 0.655, 0.225, 0.330, 0.14, 'BASE DE CONOCIMIENTO',
         ['8 categorías de residuos · contenedor · preparación', 'centros de acopio · advertencias de seguridad'],
         fc=NARANJA_C, ec=NARANJA, sep=0.045, fs_l=6.4, centrar=True)

    # Datos, monitoreo y despliegue
    caja(ax, 0.645, 0.02, 0.350, 0.14, 'DATOS Y MODELOS',
         [f"intenciones_final.csv: {d['frases']} frases, {d['clases']} clases",
          'cabeza_resnet50_trashnet.keras (TrashNet)'],
         fc=NARANJA_C, ec=NARANJA, sep=0.045, fs_l=6.3, centrar=True)
    caja(ax, 0.405, 0.20, 0.215, 0.19, 'MONITOREO',
         ['Contadores y latencias', 'por endpoint, códigos de', 'error y valoraciones',
          'Registro JSON rotativo', 'sin texto ni imágenes'], fc=GRIS_C, ec=GRIS, sep=0.045, fs_l=6.3)
    caja(ax, 0.005, 0.02, 0.615, 0.14, 'DESPLIEGUE EN LA NUBE',
         ['GitHub (código y modelos)  →  Streamlit Community Cloud (aplicación web con URL pública)',
          'Cloudflare Tunnel publica por HTTPS la API Flask del equipo local (RECICLABOT_API_URL)'],
         fc=VERDE_C, ec=VERDE, sep=0.045, fs_l=6.4, centrar=True)
    caja(ax, 0.155, 0.20, 0.225, 0.19, 'PRUEBAS',
         ['36 pruebas unitarias', '22 casos funcionales HTTP', 'Pruebas de carga', 'Pruebas de interfaz (E2E)'],
         fc=GRIS_C, ec=GRIS, sep=0.045, fs_l=6.3, centrar=True)

    # Flechas
    flecha(ax, (0.130, 0.67), (0.165, 0.67))
    flecha(ax, (0.165, 0.60), (0.130, 0.60))
    flecha(ax, (0.370, 0.72), (0.415, 0.72), 'HTTP\nJSON', dy=0.045, fs=5.8)
    flecha(ax, (0.415, 0.62), (0.370, 0.62), 'respuesta\n+ traza', dy=-0.045, fs=5.8)
    flecha(ax, (0.610, 0.78), (0.655, 0.78))
    flecha(ax, (0.655, 0.72), (0.610, 0.72))
    flecha(ax, (0.734, 0.66), (0.734, 0.62), estilo='<|-|>')
    flecha(ax, (0.906, 0.66), (0.906, 0.62), estilo='<|-|>')
    flecha(ax, (0.820, 0.365), (0.820, 0.405), estilo='-|>')
    flecha(ax, (0.820, 0.16), (0.820, 0.20), estilo='-|>')
    flecha(ax, (0.512, 0.47), (0.512, 0.39), estilo='-|>')
    guardar(fig, 'arquitectura_final.png')


# ---------------------------------------------------------------------------------------------------------
def flujo_agente():
    fig, ax = lienzo(9.6, 6.4, 'Agente inteligente híbrido de ReciclaBot: percepción → decisión → acción')

    # Percepción
    marco(ax, 0.005, 0.76, 0.99, 0.185, '1. PERCEPCIÓN')
    caja(ax, 0.02, 0.785, 0.30, 0.125, 'TEXTO  (chatbot de PLN)',
         ['Intención + puntaje de la SVM', 'Materiales nombrados (palabras clave)'], sep=0.042, centrar=True)
    caja(ax, 0.35, 0.785, 0.30, 0.125, 'IMAGEN  (clasificador visual)',
         ['Clase, confianza y segunda opción', 'Nivel: alta ≥ 0.80 · media ≥ 0.60 · baja'], sep=0.042, centrar=True)
    caja(ax, 0.68, 0.785, 0.30, 0.125, 'MEMORIA  (contexto de la sesión)',
         ['Último material y última intención', 'Número de turnos'], fc=NARANJA_C, ec=NARANJA, sep=0.042, centrar=True)

    # Reactiva
    marco(ax, 0.005, 0.47, 0.37, 0.265, '2. CAPA REACTIVA · reglas inmediatas', ROJO)
    caja(ax, 0.02, 0.49, 0.34, 0.205, 'Si una regla aplica, responde sin deliberar',
         ['R1  Sin texto ni imagen → pedir una consulta', 'R2  Saludo, despedida, agradecimiento,',
          '      ayuda… → respuesta directa', 'R3  Pide clasificar una foto y no la',
          '      adjuntó → solicitar la foto'], fc=ROJO_C, ec=ROJO, sep=0.042, fs_t=7.2, fs_l=6.5)

    # Deliberativa
    marco(ax, 0.395, 0.25, 0.60, 0.485, '3. CAPA DELIBERATIVA · fusión de evidencia y elección de la acción', MORADO)
    caja(ax, 0.41, 0.50, 0.275, 0.195, 'Sólo texto',
         ['• Material reconocido → responder', '• Dos materiales → responder ambos', '• «¿Dónde lo llevo?» → usa el material',
          '   del mensaje o de la memoria', '• Seguimiento («¿y eso?») → memoria', '• No reconocido → rechazar, no adivinar'],
         fc=MORADO_C, ec=MORADO, sep=0.036, fs_l=6.1)
    caja(ax, 0.705, 0.27, 0.275, 0.425, 'Con imagen (y texto opcional)',
         ['• El texto habla de un residuo que la', '   CNN no conoce (pilas, orgánicos…)', '   → prioriza el texto',
          '• Confianza alta → responde según', '   la imagen; si el texto discrepa,', '   lo señala',
          '• Confianza media/baja y el texto', '   nombra un material compatible', '   → el texto decide',
          '• Confianza media sin texto', '   → responde con cautela', '• Confianza baja sin texto',
          '   → pide otra foto o el material'], fc=MORADO_C, ec=MORADO, sep=0.036, fs_l=6.1)
    caja(ax, 0.41, 0.27, 0.275, 0.20, 'Percepción del texto (fusión)',
         ['• SVM y palabras clave coinciden', '   → se acepta', '• Discrepan y el puntaje < 0.20', '   → deciden las palabras clave',
          '• SVM bajo el umbral (−0.10) pero', '   se nombra un material → rescate'], fc=AZUL_C, ec=AZUL, sep=0.036, fs_l=6.1)

    # Seguridad
    marco(ax, 0.005, 0.25, 0.37, 0.195, 'REGLA REACTIVA DE SEGURIDAD · siempre', ROJO)
    caja(ax, 0.02, 0.27, 0.34, 0.135, 'R4  Residuos peligrosos',
         ['Si la decisión o el texto involucran pilas,', 'medicamentos, aceites, químicos o jeringas',
          '→ se agrega la advertencia de seguridad'], fc=ROJO_C, ec=ROJO, sep=0.038, fs_l=6.4, centrar=True)

    # Acción
    marco(ax, 0.005, 0.015, 0.99, 0.205, '4. ACCIÓN', VERDE)
    acciones = [('responder', 'Material, contenedor\ny preparación'), ('responder_con_cautela', 'Respuesta + pide\nconfirmar el material'),
                ('pedir_aclaracion', 'Otra foto o\nel material'), ('pedir_foto', 'Solicita adjuntar\nla imagen'),
                ('rechazar', 'Fuera de tema:\nno inventa')]
    ancho = 0.185
    for i, (nombre, detalle) in enumerate(acciones):
        caja(ax, 0.02 + i * (ancho + 0.0105), 0.075, ancho, 0.105, nombre, detalle.split('\n'), fc=VERDE_C, ec=VERDE,
             fs_t=7.0, fs_l=6.2, sep=0.036, centrar=True)
    ax.text(0.5, 0.045, 'Cada respuesta incluye la traza (qué percibió, qué regla o razonamiento aplicó) y actualiza la memoria '
            'que viaja al cliente como «contexto».', ha='center', va='center', fontsize=6.6, color=VERDE, fontstyle='italic')

    flecha(ax, (0.17, 0.76), (0.17, 0.735))
    flecha(ax, (0.50, 0.76), (0.50, 0.735))
    flecha(ax, (0.83, 0.76), (0.83, 0.735))
    flecha(ax, (0.375, 0.60), (0.395, 0.60), '', estilo='-|>')

    flecha(ax, (0.19, 0.47), (0.19, 0.445))
    flecha(ax, (0.395, 0.345), (0.375, 0.345))
    flecha(ax, (0.19, 0.25), (0.19, 0.22))
    flecha(ax, (0.70, 0.25), (0.70, 0.22))
    guardar(fig, 'flujo_agente.png')


# ---------------------------------------------------------------------------------------------------------
def despliegue():
    fig, ax = lienzo(9.6, 4.6, 'Despliegue de ReciclaBot en la nube')
    caja(ax, 0.01, 0.52, 0.17, 0.33, 'EQUIPO DE\nDESARROLLO', ['VS Code', 'Python 3.12', 'pruebas locales', 'git push'],
         fc=GRIS_C, ec=GRIS, sep=0.11, centrar=True)
    caja(ax, 0.245, 0.52, 0.19, 0.33, 'GITHUB\nrepositorio público', ['Código por fases', 'requirements.txt', 'datos y modelo',
                                                                    '.streamlit/config.toml'], sep=0.11, centrar=True)
    caja(ax, 0.49, 0.52, 0.255, 0.33, 'STREAMLIT COMMUNITY CLOUD',
         ['Despliegue automático en cada push:', 'instala requirements.txt y', 'ejecuta fase4_aplicacion_web/app.py', '',
          'URL pública: https://….streamlit.app'], fc=VERDE_C, ec=VERDE, sep=0.06, centrar=True, fs_t=7.4, fs_l=6.3)
    caja(ax, 0.80, 0.52, 0.19, 0.33, 'USUARIOS', ['Navegador de', 'computadora', 'o celular (HTTPS)'], fc=VERDE_C, ec=VERDE,
         sep=0.075, centrar=True)

    marco(ax, 0.01, 0.04, 0.50, 0.38, 'Equipo local (inferencia propia) · opcional')
    caja(ax, 0.025, 0.07, 0.215, 0.29, 'API REST Flask', ['waitress · 127.0.0.1:5000', 'chatbot, CNN y agente', '/health · /metrics'],
         fc=MORADO_C, ec=MORADO, sep=0.06, centrar=True)
    caja(ax, 0.28, 0.07, 0.215, 0.29, 'cloudflared', ['Túnel saliente cifrado', 'sin abrir puertos', 'ni IP pública'],
         fc=NARANJA_C, ec=NARANJA, sep=0.06, centrar=True)
    caja(ax, 0.58, 0.07, 0.41, 0.29, 'CLOUDFLARE TUNNEL (red de Cloudflare)',
         ['URL pública HTTPS: https://….trycloudflare.com', 'La app en la nube la consume si se configura el secreto',
          'RECICLABOT_API_URL; si no responde, usa su API integrada.'], fc=NARANJA_C, ec=NARANJA, sep=0.06, centrar=True,
         fs_t=7.4, fs_l=6.3)

    flecha(ax, (0.18, 0.685), (0.245, 0.685), 'push', dy=0.04)
    flecha(ax, (0.435, 0.685), (0.49, 0.685))
    flecha(ax, (0.80, 0.685), (0.745, 0.685), 'HTTPS', dy=0.04, estilo='<|-|>')
    flecha(ax, (0.24, 0.215), (0.28, 0.215), estilo='<|-|>')
    flecha(ax, (0.495, 0.215), (0.58, 0.215), 'túnel', dy=0.04, estilo='<|-|>')
    flecha(ax, (0.66, 0.52), (0.72, 0.36), 'API REST\n(JSON)', dx=0.055, estilo='<|-|>')
    guardar(fig, 'despliegue.png')


if __name__ == '__main__':
    print('Diagramas en', DOCS)
    arquitectura()
    flujo_agente()
    despliegue()

"""Prueba funcional de extremo a extremo de la interfaz web (Playwright) y capturas de pantalla de evidencia.

Recorre la aplicación como lo haría una persona: conversa, envía fotos, provoca errores y revisa cada pestaña.

Requisitos:  pip install playwright   (usa el navegador Edge ya instalado en Windows)
Uso:
    streamlit run app.py                                   # en otra terminal
    python pruebas/prueba_interfaz.py                      # prueba http://localhost:8501
    python pruebas/prueba_interfaz.py https://mi-app.streamlit.app   # prueba la URL pública
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parent.parent
EJEMPLOS = RAIZ / 'ejemplos'
CAPTURAS = RAIZ / 'evidencias' / 'capturas'
SALIDA = RAIZ / 'evidencias' / 'pruebas_interfaz.txt'
URL = next((a for a in sys.argv[1:] if a.startswith('http')), 'http://localhost:8501')
RESULTADOS = []


def anotar(caso, bien, detalle=''):
    RESULTADOS.append((caso, bien, detalle))
    print(f"  {'OK   ' if bien else 'FALLA'} {caso}" + (f' — {detalle}' if detalle else ''))


def capturar(pag, nombre):
    pag.wait_for_timeout(700)
    pag.screenshot(path=str(CAPTURAS / nombre))


def esperar_reposo(pag, espera=120000):
    """Espera a que Streamlit termine de ejecutar el script (desaparece el indicador «Running»)."""
    pag.wait_for_timeout(600)
    pag.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"]') && !document.querySelector('[data-testid=\"stSpinner\"]')",
        timeout=espera)
    pag.wait_for_timeout(500)


def mensajes(pag):
    return pag.get_by_test_id('stChatMessage').all_inner_texts()


def enviar(pag, texto=None, archivo=None):
    antes = len(mensajes(pag))
    if archivo:
        pag.get_by_test_id('stChatInput').locator('input[type="file"]').first.set_input_files(str(archivo))
        pag.wait_for_timeout(1500)
    entrada = pag.get_by_test_id('stChatInputTextArea').first
    entrada.click()
    if texto:
        entrada.fill(texto)
        pag.wait_for_timeout(300)
        entrada.press('Enter')
    else:
        pag.get_by_test_id('stChatInputSubmitButton').first.click()
    limite = time.time() + 120
    while time.time() < limite and len(mensajes(pag)) < antes + 2:
        pag.wait_for_timeout(400)
    esperar_reposo(pag)
    return mensajes(pag)[-1].replace('♻️', '').replace('⚠️', '').strip()


def pestana(pag, nombre):
    pag.get_by_role('tab', name=nombre).click()
    esperar_reposo(pag)


def main():
    CAPTURAS.mkdir(parents=True, exist_ok=True)
    print('Prueba de interfaz en', URL)
    with sync_playwright() as p:
        navegador = p.chromium.launch(channel='msedge', headless=True)
        pag = navegador.new_page(viewport={'width': 1380, 'height': 950})
        pag.goto(URL, wait_until='domcontentloaded')
        pag.get_by_text('Pregunta o envía una foto').first.wait_for(timeout=180000)
        esperar_reposo(pag)
        anotar('La aplicación carga y muestra el servicio activo',
               pag.get_by_text('Servicio de inferencia activo').count() > 0)
        capturar(pag, '01_inicio.png')

        # ---- conversación de texto
        r = enviar(pag, '¿Dónde tiro las pilas?')
        anotar('Chat: consulta de texto con advertencia de seguridad', 'pilas' in r.lower() and 'manejo especial' in r.lower(), r[:70])
        r = enviar(pag, 'Tengo unas botellas de vidrio')
        anotar('Chat: reconoce el material (vidrio)', 'vidrio' in r.lower(), r[:70])
        r = enviar(pag, '¿Y eso a dónde lo llevo?')
        anotar('Chat: usa la memoria de la conversación', 'vidrio' in r.lower(), r[:70])
        capturar(pag, '02_chat_texto_y_memoria.png')
        r = enviar(pag, '¿Quién ganó el partido de ayer?')
        anotar('Chat: rechaza una consulta fuera de tema', 'no logré identificar' in r.lower(), r[:70])
        capturar(pag, '03_chat_fuera_de_tema.png')

        # ---- foto en el chat (agente multimodal)
        r = enviar(pag, '¿Dónde tiro esto?', EJEMPLOS / 'carton.jpg')
        anotar('Chat: texto + foto (cartón)', 'cartón' in r.lower(), r[:70])
        capturar(pag, '04_chat_con_foto.png')
        r = enviar(pag, 'Es una botella de plástico', EJEMPLOS / 'dudosa_lata.jpg')
        anotar('Chat: foto dudosa + texto (el agente fusiona la evidencia)', 'plástico' in r.lower() or 'metal' in r.lower(), r[:70])
        capturar(pag, '05_chat_foto_dudosa.png')

        # ---- manejo de errores en el chat: archivo que no es una imagen
        falsa = CAPTURAS / '_no_es_imagen.jpg'
        falsa.write_bytes(b'esto no es una imagen')
        r = enviar(pag, '¿Qué es esto?', falsa)
        anotar('Errores: archivo dañado → mensaje claro, la app sigue funcionando', 'no pude' in r.lower(), r[:90])
        capturar(pag, '06_error_archivo_danado.png')
        falsa.unlink()
        r = enviar(pag, 'Gracias')
        anotar('Errores: la conversación continúa después de un error', 'gusto' in r.lower() or 'nada' in r.lower(), r[:60])

        # ---- pestaña del clasificador
        pestana(pag, 'Clasificar una foto')
        pag.get_by_test_id('stFileUploaderDropzoneInput').first.set_input_files(str(EJEMPLOS / 'vidrio.jpg'))
        pag.get_by_text('inferencia en').first.wait_for(timeout=120000)
        esperar_reposo(pag)
        anotar('Clasificador: foto de vidrio → clase, contenedor y probabilidades',
               pag.get_by_text('Inorgánicos reciclables').count() > 0)
        capturar(pag, '07_clasificador_visual.png')

        # ---- pestañas informativas
        pestana(pag, 'Guía de separación')
        anotar('Guía de separación visible', pag.get_by_text('Guía rápida de separación').count() > 0)
        capturar(pag, '08_guia.png')
        pestana(pag, 'Cómo funciona')
        anotar('Cómo funciona: arquitectura y métricas', pag.get_by_text('Chatbot · accuracy').count() > 0)
        capturar(pag, '09_como_funciona.png')
        pestana(pag, 'Uso responsable')
        anotar('Uso responsable visible', pag.get_by_text('prototipo educativo').count() > 0)
        capturar(pag, '10_uso_responsable.png')
        pestana(pag, 'Monitoreo')
        anotar('Monitoreo: contadores por endpoint', pag.get_by_text('Solicitudes').count() > 0)
        capturar(pag, '11_monitoreo.png')
        pag.mouse.wheel(0, 900)
        capturar(pag, '12_monitoreo_detalle.png')

        # ---- nueva conversación y vista de celular
        pestana(pag, 'Asistente')
        pag.get_by_role('button', name='Nueva conversación').click()
        esperar_reposo(pag)
        anotar('Nueva conversación borra el historial', len(mensajes(pag)) == 1)
        movil = navegador.new_page(viewport={'width': 400, 'height': 820}, is_mobile=True, device_scale_factor=2)
        movil.goto(URL, wait_until='domcontentloaded')
        movil.get_by_text('Pregunta o envía una foto').first.wait_for(timeout=120000)
        esperar_reposo(movil)
        anotar('La interfaz se adapta a la pantalla de un celular', movil.get_by_test_id('stChatInputTextArea').count() > 0)
        capturar(movil, '13_vista_celular.png')
        navegador.close()

    fallas = sum(not bien for _, bien, _ in RESULTADOS)
    lineas = [f'Prueba funcional de la interfaz web de ReciclaBot — {time.strftime("%Y-%m-%d %H:%M")}', f'URL: {URL}', '']
    lineas += [f"{'OK   ' if bien else 'FALLA'} {caso}" + (f'\n        ↳ {" ".join(detalle.split())}' if detalle else '')
               for caso, bien, detalle in RESULTADOS]
    lineas += ['', f'Resultado: {len(RESULTADOS) - fallas}/{len(RESULTADOS)} casos correctos.',
               'Capturas de pantalla en evidencias/capturas/.']
    SALIDA.write_text('\n'.join(lineas) + '\n', encoding='utf-8')
    print(lineas[-2])
    sys.exit(1 if fallas else 0)


if __name__ == '__main__':
    main()

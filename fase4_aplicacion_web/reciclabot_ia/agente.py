"""Agente inteligente híbrido de ReciclaBot.

Coordina el chatbot de PLN y el clasificador visual para cumplir un objetivo: identificar el material del
residuo e indicar su disposición correcta, pidiendo más información cuando la evidencia no alcanza.

- PERCEPCIÓN: intención y materiales del texto (SVM + palabras clave), clase y confianza de la imagen, y la
  memoria de la conversación (último material del que se habló).
- CAPA REACTIVA: reglas condición-acción de respuesta inmediata (entrada vacía, saludo, solicitud de foto) y
  una regla de seguridad que siempre agrega la advertencia de los residuos peligrosos.
- CAPA DELIBERATIVA: compara las hipótesis del texto y de la imagen, pondera su confianza y elige una acción:
  responder, responder con cautela, pedir aclaración o usar el contexto de la conversación.
- ACCIÓN: respuesta para el usuario, memoria actualizada y la traza de la decisión (transparencia).

El agente no guarda estado propio: recibe la memoria y la devuelve actualizada, de modo que la API es sin estado.
"""
from .conocimiento import (ADVERTENCIAS, CONTENEDOR, CONTENEDOR_DETALLE, DONDE_LLEVAR, INTENCIONES_CONVERSACIONALES,
                           MATERIALES, MATERIALES_SOLO_TEXTO, NOMBRE, RESPUESTAS, primera_frase)
from .texto import detectar_materiales, normalizar, tokenizar

CORTE_CONFLICTO = 0.20      # si el SVM puntúa menos que esto y las palabras clave indican otro material, ganan ellas
_PRONOMBRES = {'lo', 'la', 'los', 'las', 'eso', 'esto', 'esa', 'ese', 'esos', 'esas'}
_VERBOS_SEGUIMIENTO = {'tiro', 'tirar', 'llevo', 'llevar', 'recicla', 'reciclan', 'va', 'van', 'pongo', 'deposito',
                       'separo', 'hago'}


class Agente:
    def __init__(self, clasificador_texto, corte_conflicto=CORTE_CONFLICTO):
        self.clasificador = clasificador_texto
        self.corte = corte_conflicto

    # ------------------------------------------------------------ percepción del texto
    def interpretar_texto(self, texto):
        """Combina el clasificador de intenciones con el detector de palabras clave."""
        pred = self.clasificador.predecir(texto)
        materiales = detectar_materiales(texto)
        intencion, fuente = fusionar_intencion(pred['intencion'], pred['puntaje'], materiales, self.corte)
        m1 = materiales[0][0] if materiales else None
        return {**pred, 'texto_original': texto, 'intencion_final': intencion, 'fuente': fuente,
                'materiales': materiales, 'material': intencion if intencion in MATERIALES else m1}

    # ------------------------------------------------------------ ciclo percepción -> decisión -> acción
    def decidir(self, texto='', vision=None, memoria=None):
        memoria = {'ultimo_material': None, 'ultima_intencion': None, 'turnos': 0, **(memoria or {})}
        traza, componentes = [], ['agente']
        hay_texto, hay_imagen = bool(normalizar(texto or '')), vision is not None

        # ---- Percepción
        t = None
        if hay_texto:
            t = self.interpretar_texto(texto)
            componentes.append('nlp')
            mencion = ', '.join(f'{NOMBRE[m]} ({p})' for m, p in t['materiales']) or 'ninguno'
            traza.append(_paso('percepción', f"Texto → intención «{t['intencion_final']}» (puntaje SVM {t['puntaje']:+.2f}, "
                                             f"fuente: {t['fuente']}); materiales mencionados: {mencion}."))
        if hay_imagen:
            componentes.append('vision')
            traza.append(_paso('percepción', f"Imagen → {vision['clase']} ({vision['confianza']:.0%}), segunda opción "
                                             f"{vision['segunda_clase']} ({vision['segunda_confianza']:.0%}); "
                                             f"confianza {vision['nivel_confianza']}."))
        if memoria['ultimo_material']:
            traza.append(_paso('percepción', f"Memoria → último material de la conversación: {NOMBRE[memoria['ultimo_material']]}."))

        # ---- Capa reactiva: reglas de respuesta inmediata
        if not hay_texto and not hay_imagen:
            r = _resultado(RESPUESTAS['vacio'], 'pedir_aclaracion')
            traza.append(_paso('reactiva', 'Regla R1: no hay texto ni imagen → pedir una consulta.'))
        elif not hay_imagen and t['intencion_final'] in INTENCIONES_CONVERSACIONALES:
            r = _resultado(RESPUESTAS[t['intencion_final']], 'responder')
            traza.append(_paso('reactiva', f"Regla R2: intención conversacional «{t['intencion_final']}» → respuesta directa."))
        elif not hay_imagen and t['intencion_final'] == 'clasificar_imagen':
            r = _resultado(RESPUESTAS['clasificar_imagen'], 'pedir_foto')
            traza.append(_paso('reactiva', 'Regla R3: se pide clasificar una foto pero no se adjuntó → solicitar la foto.'))
        # ---- Capa deliberativa: fusión de evidencia y elección de la acción
        elif hay_imagen:
            r = self._deliberar_imagen(t, vision, traza)
        else:
            r = self._deliberar_texto(t, memoria, traza)

        # ---- Regla reactiva de seguridad: siempre se aplica sobre la decisión
        involucrados = [r['material']] + ([t['materiales'][0][0]] if t and t['materiales'] else [])
        peligro = next((m for m in involucrados if m in ADVERTENCIAS), None)
        if peligro:
            r['advertencia'] = ADVERTENCIAS[peligro]
            traza.append(_paso('reactiva', f'Regla R4 (seguridad): se menciona {NOMBRE[peligro]} → agregar advertencia.'))

        # ---- Acción y memoria
        if r['material']:
            memoria['ultimo_material'] = r['material']
        memoria['ultima_intencion'] = t['intencion_final'] if t else 'imagen'
        memoria['turnos'] += 1
        traza.append(_paso('acción', f"Acción «{r['accion']}»" + (f" sobre {NOMBRE[r['material']]} → {CONTENEDOR[r['material']]}."
                                                                  if r['material'] else '.')))
        return {
            'respuesta': r['respuesta'], 'accion': r['accion'], 'advertencia': r.get('advertencia'),
            'intencion': t['intencion_final'] if t else None, 'puntaje': t['puntaje'] if t else None,
            'fuente_intencion': t['fuente'] if t else None,
            'material': r['material'], 'material_nombre': NOMBRE.get(r['material']),
            'contenedor': CONTENEDOR.get(r['material']),
            'vision': ({k: vision[k] for k in ('clase', 'confianza', 'segunda_clase', 'segunda_confianza',
                                                'nivel_confianza', 'probabilidades', 'tiempo_ms')} if hay_imagen else None),
            'componentes': componentes, 'traza': traza, 'memoria': memoria,
        }

    # ------------------------------------------------------------ deliberación con texto solamente
    def _deliberar_texto(self, t, memoria, traza):
        intencion = t['intencion_final']
        mencionados = [m for m, _ in t['materiales']]
        if intencion in MATERIALES:
            if len(mencionados) == 2 and intencion in mencionados:
                otro = next(m for m in mencionados if m != intencion)
                traza.append(_paso('deliberativa', 'La consulta nombra dos materiales → responder ambos.'))
                texto = ('Mencionas dos materiales.\n'
                         f'- **{NOMBRE[intencion].capitalize()}:** {primera_frase(RESPUESTAS[intencion])}\n'
                         f'- **{NOMBRE[otro].capitalize()}:** {primera_frase(RESPUESTAS[otro])}')
                return _resultado(texto, 'responder', intencion)
            traza.append(_paso('deliberativa', f'Consulta sobre {NOMBRE[intencion]} → responder con la base de conocimiento.'))
            return _resultado(RESPUESTAS[intencion], 'responder', intencion)
        if intencion == 'acopio':
            material = t['material'] or memoria['ultimo_material']
            if material:
                origen = 'tu mensaje' if t['material'] else 'lo que veníamos platicando'
                traza.append(_paso('deliberativa', f'Pregunta dónde llevar y el material ({NOMBRE[material]}) viene de {origen} '
                                                   '→ respuesta específica.'))
                return _resultado(f'Sobre {NOMBRE[material]} (por {origen}): {DONDE_LLEVAR[material]}', 'responder', material)
        if intencion == 'desconocida':
            if memoria['ultimo_material'] and _es_seguimiento(t):
                material = memoria['ultimo_material']
                traza.append(_paso('deliberativa', 'La consulta parece continuar el tema anterior → usar la memoria.'))
                return _resultado(f'Si te refieres a {NOMBRE[material]}, de lo que veníamos platicando: {RESPUESTAS[material]}',
                                  'responder', material)
            traza.append(_paso('deliberativa', 'Ni el clasificador ni las palabras clave reconocen la consulta → no adivinar.'))
            return _resultado(RESPUESTAS['desconocida'], 'rechazar')
        traza.append(_paso('deliberativa', f'Intención «{intencion}» → responder con la base de conocimiento.'))
        return _resultado(RESPUESTAS[intencion], 'responder')

    # ------------------------------------------------------------ deliberación con imagen (y texto opcional)
    def _deliberar_imagen(self, t, v, traza):
        mt = t['material'] if t else None                     # material que nombra el texto (si lo hay)
        clase, conf, nivel = v['clase'], v['confianza'], v['nivel_confianza']
        segunda, conf2 = v['segunda_clase'], v['segunda_confianza']
        m_img, m_img2 = v['material'], v['segundo_material']
        opciones = f'{clase} {conf:.0%}, {segunda} {conf2:.0%}'

        if mt in MATERIALES_SOLO_TEXTO:
            traza.append(_paso('deliberativa', f'El texto habla de {NOMBRE[mt]}, que el clasificador visual no reconoce '
                                               '→ priorizar el texto.'))
            return _resultado(f'Tu mensaje habla de {NOMBRE[mt]}, un tipo de residuo que mi clasificador de imágenes todavía '
                              f'no reconoce (la foto le parece {clase}, {conf:.0%}). Me guío por tu mensaje: {RESPUESTAS[mt]}',
                              'responder', mt)
        if nivel == 'alta':
            texto = (f'La foto parece **{clase}** (confianza {conf:.0%}). Va en {CONTENEDOR_DETALLE[m_img]}. '
                     f"{v['consejo']}")
            if mt and mt != m_img:
                traza.append(_paso('deliberativa', f'Imagen con confianza alta, pero el texto menciona {NOMBRE[mt]} '
                                                   '→ responder según la imagen y señalar la discrepancia.'))
                texto += (f' Nota: en tu mensaje mencionas {NOMBRE[mt]}, pero la foto no lo parece. Si el objeto sí es de '
                          f'{NOMBRE[mt]}: {primera_frase(RESPUESTAS[mt])}')
            elif mt:
                traza.append(_paso('deliberativa', 'El texto y la imagen coinciden con confianza alta → responder.'))
                texto += ' Coincide con lo que dices en tu mensaje.'
            else:
                traza.append(_paso('deliberativa', 'Imagen con confianza alta → responder material, contenedor y consejo.'))
            return self._con_acopio(_resultado(texto, 'responder', m_img), t)
        if mt and (nivel == 'baja' or mt in (m_img, m_img2)):
            traza.append(_paso('deliberativa', f'Imagen con confianza {nivel} y el texto menciona {NOMBRE[mt]} '
                                               '→ el texto decide.'))
            return self._con_acopio(_resultado(
                f'La foto no es concluyente para mí ({opciones}), así que me guío por tu mensaje, que menciona '
                f'{NOMBRE[mt]}: {RESPUESTAS[mt]}', 'responder', mt), t)
        if nivel == 'media':
            traza.append(_paso('deliberativa', 'Imagen con confianza media → responder con cautela y pedir confirmación.'))
            return self._con_acopio(_resultado(
                f'Probablemente es **{clase}** (confianza {conf:.0%}), aunque también podría ser {segunda} ({conf2:.0%}). '
                f"Si es {clase}, va en {CONTENEDOR_DETALLE[m_img]}. {v['consejo']} Si puedes, confírmame el material o "
                'envía otra foto con mejor luz.', 'responder_con_cautela', m_img), t)
        traza.append(_paso('deliberativa', 'Imagen con confianza baja y sin material en el texto → pedir aclaración en vez de adivinar.'))
        return _resultado(f'No estoy seguro: podría ser {clase} ({conf:.0%}) o {segunda} ({conf2:.0%}). ¿Puedes enviar otra '
                          'foto con mejor luz y el objeto completo, o decirme de qué material es?', 'pedir_aclaracion')

    @staticmethod
    def _con_acopio(resultado, t):
        """Si además se preguntó dónde llevarlo, agrega la indicación del material decidido."""
        if t and t['intencion_final'] == 'acopio' and resultado['material']:
            resultado['respuesta'] += ' ' + DONDE_LLEVAR[resultado['material']]
        return resultado


def fusionar_intencion(intencion, puntaje, materiales, corte=CORTE_CONFLICTO):
    """Regla de fusión entre el clasificador de intenciones y el detector de palabras clave.

    `intencion` es la salida del clasificador ya filtrada por el umbral («desconocida» si no lo alcanza).
    Devuelve (intención final, fuente de la decisión).
    """
    m1 = materiales[0][0] if materiales else None
    if intencion in MATERIALES:
        if m1 and m1 != intencion and puntaje < corte:
            return m1, 'palabras clave'                       # conflicto con poca confianza del SVM
        if m1 == intencion:
            return intencion, 'clasificador y palabras clave'
    elif intencion == 'desconocida' and m1:
        return m1, 'palabras clave'                           # rescate: el SVM duda pero el texto nombra un material
    return intencion, 'clasificador'


def _paso(capa, detalle):
    return {'capa': capa, 'detalle': detalle}


def _resultado(respuesta, accion, material=None):
    return {'respuesta': respuesta, 'accion': accion, 'material': material}


def _es_seguimiento(t):
    """«¿Y eso dónde va?», «¿dónde lo tiro?»: consultas cortas que dependen del turno anterior."""
    tokens = tokenizar(t.get('texto_original', '')) if t.get('texto_original') else []
    return bool(tokens) and len(tokens) <= 7 and (tokens[0] == 'y' or
                                                  (_PRONOMBRES & set(tokens) and _VERBOS_SEGUIMIENTO & set(tokens)))

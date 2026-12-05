# Guion del video de demostración (5 a 10 minutos)

| Min | Qué mostrar | Qué decir |
|---|---|---|
| 0:00 | Portada del informe o la app abierta en su **URL pública** | Nombre, materia y problema: separar residuos en casa sin una guía a la mano. |
| 0:40 | Diagrama de arquitectura (pestaña «Cómo funciona») | Tres capas: interfaz Streamlit, API REST Flask y paquete de IA con chatbot, visión y agente. |
| 1:30 | Pestaña **Asistente**: «¿Dónde tiro las pilas?» | Chatbot de PLN: intención, respuesta y advertencia de seguridad (regla R4). Abrir «¿Cómo lo decidió el agente?». |
| 2:30 | «Tengo unas botellas de vidrio» y luego «¿Y eso a dónde lo llevo?» | Memoria de la conversación en la capa deliberativa. |
| 3:10 | «¿Quién ganó el partido de ayer?» | El asistente rechaza lo que está fuera de tema en vez de inventar. |
| 3:40 | Foto de ejemplo «Caja de cartón» | Clasificador visual ResNet50: clase, confianza alta y contenedor. |
| 4:30 | Foto «dudosa (lata)» con el texto «Es una botella de plástico» | Confianza baja: el agente fusiona texto e imagen y explica por qué decide con el texto. |
| 5:20 | Pestaña **Clasificar una foto** con una foto propia (cámara o archivo) | Probabilidades por clase y niveles de confianza. |
| 6:00 | Subir un archivo que no es imagen | Manejo de errores: mensaje claro y la app sigue funcionando. |
| 6:30 | Terminal: `python api.py`, `cloudflared tunnel --url http://127.0.0.1:5000` y `curl https://….trycloudflare.com/health` | API REST y su URL pública con Cloudflare Tunnel. Ejecutar `python pruebas/probar_api.py <URL>`. |
| 7:40 | Pestaña **Monitoreo** | Solicitudes, errores, latencias e intenciones detectadas. |
| 8:20 | Pestaña **Uso responsable** y tabla de métricas | Resultados (chatbot 0.861 / visión 0.887), límites, ética y mejoras futuras. |
| 9:00 | Repositorio en GitHub y panel de Streamlit Community Cloud | Cierre: enlaces del repositorio y de la aplicación. |

Antes de grabar: abre la app una vez y envía una foto para que el modelo ya esté cargado.

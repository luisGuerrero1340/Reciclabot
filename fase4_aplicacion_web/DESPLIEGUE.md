# Guía de despliegue de ReciclaBot

El despliegue usa las tres herramientas que pide el proyecto:

| Herramienta | Para qué se usa |
|---|---|
| **GitHub** | Aloja el código, los datos y el modelo. Es la fuente desde la que se despliega. |
| **Streamlit Community Cloud** | Ejecuta la aplicación web y le da una **URL pública** permanente (`https://….streamlit.app`). |
| **Cloudflare Tunnel** | Publica por HTTPS un servicio que corre en tu computadora (la API REST o la app completa), sin abrir puertos. |

![Despliegue](docs/despliegue.png)

## 0. Probar en local

```bat
cd fase4_aplicacion_web
pip install -r requirements.txt

scripts\iniciar_api.bat        :: API REST en http://127.0.0.1:5000
scripts\iniciar_app.bat        :: aplicación web en http://localhost:8501 (en otra terminal)
python pruebas\probar_api.py http://127.0.0.1:5000
```

Si no inicias la API, la aplicación levanta una API integrada en el mismo proceso y la consume igual por HTTP.

## 1. GitHub

Desde la carpeta `ReciclaBot/` (el repositorio):

```bat
git add .
git commit -m "Fase 4: aplicación web, API REST, agente y despliegue"
git push origin main
```

No se suben `logs/` ni `.streamlit/secrets.toml` (están en `.gitignore`).

## 2. Streamlit Community Cloud (URL pública de la aplicación)

1. Entra a <https://share.streamlit.io> e inicia sesión con tu cuenta de GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Llena el formulario:
   - **Repository:** `luisGuerrero1340/Reciclabot`
   - **Branch:** `main`
   - **Main file path:** `fase4_aplicacion_web/app.py`
   - **App URL:** elige un nombre, por ejemplo `reciclabot`.
4. En **Advanced settings** elige **Python 3.12**. El campo *Secrets* puede quedar vacío.
5. **Deploy**. La primera vez tarda varios minutos porque instala TensorFlow. Streamlit usa
   `fase4_aplicacion_web/requirements.txt` y el tema de `.streamlit/config.toml` (raíz del repositorio).
6. Cuando termine, copia la URL pública y pruébala:

```bat
python pruebas\prueba_interfaz.py https://TU-APP.streamlit.app
```

Cada `git push` a `main` vuelve a desplegar la aplicación automáticamente.

**Modo de trabajo en la nube.** Sin secretos, la app usa su **API integrada**: Flask corre en el mismo contenedor y la
interfaz la consume por HTTP en `127.0.0.1`. La primera foto tarda más porque se descarga y carga ResNet50.

**Si la app se queda sin memoria** (el plan gratuito tiene recursos limitados y TensorFlow ocupa buena parte), usa la
opción del paso 3: la inferencia corre en tu computadora y la nube sólo sirve la interfaz.

## 3. Cloudflare Tunnel (URL pública de la API)

Instala `cloudflared` una vez:

```bat
winget install --id Cloudflare.cloudflared
```

Con la API corriendo (`scripts\iniciar_api.bat`), abre otra terminal:

```bat
scripts\iniciar_tunel.bat
:: equivale a: cloudflared tunnel --url http://127.0.0.1:5000
```

En la consola aparece una dirección como `https://palabras-al-azar.trycloudflare.com`. Esa es la **URL pública de la
API**. Pruébala desde cualquier lugar:

```bat
curl https://palabras-al-azar.trycloudflare.com/health
python pruebas\probar_api.py https://palabras-al-azar.trycloudflare.com
```

### Conectar la app de Streamlit Cloud con la API del túnel

En Streamlit Community Cloud: **⋮ → Settings → Secrets** y agrega:

```toml
RECICLABOT_API_URL = "https://palabras-al-azar.trycloudflare.com"
```

Guarda y reinicia la app (**Reboot**). En la barra lateral debe decir «Servicio de inferencia activo · API externa».
Si el túnel se apaga, la app lo detecta y vuelve sola a la API integrada.

### Alternativa: publicar toda la aplicación con el túnel

```bat
scripts\iniciar_app.bat
scripts\iniciar_tunel.bat 8501
```

La URL `trycloudflare.com` que aparece abre la aplicación completa que corre en tu computadora (útil para la demostración).

### A tener en cuenta

- La URL de un túnel rápido **cambia cada vez** que se ejecuta `cloudflared` y sólo funciona mientras la terminal
  esté abierta. Para una URL fija se necesita una cuenta de Cloudflare y un dominio (túnel con nombre).
- Mientras el túnel está abierto, **cualquiera con la URL puede usar la API**. La API sólo escucha en `127.0.0.1`,
  valida todas las entradas, limita el tamaño de los archivos y no guarda textos ni imágenes; aun así, cierra el túnel
  (`Ctrl+C`) cuando termines la demostración.

## 4. Variables de configuración

| Variable | Valor por omisión | Uso |
|---|---|---|
| `RECICLABOT_API_URL` | *(vacía)* | URL de una API externa (local o del túnel). Variable de entorno o secreto de Streamlit. |
| `RECICLABOT_MODO` | *(vacía)* | `directo` hace que la interfaz llame a los servicios sin HTTP (diagnóstico). |
| `RECICLABOT_PUERTO_API` | `5000` | Puerto de `api.py`. |
| `RECICLABOT_UMBRAL_TEXTO` | `-0.10` | Puntaje mínimo de la SVM para aceptar una intención. |
| `RECICLABOT_TIMEOUT` | `30` | Segundos que la interfaz espera a la API. |
| `RECICLABOT_LOGS` | `logs/` | Carpeta del registro del servicio. |

## 5. Evidencias que hay que capturar para la entrega

- [ ] Repositorio en GitHub con la carpeta `fase4_aplicacion_web/`.
- [ ] Pantalla de Streamlit Community Cloud con la app desplegada (panel *Manage app*).
- [ ] La aplicación abierta en su URL pública (`https://….streamlit.app`), de preferencia también desde el celular.
- [ ] Terminal de `cloudflared` mostrando la URL `trycloudflare.com`.
- [ ] `curl https://….trycloudflare.com/health` o `probar_api.py` contra la URL del túnel.
- [ ] Barra lateral de la app en la nube con «API externa» (app en la nube consumiendo la API del túnel).

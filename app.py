import os
import shutil
import sqlite3
import json
import asyncio
import httpx
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Optional
import traceback
import mimetypes
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import funciones
import chatbot as asistente
import generacion_aumentada

import herramientas

# Cargar variables de entorno
load_dotenv()

print("="*60, flush=True)
print("[INICIO] APP.PY CARGADO - Si ves esto, el codigo esta actualizado", flush=True)
print("="*60, flush=True)

# Crear archivo de log para debugging
import logging
from logging.handlers import RotatingFileHandler

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        RotatingFileHandler('debug_mide.log', maxBytes=10*1024*1024, backupCount=3),
        logging.StreamHandler()
    ]
)

# Evitar ruido de recarga automática en desarrollo
logging.getLogger("watchfiles").setLevel(logging.WARNING)
logging.getLogger("watchfiles.main").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)
logger.info("[OK] Logger inicializado correctamente")

# Inicializar base de datos SQLite para logs
LOG_DB_PATH = os.getenv('LOG_DB_PATH', 'logs.db')

def init_log_db():
    conn = sqlite3.connect(LOG_DB_PATH)
    conn.execute('''CREATE TABLE IF NOT EXISTS chat_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fecha TEXT,
        sesion TEXT,
        ambiente TEXT,
        modelo TEXT,
        contexto TEXT,
        pregunta TEXT,
        historial TEXT,
        respuesta TEXT,
        ms INTEGER,
        error TEXT
    )''')
    conn.commit()
    conn.close()

init_log_db()

app = FastAPI(
    title="Chatbot - Mide",
    description="Operaciones generales de chatbot incluídas la creación de contextos, carga de documentos e interacción con chatbot.",
    version="0.0.0"
)

# Configurar CORS en base a variable de entorno (lista separada por comas)
allowed_origins_env = os.getenv('CORS_ALLOWED_ORIGINS', '*')
allowed_origins = [origin.strip() for origin in allowed_origins_env.split(',') if origin.strip()]
if not allowed_origins:
    allowed_origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


def _cors_headers_para(request: Request) -> dict:
    """Header Access-Control-Allow-Origin apropiado para esta petición.

    Necesario porque las respuestas de error 500 NO controladas las genera el
    ServerErrorMiddleware, que está POR FUERA del CORSMiddleware. Sin esto, el
    navegador reporta un (confuso) error de CORS en lugar del error real del
    backend. Aquí lo añadimos a mano replicando la lógica de allow_origins.
    """
    origin = request.headers.get("origin")
    if allowed_origins == ["*"]:
        return {"Access-Control-Allow-Origin": "*"}
    if origin and origin in allowed_origins:
        return {"Access-Control-Allow-Origin": origin}
    return {}


@app.exception_handler(Exception)
async def excepcion_no_controlada(request: Request, exc: Exception):
    """Red de seguridad: convierte cualquier excepción no controlada en un 500
    con cuerpo JSON y, sobre todo, CON header CORS — para que el frontend reciba
    el error de verdad en vez de un opaco bloqueo de CORS."""
    logger.error("Excepcion no controlada en %s %s: %s", request.method, request.url.path, exc)
    logger.error(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={"detail": f"Error interno del servidor: {exc}"},
        headers=_cors_headers_para(request),
    )

# Definir la carpeta temporal para los archivos y la carpeta de la base de datos vectorial
TEMP_FOLDER = os.getenv('TEMP_FOLDER', './_temp')
DB_FOLDER = os.getenv('VECTOR_DB_FOLDER', './vector_db')
# Carpeta donde se conserva una copia del documento ORIGINAL subido, para poder
# visualizarlo después desde el admin (Chroma solo guarda los chunks, no el archivo).
DOCS_FOLDER = os.getenv('DOCS_FOLDER', './documentos')
Path(TEMP_FOLDER).mkdir(parents=True, exist_ok=True)
Path(DB_FOLDER).mkdir(parents=True, exist_ok=True)
Path(DOCS_FOLDER).mkdir(parents=True, exist_ok=True)


def _ruta_documento_original(contexto: str, filename: str) -> str:
    """Ruta segura del original conservado: DOCS_FOLDER/<contexto>/<archivo>.
    Sanitiza contexto y filename a su basename para evitar path traversal (../)."""
    safe_contexto = os.path.basename((contexto or "").strip())
    safe_filename = os.path.basename((filename or "").strip())
    return os.path.join(DOCS_FOLDER, safe_contexto, safe_filename)

class ChatRequest(BaseModel):
    contexto: str = None 
    modelo_llm: str
    pregunta: str
    historial: list = []

class DeleteRequest(BaseModel):
    """
    Modelo Pydantic para el cuerpo de la solicitud DELETE, 
    asegurando que se envíe el 'filename'.
    """
    contexto: str = None 
    filename: str

class LogRequest(BaseModel):
    fecha: str
    sesion: str
    ambiente: str
    modelo: str
    contexto: str
    pregunta: str
    historial: str
    respuesta: str
    ms: int
    error: Optional[str] = None

class LightbotConfig(BaseModel):
    contexto: str
    modelo: str
    historial: int
    # Nombre que muestra el widget en su encabezado y primer mensaje del chat. Opcionales:
    # si no vienen, el widget usa sus textos por defecto.
    nombre: Optional[str] = None
    mensaje_inicial: Optional[str] = None

class ContextlightConfig(BaseModel):
    contexto: str

LIGHTBOT_CONFIG_FILE = Path("config_lightbot.json")
CONTEXTLIGHT_CONFIG_FILE = Path("config_contextlight.json")

@app.get("/listarContextos",
         tags=["Contextos"])
def listar_contextos():
    """
    Endpoint para listar todos los contextos del Chatbot.
    """
    try:
        resultado = funciones.listar_contextos_con_conteo()
        return {"Contextos existentes para este chatbot": resultado} 
    except Exception as e:
        return {"error": f"Error al listar las colecciones: {e}"}
    
@app.post("/crearContexto",
          tags=["Contextos"])
async def crear_contexto(nombre_contexto: str, embedding_model: str, chunk_size: Optional[int] = None):
    """
    Endpoint para crear un nueva contexto vacío para el Chatbot.
    Si no se especifica chunk_size, se calcula automáticamente como el 80% del máximo
    permitido por el modelo (context_window_tokens × 3 × 0.8).
    """
    try:
        # 1. Obtener información del modelo desde Ollama (o definir defaults para OpenAI)
        context_window = 4096  # Default conservador
        
        if not herramientas.es_modelo_openai(embedding_model):
            OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')
            async with httpx.AsyncClient() as client:
                try:
                    response = await client.post(f"{OLLAMA_URL}/api/show", json={"name": embedding_model}, timeout=5)
                    if response.status_code == 404:
                        raise HTTPException(
                            status_code=400,
                            detail=f"El modelo de embedding '{embedding_model}' no está disponible en Ollama. Descárgalo con: ollama pull {embedding_model}"
                        )
                    if response.status_code != 200:
                        raise HTTPException(
                            status_code=502,
                            detail=f"Ollama respondió con error {response.status_code} al verificar el modelo '{embedding_model}'."
                        )
                    data = response.json()
                    info = data.get("model_info", {})
                    # Intentar obtener el context_length de la arquitectura del modelo
                    arch = info.get("general.architecture", "")
                    context_window = info.get(f"{arch}.context_length") or info.get("adapter.context_length") or 4096
                except HTTPException:
                    raise
                except httpx.RequestError:
                    raise HTTPException(
                        status_code=503,
                        detail=f"No se pudo conectar a Ollama para verificar el modelo '{embedding_model}'. ¿Está corriendo Ollama?"
                    )
        else:
            # Modelos de OpenAI suelen tener límites conocidos
            if "text-embedding-3" in embedding_model:
                context_window = 8191
            else:
                context_window = 8191

        # 2. Calcular límites en caracteres (1 token ≈ 3 caracteres, factor conservador)
        CHUNK_SIZE_MIN = 100
        CHUNK_SIZE_MAX = int(context_window * 3)
        CHUNK_SIZE_SUGERIDO = int(CHUNK_SIZE_MAX * 0.8)

        # Si no se especificó chunk_size, usar el sugerido automáticamente
        if chunk_size is None:
            chunk_size = CHUNK_SIZE_SUGERIDO

        if chunk_size < CHUNK_SIZE_MIN:
            raise HTTPException(
                status_code=400,
                detail=f"El tamaño del chunk ({chunk_size}) es demasiado pequeño. Mínimo permitido: {CHUNK_SIZE_MIN} caracteres."
            )

        if chunk_size > CHUNK_SIZE_MAX:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"El tamaño del chunk ({chunk_size}) excede el máximo recomendado para el modelo '{embedding_model}': "
                    f"{CHUNK_SIZE_MAX} caracteres (ventana de contexto {context_window} tokens × 3)."
                )
            )

        return funciones.crear_contexto(nombre_contexto, embedding_model, chunk_size)
    except HTTPException:
        raise
    except Exception as e:
        return {"error": f"Error al crear contexto: {e}"}
    

@app.delete("/borrarContexto",
            tags=["Contextos"])
def borrar_contexto(contexto: str):
    """
    Endpoint para borrar una colección de ChromaDB por su nombre.
    """
    try:
        funciones.delete_contexto(contexto)

        # Borrar también la carpeta de originales conservados de ese contexto.
        try:
            carpeta = os.path.join(DOCS_FOLDER, os.path.basename((contexto or "").strip()))
            if os.path.isdir(carpeta):
                shutil.rmtree(carpeta)
        except Exception as e:
            logger.warning("No se pudo eliminar la carpeta de originales de '%s': %s", contexto, e)

        return {"Mensaje": f"Contexto '{contexto}' borrada exitosamente."}
    except Exception as e:
        return {"error": f"Error al borrar contexto: {e}"}

@app.get("/listarDocumentos",
         tags=["Documentos"],
         description="Lista los documentos que se han integrado a un contexto.", 
         summary="Listar Documentos")
def listar_documentos(contexto: str):
    """
    Endpoint para listar los nombres únicos de los documentos (archivos) 
    agregados a una colección (contexto).
    """
    file_names = funciones.listar_documentos(contexto)

    #Momentaneamente voy a debuguear lo que hay aquí: 
    print("Inicializando degub...")
    herramientas.debug_check_file_hash_storage(contexto)
    
    if isinstance(file_names, str):
        return {f"El contexto {contexto} no existe en base."}
    
    if not file_names:
        # Esto sucede si la colección está vacía o si hubo un error.
        return {"Mensaje": f"El contexto {contexto} está vacío.", "files": []}
        
    return {
        "contexto": contexto,
        "documentos": file_names,
        "conteo": len(file_names)
    }

@app.post("/integrarDocumento",
          tags=["Documentos"],
          description="Carga, divide, vectoriza e integra el documento al contexto elegido.",
          summary="Integrar Documento"
          )
async def integrar_documento(contexto: str, documento: UploadFile = File(...)):
    """
    Endpoint para procesar, dividir, vectorizar e integrar documento al contexto elegido.
    """
    if documento.filename == '':
        raise HTTPException(status_code=400, detail="No se ha seleccionado un archivo")

    # Guardar el archivo temporalmente para procesarlo
    file_path = os.path.join(TEMP_FOLDER, documento.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(documento.file, buffer)
    
    logger.info("="*60)
    logger.info(f"[IN] ENDPOINT /integrarDocumento recibido")
    logger.info(f"[*] Contexto: {contexto}")
    logger.info(f"[*] Archivo: {documento.filename}")
    logger.info("="*60)
    
    print("="*60, flush=True)
    print(f"[IN] ENDPOINT /integrarDocumento recibido", flush=True)
    print(f"[*] Contexto: {contexto}", flush=True)
    print(f"[*] Archivo: {documento.filename}", flush=True)
    print("="*60, flush=True)
    
    if funciones.existe_contexto(contexto):
        logger.info(f"[OK] Contexto '{contexto}' existe")
        print(f"[OK] Contexto '{contexto}' existe", flush=True)

        #REVISIÓN DE EXISTENCIA PREVIA DE ESOS VECTORES PARA EVITAR DUPLICIDAD
        # 1. Calcular el hash del archivo subido
        current_hash = herramientas.calculate_file_hash(file_path)
        print(f"[*] Hash calculado: {current_hash}", flush=True)

        # 2. Verificar si el contenido ya fue subido
        if herramientas.is_content_duplicate(contexto, current_hash):
            print(f"[AVISO] El archivo {file_path} ya existe en la coleccion. Saltando.", flush=True)
            return {"mensaje": "Éste documento ya había sido integrado previamente."}

        try:
            print(f"[...] Llamando a generacion_aumentada.embed()...", flush=True)
            resultado = await asyncio.to_thread(generacion_aumentada.embed, file_path, contexto, current_hash)
            print(f"[*] Resultado de embed(): {resultado}", flush=True)
            
            if resultado['success']:
                print("Documento integrado exitosamente..")
                # Conservar una copia del original para poder verlo luego desde el admin.
                # (Se hace aquí, antes del finally que borra el archivo temporal.)
                try:
                    destino = _ruta_documento_original(contexto, documento.filename)
                    os.makedirs(os.path.dirname(destino), exist_ok=True)
                    shutil.copyfile(file_path, destino)
                    print(f"[OK] Original conservado en: {destino}", flush=True)
                except Exception as copia_err:
                    logger.warning("No se pudo conservar copia del original '%s': %s", documento.filename, copia_err)
                return {"mensaje": resultado['message']}
            else:
                print(f"Error al embeber archivo: {resultado['message']}")
                error_detail = f"{resultado['message']}"
                if 'error_details' in resultado:
                    error_detail += f" | Detalles: {resultado['error_details']}"
                raise HTTPException(status_code=500, detail=error_detail)
        except HTTPException:
            # Re-lanzar HTTPException sin modificar
            raise
        except Exception as e:
            print(f"Excepción no manejada en integrar_documento: {e}")
            raise HTTPException(status_code=500, detail=f"Error inesperado: {str(e)}")
        finally:
            # Eliminar el archivo temporal
            os.remove(file_path)
    else: 
        return {"mensaje": f"No existe el contexto {contexto} al que quieres integrar el documento."}


@app.delete("/quitarDocumento",
            tags=["Documentos"],
            description="Retira un documento determinado, borrando ese aprendizaje de ese contexto.",
            summary="Desacoplar Documento")
def borrar_documento(data: DeleteRequest):
    """
    Endpoint para eliminar todos los fragmentos (chunks) asociados a 
    un nombre de archivo (filename) de una colección específica.
    """
    try:
        # FastAPI automáticamente valida el JSON y lo convierte a un objeto DeleteRequest
        deleted_count = funciones.borrar_documento(
            contexto=data.contexto, 
            filename=data.filename  # Acceso a los datos con .filename
        )
        
        print("Archivo borrado...")
        # Borrar también la copia del original conservada (si existe).
        try:
            ruta_original = _ruta_documento_original(data.contexto, data.filename)
            if os.path.isfile(ruta_original):
                os.remove(ruta_original)
                print(f"[OK] Original eliminado: {ruta_original}", flush=True)
        except Exception as e:
            logger.warning("No se pudo eliminar el original de '%s': %s", data.filename, e)
        return {"Mensaje": f"Archivo {data.filename} borrado correctamente del contexto: {data.contexto}."}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno al eliminar documentos: {e}")


@app.get("/verDocumento",
         tags=["Documentos"],
         description="Devuelve el archivo ORIGINAL subido (inline) para visualizarlo en el navegador.",
         summary="Ver Documento")
def ver_documento(contexto: str, filename: str):
    """Sirve el documento original conservado para un contexto/archivo dados."""
    ruta = _ruta_documento_original(contexto, filename)

    # Defensa en profundidad contra path traversal.
    if not os.path.realpath(ruta).startswith(os.path.realpath(DOCS_FOLDER)):
        raise HTTPException(status_code=400, detail="Ruta de documento inválida.")

    if not os.path.isfile(ruta):
        raise HTTPException(
            status_code=404,
            detail=(
                f"No se encontró el original de '{filename}'. Es posible que se haya "
                f"subido antes de activar esta función; vuelve a subirlo para poder verlo."
            ),
        )

    media_type = mimetypes.guess_type(ruta)[0] or "application/octet-stream"
    return FileResponse(
        ruta,
        media_type=media_type,
        filename=os.path.basename(filename),
        content_disposition_type="inline",  # que el navegador lo muestre, no lo descargue
    )

@app.post("/chatbot",
          tags=["Chatbot"])
def chatbot(data: ChatRequest):

    print(f"Modelo LLM: {data.modelo_llm}")
    print(f"Contexto: {data.contexto}")
    print(f"Query: {data.pregunta}")
    print(f"Historial: {data.historial}")

    try:
        response = asistente.chat(data.pregunta, data.historial, data.contexto, data.modelo_llm)
    except Exception as e:
        # Causa típica: el modelo configurado es de OpenAI (gpt-*) y el server no
        # tiene salida a internet / la API key falla, así que llm.invoke() truena.
        # Lo convertimos en un 502 claro (con CORS) en vez de un 500 opaco.
        logger.exception("Error al invocar el modelo en /chatbot")
        raise HTTPException(
            status_code=502,
            detail=(
                f"El modelo de lenguaje '{data.modelo_llm}' no respondió. "
                f"Si es un modelo OpenAI (gpt-*), verifica que el servidor tenga "
                f"salida a internet y una API key válida; o usa un modelo local de "
                f"Ollama. Detalle técnico: {e}"
            ),
        )

    print("Respuesta: ", response)
    if response:
        return {"Mensaje": response}
    else:
        raise HTTPException(status_code=500, detail="Algo salió mal con la consulta.")

@app.post("/registrarLog",
          tags=["Logs"],
          description="Registra un log de conversación en la base de datos SQLite.",
          summary="Registrar Log")
def registrar_log(data: LogRequest):
    try:
        conn = sqlite3.connect(LOG_DB_PATH)
        conn.execute(
            '''INSERT INTO chat_logs (fecha, sesion, ambiente, modelo, contexto, pregunta, historial, respuesta, ms, error)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (data.fecha, data.sesion, data.ambiente, data.modelo, data.contexto,
             data.pregunta, data.historial, data.respuesta, data.ms, data.error)
        )
        conn.commit()
        conn.close()
        print(f"[OK] Log registrado para sesion: {data.sesion}")
        return {"Mensaje": "Log registrado correctamente."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al registrar log: {e}")

@app.get("/listarModelos",
         tags=["Modelos"],
         description="Consulta Ollama y retorna la lista de modelos descargados localmente.",
         summary="Listar Modelos")
async def listar_modelos():
    OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{OLLAMA_URL}/api/tags", timeout=10)
            response.raise_for_status()
            modelos = [m['name'] for m in response.json().get('models', [])]
            return {"modelos": modelos}
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"No se pudo conectar a Ollama: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al consultar Ollama: {e}")

@app.get("/infoModelo/{modelo:path}",
         tags=["Modelos"],
         description="Retorna los detalles de un modelo de Ollama (arquitectura, parámetros, etc.).",
         summary="Info de Modelo")
async def info_modelo(modelo: str):
    OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(f"{OLLAMA_URL}/api/show", json={"name": modelo}, timeout=10)
            if response.status_code == 404:
                raise HTTPException(status_code=404, detail=f"Modelo '{modelo}' no encontrado en Ollama.")
            response.raise_for_status()
            data = response.json()
            info = data.get("model_info", {})

            arquitectura = info.get("general.architecture", "desconocida")
            raw_context = info.get(f"{arquitectura}.context_length") or info.get("adapter.context_length")

            context_window_tokens = None
            if isinstance(raw_context, (int, float)):
                context_window_tokens = int(raw_context)
            elif isinstance(raw_context, str):
                try:
                    context_window_tokens = int(raw_context)
                except ValueError:
                    context_window_tokens = None

            chunk_size_max = int(context_window_tokens * 3) if context_window_tokens else None
            chunk_size_sugerido = int(chunk_size_max * 0.8) if chunk_size_max else None

            return {
                "modelo": modelo,
                "arquitectura":  arquitectura,
                "parametros":    info.get("general.parameter_count", "desconocido"),
                "contexto_max":  raw_context or "desconocido",
                "chunk_size_max": chunk_size_max or "desconocido",
                "chunk_size_sugerido": chunk_size_sugerido or "desconocido",
                "tipo":          "embedding" if "embed" in modelo.lower() else "llm",
            }
    except HTTPException:
        raise
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"No se pudo conectar a Ollama: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al consultar info del modelo: {e}")

@app.get("/configLightbot",
         tags=["Configuración"],
         description="Obtiene la configuración guardada del Lightbot para este ambiente.",
         summary="Obtener config Lightbot")
def get_lightbot_config():
    if not LIGHTBOT_CONFIG_FILE.exists():
        raise HTTPException(status_code=404, detail="No hay configuración guardada para Lightbot.")
    try:
        return json.loads(LIGHTBOT_CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al leer configuración: {e}")

@app.post("/configLightbot",
          tags=["Configuración"],
          description="Guarda la configuración del Lightbot para este ambiente.",
          summary="Guardar config Lightbot")
def set_lightbot_config(cfg: LightbotConfig):
    try:
        LIGHTBOT_CONFIG_FILE.write_text(json.dumps(cfg.dict(), ensure_ascii=False), encoding="utf-8")
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al guardar configuración: {e}")

@app.get("/configContextlight",
         tags=["Configuración"],
         description="Obtiene la configuración guardada del Contextlight para este ambiente.",
         summary="Obtener config Contextlight")
def get_contextlight_config():
    if not CONTEXTLIGHT_CONFIG_FILE.exists():
        raise HTTPException(status_code=404, detail="No hay configuración guardada para Contextlight.")
    try:
        return json.loads(CONTEXTLIGHT_CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al leer configuración: {e}")

@app.post("/configContextlight",
          tags=["Configuración"],
          description="Guarda la configuración del Contextlight para este ambiente.",
          summary="Guardar config Contextlight")
def set_contextlight_config(cfg: ContextlightConfig):
    try:
        CONTEXTLIGHT_CONFIG_FILE.write_text(json.dumps(cfg.dict(), ensure_ascii=False), encoding="utf-8")
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al guardar configuración: {e}")

@app.get("/health",
         tags=["Utilidad"],
         description="Verifica que el servidor esté en línea.",
         summary="Health Check")
def health():
    return {"status": "ok", "mensaje": "Servidor en línea"}

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
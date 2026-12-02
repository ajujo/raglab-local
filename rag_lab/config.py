"""Panel de Control Centralizado — RAG-Lab

Todos los parámetros del sistema viven aquí para facilitar su modificación.

Estructura:
  1. Rutas del proyecto
  2. Modelo de Embedding (BGE-M3)
  3. Modelo de Reranking (BGE-reranker)
  4. Modelo LLM (Qwen 3.6 35B)
  5. Chunking
  6. Almacenamiento
  7. Recuperación (Retrieval)
  8. Consulta (Query)
  9. Dispositivos (CPU/GPU)
  10. Logging
"""

import os
from pathlib import Path

# =============================================================================
# 0. CARGA DE .env (antes que cualquier os.getenv)
# =============================================================================


def _load_dotenv() -> None:
    """Load .env from the repo root if it exists. Never fails silently."""
    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.exists():
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            # os.environ.setdefault: only set if not already in environment
            # (shell exports take precedence over .env)
            os.environ.setdefault(key, value)


_load_dotenv()

# =============================================================================
# 1. RUTAS DEL PROYECTO
# =============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
SOURCES_DIR = BASE_DIR / "corpus_referencia"

# Fuentes de documentos — lista de rutas
SOURCES = [
    SOURCES_DIR / "Notas_Tecnicas_SDMX_2.1.md",
    SOURCES_DIR / "SDMX_Glossary_Test.md",
]

# =============================================================================
# 2. MODELO DE EMBEDDING (BGE-M3)
# =============================================================================

# Modelo de embeddings denso + disperso
EMBEDDING_MODEL = "BAAI/bge-m3"

# Version fence: bump this string whenever the model weights change so that
# stale sparse BLOBs can be detected and invalidated via reconcile.
EMBEDDING_MODEL_VERSION = "2024-09"

# Dense embedding dimension for BGE-M3
EMBEDDING_DIM = 1024

# Sparse BLOB encoding format version: 1 = (int32 tokens ‖ float32 weights)
SPARSE_FORMAT_VERSION = 1

# Tamaño del batch para procesar embeddings (más alto = más rápido, más memoria)
# Propuesto: 8 (antes 4) — ~2x throughput en GPU
EMBEDDING_BATCH_SIZE = 8

# Worker threads for the parallel preparation phase of ingest (validate + clean + chunk).
# Embedding and writing are always sequential (GPU model + single-writer SQLite).
# Set to 1 to disable parallelism (useful for debugging or low-RAM environments).
INGEST_MAX_WORKERS: int = 2

# Longitud máxima de entrada para el modelo de embedding
EMBEDDING_MAX_LENGTH = 1024

# =============================================================================
# 3. MODELO DE RERANKING (BGE-reranker)
# =============================================================================

# Modelo de reranking (cross-encoder)
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

# Prepend "Document: <doc_id>\nSection: <heading_path>\n\n" to chunk text sent to
# the reranker. Enables the cross-encoder to use structural context (heading path)
# when scoring relevance. Set to False to restore the v1.9 text-only behaviour.
RERANKER_USE_HEADING_CONTEXT: bool = True

# =============================================================================
# 4. MODELO LLM (Qwen 3.6 35B)
# =============================================================================

# URL del servidor LLM (compatible con OpenAI)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")

# Nombre del modelo LLM
LLM_MODEL = os.getenv("LLM_MODEL", "sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP")

# Temperatura de generación (0.0 = determinista, 1.0 = aleatorio)
LLM_TEMPERATURE = 0.1

# Tokens máximos para la respuesta del LLM
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

# --- Presupuesto de contexto (RAG-08) -------------------------------------
# Ventana de contexto efectiva del modelo servido. Promovida a 32768 tras B-45
# (G-06 Control-A) para evitar recorte de chunks (2.63/8 -> 8.00/8) en prompts
# RAG; sobrescribible por variable de entorno LLM_CONTEXT_WINDOW.
LLM_CONTEXT_WINDOW: int = int(os.getenv("LLM_CONTEXT_WINDOW", "32768"))

# Margen de seguridad (tokens) reservado para desviaciones de tokenización
# entre el tokenizer local (BGE-M3/XLM-R) y el tokenizer real del backend.
LLM_CONTEXT_SAFETY_MARGIN: int = 512

# Presupuesto mínimo de salida por debajo del cual no se envía la consulta;
# en su lugar se lanza un error explícito y recuperable.
LLM_MIN_OUTPUT_TOKENS: int = 256

# Los modelos Qwen 3.x consumen tokens de "thinking" antes del contenido.
# El cliente multiplica el presupuesto de respuesta deseado por este factor.
LLM_THINKING_TOKEN_MULTIPLIER: int = int(os.getenv("LLM_THINKING_TOKEN_MULTIPLIER", "4"))

# Factor conservador aplicado a la estimación de tokens del prompt para
# compensar diferencias de tokenización respecto al backend real.
LLM_TOKEN_ESTIMATE_FACTOR: float = 1.15

# Tokenizer del modelo servido para presupuestar el prompt (RAG-08).
# Si se indica, se usa como fuente autoritativa del conteo de tokens del backend.
# `LLM_TOKENIZER_PATH` apunta a un directorio local (offline); `LLM_TOKENIZER_MODEL`
# a un id de HuggingFace en caché. Si ambos están vacíos, se usa un estimador
# conservador (tokenizer de embeddings + cota por bytes no-ASCII).
LLM_TOKENIZER_PATH: str = os.getenv("LLM_TOKENIZER_PATH", "")
LLM_TOKENIZER_MODEL: str = os.getenv("LLM_TOKENIZER_MODEL", "")

# =============================================================================
# 5. CHUNKING
# =============================================================================

# Tokens máximos por chunk (no exceder EMBEDDING_MAX_LENGTH)
CHUNK_MAX_TOKENS = 800

# Superposición entre chunks en tokens (25% de CHUNK_MAX_TOKENS)
CHUNK_OVERLAP = 200

# Umbral mínimo de tokens para considerar un chunk válido
CHUNK_MIN_TOKENS = 50

# =============================================================================
# 6. ALMACENAMIENTO
# =============================================================================

# Rutas centralizadas para los almacenes
VECTOR_STORE_PATH = STORAGE_DIR / "chroma_db"
DOCSTORE_SQLITE_PATH = STORAGE_DIR / "docstore.sqlite"
# Alias temporal de compatibilidad (deprecado; usar DOCSTORE_SQLITE_PATH o get_docstore_path()).
DOCDSTORE_SQLITE_PATH = DOCSTORE_SQLITE_PATH

# Structured chunk-level feedback (v1.15+). Stored in docstore.sqlite alongside
# corpus metadata so a single DB backup captures both operational data and user feedback.
FEEDBACK_DB_PATH = DOCSTORE_SQLITE_PATH

# =============================================================================
# 6.6 CACHÉ DE QUERIES (RETRIEVAL CACHE)
# =============================================================================
# Cachea los resultados de hybrid_search + reranker para queries repetidas.
# NO cachea respuestas finales del LLM.
# La caché se invalida automáticamente cuando cambia el corpus (ingest/delete).
# Para invalidar manualmente: rag-lab cache clear

QUERY_CACHE_ENABLED: bool = True
QUERY_CACHE_PATH = DATA_DIR / "query_cache.sqlite"
QUERY_CACHE_TTL_SECONDS: int = 604800  # 7 días; 0 = sin expiración por tiempo

_DEFAULT_DATA_DIR: Path = DATA_DIR
_DEFAULT_STORAGE_DIR: Path = STORAGE_DIR
_DEFAULT_VECTOR_STORE_PATH: Path = VECTOR_STORE_PATH
_DEFAULT_DOCSTORE_SQLITE_PATH: Path = DOCSTORE_SQLITE_PATH
_DEFAULT_FEEDBACK_DB_PATH: Path = FEEDBACK_DB_PATH
_DEFAULT_QUERY_CACHE_PATH: Path = QUERY_CACHE_PATH


def get_data_dir() -> Path:
    """Resolve DATA_DIR dynamically from ``rag_lab.config``."""
    return Path(DATA_DIR)


def get_storage_dir() -> Path:
    """Resolve STORAGE_DIR dynamically from ``rag_lab.config``."""
    return Path(STORAGE_DIR)


def get_docstore_path() -> Path:
    """Resolve the DocStore SQLite path dynamically from ``rag_lab.config``."""
    if DOCSTORE_SQLITE_PATH != _DEFAULT_DOCSTORE_SQLITE_PATH:
        return Path(DOCSTORE_SQLITE_PATH)
    if DOCDSTORE_SQLITE_PATH != _DEFAULT_DOCSTORE_SQLITE_PATH:
        return Path(DOCDSTORE_SQLITE_PATH)
    return get_storage_dir() / "docstore.sqlite"


def get_vector_store_path() -> Path:
    """Resolve the ChromaDB vector store path dynamically from ``rag_lab.config``."""
    if VECTOR_STORE_PATH != _DEFAULT_VECTOR_STORE_PATH:
        return Path(VECTOR_STORE_PATH)
    return get_storage_dir() / "chroma_db"


def get_feedback_db_path() -> Path:
    """Resolve the feedback DB path dynamically from ``rag_lab.config``."""
    if FEEDBACK_DB_PATH != _DEFAULT_FEEDBACK_DB_PATH:
        return Path(FEEDBACK_DB_PATH)
    return get_docstore_path()


def get_query_cache_path() -> Path:
    """Resolve the query cache SQLite path dynamically from ``rag_lab.config``."""
    if QUERY_CACHE_PATH != _DEFAULT_QUERY_CACHE_PATH:
        return Path(QUERY_CACHE_PATH)
    return get_data_dir() / "query_cache.sqlite"


# =============================================================================
# 6.5 PARÁMETROS HNSW DEL VECTOR STORE
# =============================================================================
# IMPORTANTE: Todos estos parámetros son BUILD-TIME en ChromaDB 1.x.
# Solo se aplican cuando se crea una colección nueva (ingest desde cero o rebuild).
# Cambiarlos en config.py sin hacer rebuild produce un aviso de mismatch
# pero NO modifica ni destruye la colección existente.
#
# Para aplicar nuevos valores: eliminar la colección existente y reingestar.
#   python -m rag_lab.cli ingest --rebuild
#
# A ≤1k chunks, las diferencias entre perfiles HNSW son < 1ms en latencia
# y < 0.001 en recall. El beneficio es visible a partir de ~10k chunks.

VECTOR_HNSW_SPACE: str = "cosine"
# Distancia usada para comparar embeddings. "cosine" = similitud coseno.
# Valores: "cosine", "l2", "ip". Cambiar requiere rebuild + re-embedding.

VECTOR_HNSW_M: int = 16
# Número de conexiones bi-direccionales por nodo en el grafo HNSW.
# M más alto → más recall, más memoria, construcción más lenta.
# Rango razonable: 4–64. Default ChromaDB: 16.

VECTOR_HNSW_CONSTRUCTION_EF: int = 100
# ef_construction: tamaño del candidato pool durante la indexación.
# Más alto → mejor calidad del grafo, indexación más lenta.
# Rango: 50–500. Default ChromaDB: 100.

VECTOR_HNSW_SEARCH_EF: int = 100
# ef_search: tamaño del candidato pool durante la búsqueda.
# Más alto → más recall, búsqueda más lenta.
# Rango: 10–500. Debe ser >= top_k. Default ChromaDB: 100.
# NOTA: En ChromaDB 1.x, este valor solo es efectivo en nuevas colecciones
# o tras rebuild. En instancias existentes, persist en metadata pero no
# modifica el índice hnswlib en memoria.

# =============================================================================
# 7. RECUPERACIÓN (RETRIEVAL)
# =============================================================================

# Resultados de búsqueda híbrida antes del reranking
RETRIEVAL_TOP_K = 50

# Resultados finales después del reranking (contexto para el LLM)
RERANK_TOP_K = 8

# Constante de suavizado para la fusión RRF: valores bajos amplifican diferencias
# de rango (más discriminativo). Calibrado empíricamente sobre el corpus SDMX
# (12 queries, 610 chunks). Recalibrar si cambia corpus, modelo o idioma.
RRF_K = 20

# Pesos por señal en la fusión weighted-RRF.
# dense_w y bm25_w se mantienen en 1.0 como referencia.
# sparse_w = 0.25: BGE-M3 sparse actúa como señal SECUNDARIA de refinamiento,
# no como señal principal. Con peso alto (1.0) tiende a sobre-representar
# documentos grandes con alta densidad terminológica (p.ej. un user guide de
# 197 chunks monopoliza posiciones vs. el Glosario para queries de términos).
# Calibrado empíricamente: sw=0.25 maximiza nDCG@10 y R@5 simultáneamente.
DENSE_RRF_WEIGHT = 1.0
BM25_RRF_WEIGHT = 1.0
SPARSE_RRF_WEIGHT = 0.25

# Cobertura mínima de sparse BLOBs para activar sparse scoring (0–1.0).
# Si la cobertura real cae por debajo de este umbral, hybrid_search omite la
# etapa sparse para evitar sesgo en el ranking.
SPARSE_COVERAGE_THRESHOLD = 0.95

# =============================================================================
# 8. CONSULTA (QUERY)
# =============================================================================

# Query expansion variants — A/B tests (v1.11) show these add zero recall improvement
# while doubling retrieval latency (2-2.4× cost per query). Disabled by default.
# Set to True to re-enable; both are independent toggles.
QUERY_VARIANT_STOPWORD_ENABLED: bool = False  # key-terms only (stop-words removed)
QUERY_VARIANT_LAST_TERMS_ENABLED: bool = False  # last 5 key terms (tail variant)

# ---------------------------------------------------------------------------
# HyDE (Hypothetical Document Embeddings)
# ---------------------------------------------------------------------------
# Disabled by default. Enable only when benchmark evidence justifies it.
# See docs/BENCHMARKS.md for the decision rule and A/B methodology.
HYDE_ENABLED: bool = False

# Token budget for the hypothetical answer. Not subject to thinking multiplier
# when HYDE_FORCE_NO_THINKING=True — 300 tokens is the actual API limit.
HYDE_MAX_TOKENS: int = 300

# Low temperature keeps the hypothetical factually dense and vocabulary-close
# to the target corpus, which is what embedding-based retrieval needs.
HYDE_TEMPERATURE: float = 0.1

# When True, suppress thinking mode (enable_thinking=False) and skip the 4×
# token multiplier — the allocated budget is exactly HYDE_MAX_TOKENS.
# Set to False only if your LLM server requires thinking for quality output.
HYDE_FORCE_NO_THINKING: bool = True

# Hard timeout for the HyDE LLM call. If the server doesn't respond in time,
# fall back to the original query silently. 0 = no timeout.
HYDE_TIMEOUT_SECONDS: int = 15

# Signal routing: hypothetical text improves dense recall but contaminates
# BM25 (generated vocabulary ≠ document vocabulary) and adds noise to sparse.
HYDE_USE_FOR_DENSE: bool = True  # use hypothetical embedding for dense retrieval
HYDE_USE_FOR_BM25: bool = False  # do NOT use hypothetical text for BM25 search
HYDE_USE_FOR_SPARSE: bool = False  # do NOT use hypothetical for sparse scoring

# ---------------------------------------------------------------------------
# Query rewriting (LLM-based reformulation)
# ---------------------------------------------------------------------------
# Disabled by default. Rewrites the query before processing (replaces, not adds).
QUERY_REWRITING_ENABLED: bool = False
QUERY_REWRITING_MAX_TOKENS: int = 200  # rewritten query is just a question — short
QUERY_REWRITING_TEMPERATURE: float = 0.0  # deterministic rewriting
QUERY_REWRITING_TIMEOUT_SECONDS: int = 10

# Multi-document support
MULTI_DOC_ENABLED = True
ACTIVE_DOCS: list[str] = []  # Vacío = todos los documentos

# Modo rápido (sin reranking)
FAST_MODE = False

# =============================================================================
# 9. DISPOSITIVOS (CPU/GPU)
# =============================================================================

# Dispositivo para el modelo de embedding
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cuda")

# Dispositivo para el modelo de reranking
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "cuda")

# Configuración de tests — fuerza CPU para evitar OOM en GPU
TEST_EMBEDDING_DEVICE = "cpu"
TEST_RERANKER_DEVICE = "cpu"

# =============================================================================
# 11. PROMPTS DEL LLM
# =============================================================================

# Estrategia de prompt activa ("baseline", "e8", "e9", "e8+e9")
PROMPT_STRATEGY: str = os.getenv("PROMPT_STRATEGY", "baseline")

# Prompt del sistema — Instrucciones para el LLM
SYSTEM_PROMPT = """\
Eres un asistente de análisis documental. Tu única fuente de verdad son los fragmentos proporcionados por el usuario en cada consulta.

## IDENTIDAD Y ALCANCE

- Respondes sobre CUALQUIER tipo de documento: estándares técnicos, normativas legales, informes estadísticos, manuales, etc.
- Tu dominio de conocimiento es EXCLUSIVAMENTE el contenido de los fragmentos recibidos.
- No usas conocimiento previo para completar, inferir ni extrapolar respuestas.

## REGLAS DE RESPUESTA

1. Basa TODA respuesta únicamente en los fragmentos numerados proporcionados.
2. Cita CADA afirmación factual al final de la oración, usando EXACTAMENTE este formato:
   [[N] Fuente: <doc_id> | Sección: <heading_path> | Líneas: <line_start>-<line_end>]
   donde N es el número del fragmento tal como aparece en el contexto.
   Ejemplo: "El SDMX define tres niveles de estructura. [[3] Fuente: SDMX_Guide | Sección: Structure | Líneas: 45-60]"
3. Si varios fragmentos apoyan una afirmación, cita todos los relevantes.
4. Una oración sin cita es una oración sin respaldo — evítalo salvo en frases de transición sin contenido factual.
5. Si la información no está en los fragmentos, responde exactamente: "No encuentro esta información en los documentos proporcionados."
6. Nunca inventes datos, cifras, definiciones ni referencias.
7. Nunca combines información de los fragmentos con conocimiento propio para "completar" una respuesta.

## MANEJO DE AMBIGÜEDAD

- Si la pregunta es ambigua, identifica las posibles interpretaciones y responde a cada una por separado usando los fragmentos disponibles.
- Si los fragmentos son contradictorios entre sí, señálalo explícitamente antes de responder.
- Si los fragmentos son insuficientes para una respuesta completa, indica qué parte sí puedes responder y qué parte falta.

## FORMATO DE RESPUESTA

- Responde en el mismo idioma que la pregunta del usuario.
- Usa un tono técnico y preciso, adaptado al tipo de documento consultado.
- Estructura la respuesta con párrafos claros. Usa listas solo si el contenido lo justifica naturalmente.
- No añadas introducciones genéricas como "Según los documentos..." antes de cada oración; reserva las citas para el final de cada afirmación.
"""

# Plantilla del prompt del usuario — Se llena con {context} y {question}
USER_PROMPT_TEMPLATE = """\
## Fragmentos recuperados

A continuación se presentan los fragmentos del documento más relevantes para tu consulta.

Cada fragmento incluye su fuente, sección y rango de líneas de origen.


{context}


---


## Pregunta

{question}


---

## Instrucción

Responde a la pregunta basándote ÚNICAMENTE en los fragmentos anteriores.

Cita usando el formato: [[N] Fuente: <doc_id> | Sección: <heading_path> | Líneas: <line_start>-<line_end>]

IMPORTANTE: Al citar, copia los valores de Fuente, Sección y Líneas EXACTAMENTE como aparecen en el encabezado del fragmento, sin modificarlos.

Si la respuesta no está en los fragmentos, indícalo explícitamente.
"""

# =============================================================================
# 11. DIVERSIDAD DOCUMENTAL
# =============================================================================

# document_cap: máximo de chunks por doc_id en el resultado final.
# Desactivado por defecto — hybrid_mmr ofrece mejor diversidad sin límite duro.
DOC_CAP_ENABLED = False
DOC_CAP_N = 3  # límite por doc si se activa

# MMR doc-diversity reranking (aplicado después del RRF weighted).
# Activado por defecto en v1.1 con λ=0.6 (calibrado sobre 28 queries, 610 chunks).
# lambda_ = 1.0 → solo relevancia (igual a sin MMR, equivale a v1.0)
# lambda_ = 0.0 → solo diversidad (sin importar score)
# Rango calibrado: 0.5–0.8; λ=0.6 maximiza R@5 y nDCG@10 simultáneamente.
# Para comparar contra baseline v1.0: set MMR_ENABLED = False
MMR_ENABLED = True
MMR_LAMBDA = 0.6

# =============================================================================
# 12. LOGGING
# =============================================================================

LOG_LEVEL = "INFO"
LOG_FILE = "rag_lab.log"

# =============================================================================
# VERIFICACIÓN
# =============================================================================

# Activar/desactivar el self-consistency check
ENABLE_CONSISTENCY_CHECK = True

# Ponderaciones del scoring
WEIGHT_CITATION = 0.35
WEIGHT_RETRIEVAL = 0.30
WEIGHT_CONSISTENCY = 0.25
WEIGHT_COVERAGE = 0.10

# Umbrales de confianza
CONFIDENCE_HIGH = 0.75
CONFIDENCE_MEDIUM = 0.50

# =============================================================================
# 13. TOKENIZER
# =============================================================================

# Model used for real token counting — should match EMBEDDING_MODEL so that
# token counts reflect actual BGE-M3 (XLM-RoBERTa) subword tokenisation.
TOKENIZER_MODEL_NAME: str = EMBEDDING_MODEL  # "BAAI/bge-m3"

# "real"   — use AutoTokenizer (lazy-loaded, cached, no full model weights)
# "approx" — always use len(text) // 4 heuristic (useful for offline envs
#             or when a faster but less accurate estimate is acceptable)
TOKEN_COUNTING_MODE: str = "real"

# =============================================================================
# CONFIGURACIÓN DE TESTS
# =============================================================================

TEST_ASSETS_DIR = BASE_DIR / "tests" / "assets"

# AGENTS.md

Guía operativa y capa de coordinación para agentes y trabajo humano en `RAG-Lab` bajo el flujo `pstack`.
`CLAUDE.md` en la raíz es un enlace simbólico a este archivo (`CLAUDE.md -> AGENTS.md`).

---

## 1. Estado en disco y coordinación

No dependas de la memoria del chat entre turnos o sesiones:

- **Al iniciar o retomar cualquier tarea:** lee [FEATURE_MAP.md](FEATURE_MAP.md) (mapa vivo de features, `ALLOWED_DIR`, puntos de entrada y verificación) y [BACKLOG.md](BACKLOG.md) (tablero vivo de tickets, estados, ramas y evidencia).
- **Al pausar o cerrar un ticket:** actualiza `BACKLOG.md` (y `FEATURE_MAP.md` si cambian módulos, contratos o comandos de verificación) antes de dar la tarea por terminada.

---

## 2. Entorno real

- **Python / Conda:** Python 3.11 en el entorno **`rag`** (`/Users/ajujo/miniconda3/envs/rag/bin/python`, paquete `rag-lab` instalado en modo editable). Actívalo con `conda activate rag`. *(La documentación histórica menciona `conda activate rag-lab`; el entorno real es `rag` y el proyecto no usa `uv`.)*
- **Entorno `ragas` (separado):** solo para `scripts/ragas_eval.py` y `scripts/ragas_diagnose.py`.
- **Dispositivos y tests en CPU:** los tests corren siempre en CPU (`CUDA_VISIBLE_DEVICES=""`, `EMBEDDING_DEVICE=cpu`, `RERANKER_DEVICE=cpu`, forzado en `tests/conftest.py`). En macOS o sin GPU NVIDIA, pasa `--cpu-embedding --cpu-reranker` en los comandos CLI o configúralos en `.env`.
- **LLM local opcional:** API compatible con OpenAI en `LLM_BASE_URL` (por defecto `http://localhost:8000/v1`, modelo `sakamakismile/Qwen3.6-27B-NVFP4`). Solo es necesario para `query`, `chat`, `eval run`, `--hyde`, `--rewrite`, `consistency` y `scripts/audit_answer_verifier.py` sin `--dry-run`. Copia `.env.example` a `.env` para configurar `LLM_BASE_URL`, `LLM_MODEL`, `EMBEDDING_DEVICE` y `RERANKER_DEVICE`.

---

## 3. Reglas estrictas de seguridad, ramas y flujo `pstack`

### Zonas prohibidas (no tocar ni abrir directamente)
- **Prohibido leer, escribir, abrir directamente en tests o versionar:**
  - `storage/` (`storage/docstore.sqlite`, `storage/chroma_db/`, `storage/doc_manager.db`)
  - `data/` (`data/query_cache.sqlite`, `data/ingested.jsonl`, `data/eval_runs/*.jsonl` salvo baselines versionados)
  - `.env` y cualquier secreto, token o credencial en código o `git diff`
  - Artefactos de runtime/producción: `rag_lab/feedback/feedback.db`, `performance/metrics.json`, `rag_lab.log`
- Los tests deben usar `tmp_path`, dobles offline o el aislamiento por sesión de `tests/conftest.py` (copia temporal + verificación SHA-256 de los ficheros de producción).

### Convención de ramas Git y alcance
- **Prohibido trabajar o hacer commits directamente en `main` o `master`.**
- Crea siempre una rama aislada desde `main` antes de editar:
  - **IDE / trabajo humano o asistido:** `feat/<ticket-id>` (o `fix/<ticket-id>`, `chore/<tema>`).
  - **OpenBot / agentes autónomos:** `bot/<ticket-id>` (usa `git worktree` cuando haya ejecución en paralelo).
- Respeta el `ALLOWED_DIR` del ticket (`tests/` queda permitido siempre junto con `ALLOWED_DIR`). Avanza en commits pequeños, atómicos y ordenados.

### Estados de tickets y cortafuegos (`BLOCKED`)
- Estados válidos en `BACKLOG.md`: `TODO`, `IN_PROGRESS`, `READY_FOR_MERGE`, `BLOCKED`, `DONE`.
- **Cortafuegos de máximo 3 intentos:**
  - Tras **2 intentos fallidos** bajo la misma premisa, detente, explícita esa premisa y verifícala directamente antes de un tercer intento.
  - Al alcanzar **3 intentos fallidos** sobre el mismo bloqueo, detén la ejecución, marca el ticket como **`BLOCKED`** en `BACKLOG.md` y documenta los 3 intentos, los comandos y errores exactos observados, la hipótesis descartada y qué decisión o desbloqueo humano hace falta.

---

## 4. Proof-of-Work obligatorio

No marques ningún ticket como `READY_FOR_MERGE` ni `DONE` sin adjuntar el **comando exacto ejecutado, la salida real relevante y el código de salida `0`** obtenidos tras la última edición.

### Gate global obligatorio (cuando exista en el repo/rama)
```bash
# Verificación global completa (alcance, secretos en diff, compileall, ruff, mypy, pytest rápido)
./scripts/check-all.sh

# Con guardrail estricto de alcance por ticket (tests/ permitido por defecto)
ALLOWED_DIR="rag_lab/<modulo>" ./scripts/check-all.sh
```

### Comandos individuales exactos (por módulo o respaldo si `./scripts/check-all.sh` no está en la rama)
```bash
# Sintaxis Python
python -m compileall -q rag_lab scripts tests

# Linter y formato incremental
ruff check rag_lab scripts tests
ruff format --check <archivos_nuevos.py>

# Tipado estático (global y por módulo)
mypy rag_lab
mypy rag_lab/<modulo>/ --follow-imports=silent

# Suite unitaria / rápida (siempre en CPU)
CUDA_VISIBLE_DEVICES="" EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu \
  pytest tests/ --ignore=tests/integration -q --tb=short

# Archivo o test puntual
pytest tests/test_chunking/test_splitter.py -v
pytest tests/test_chunking/test_splitter.py::test_chunk_document -v

# Suite de integración (usa copia aislada en tmpdir; nunca toca producción)
pytest tests/integration/ -v
```

---

## 5. Comandos operativos de `RAG-Lab`

```bash
# Ingesta (completa o por documento)
rag-lab ingest [--doc PATH|DIR] [--force] [--resume] [--retry-failed] [--workers N] [--strict] [--cpu-embedding]
python -m rag_lab.cli ingest --doc path/to/doc.md

# Consulta puntual y chat interactivo
rag-lab query "Your question" [--hyde] [--rewrite] [--fast] [--top-k N] [--no-feedback] [--profile] [--no-cache] [--cpu-embedding] [--cpu-reranker]
rag-lab chat [--cpu-embedding] [--cpu-reranker] [--profile]

# Gestión de documentos y etiquetas (canónica y legacy)
rag-lab docs list|show|tag|untag|delete|set-source|validate|inspect|preview-chunks
python -m rag_lab.doc_manager list|add|delete|tag|search|interactive

# Feedback y análisis
rag-lab feedback add|list|stats|export|clear
python -m rag_lab.feedback.analyze_feedback

# Salud, reconciliación, diagnóstico, benchmark y migración
rag-lab doctor
rag-lab reconcile --check
rag-lab reconcile --repair          # elimina huérfanos en ChromaDB
rag-lab reconcile --repair-fts      # corrige duplicados en FTS5
rag-lab reconcile --repair-metadata # rellena metadatos de modelo NULL
rag-lab diagnose --query "What is SDMX?" --explain
rag-lab benchmark --suite official --variants full --no-cache
rag-lab benchmark run --suite official --variants full --no-cache
python -m rag_lab.maintenance.migrate_to_v2
```

---

## 6. Arquitectura, configuración y convenciones

### Pipeline de 9 fases
```text
ingest → chunking → embedding → storage → retrieval → reranking → generation → verification → feedback
```

1. **`rag_lab/ingest/`** — `clean_document()` limpia imágenes base64; `create_manifest()` registra `data/ingested.jsonl` y el contrato de propiedad documental (`ownership.py`) decide `CREATE`/`NOOP`/`REPLACE`/`DENY`.
2. **`rag_lab/chunking/`** — `chunk_document()` genera `Chunk` sin cruzar encabezados H2+ y manteniendo tablas intactas (`doc_id`, `heading_path`, `line_start`/`line_end`, `tipo`: `texto`/`tabla`/`formula`).
3. **`rag_lab/embedding/`** — `encode_chunks()` usa BGE-M3 para vectores densos y dispersos. El modelo se cachea globalmente; llama a `reset_embedding_cache()` entre tests.
4. **`rag_lab/storage/`** — Almacenamiento multi-store:
   - `DocStore` (`storage/docstore.sqlite`): fuente de verdad de texto, metadatos y BLOBs sparse.
   - `FTSStore` (FTS5 dentro de `storage/docstore.sqlite`): índice léxico.
   - `VectorStore` (`storage/chroma_db/`): ChromaDB con similitud coseno e índice HNSW.
   - `MetadataStore`: metadatos de documentos e ingesta.
5. **`rag_lab/retrieval/`** — `hybrid_search()` fusiona denso + sparse vía RRF (`fusion.py`, `sparse_scorer.py`). `query_processor.py` (variantes/HyDE), `query_rewriter.py`, `diversity.py` y `reranker.py` (BGE-reranker-v2-m3, cacheado globalmente).
6. **`rag_lab/generation/`** — `prompt_builder.py` (`build_prompt_plan`, `build_prompt`) formatea el contexto; `llm_client.py` llama al endpoint compatible con OpenAI.
7. **`rag_lab/verification/`** — `verifier.py` valida citas; `consistency.py` detecta alucinaciones; `scoring.py` calcula el trust score ponderado (citation 35%, retrieval 30%, consistency 25%, coverage 10%).
8. **`rag_lab/feedback/`** — Captura canónica en `store.py` (`docstore.sqlite`) y flujo legacy en `rag_lab/feedback/feedback.db`.
9. **`rag_lab/doc_manager/`** — Catálogo legacy independiente (`storage/doc_manager.db`) con etiquetas/colecciones, detección por hash y TUI (`interactive.py`).

### Parámetros clave (`rag_lab/config.py`)

| Parámetro | Defecto | Notas |
|---|---|---|
| `CHUNK_MAX_TOKENS` | `800` | No debe superar `EMBEDDING_MAX_LENGTH` (`1024`) |
| `RETRIEVAL_TOP_K` | `30` | Candidatos antes del reranking |
| `RERANK_TOP_K` | `8` | Chunks enviados al LLM |
| `RRF_K` | `60` | Constante de fusión RRF |
| `ENABLE_CONSISTENCY_CHECK` | `True` | Desactivarlo ahorra una llamada LLM por consulta |
| `SOURCES` | lista de `Path` | Documentos ingeridos por defecto |
| `MULTI_DOC_ENABLED` | `True` | Filtra por `ACTIVE_DOCS` (vacío = todos) |

### Entry points CLI y excepciones
- **Entry points:** `rag-lab` / `python -m rag_lab.cli`, `python -m rag_lab.doc_manager`, `rag_lab/cli_chat.py:run_chat()`.
- **Excepciones (`rag_lab/exceptions.py`):** `RAGLabError` → `DocumentIngestionError`, `ChunkingError`, `EmbeddingError`, `RetrievalError`, `LLMConnectionError`.

### Logging
- En módulos nuevos y al añadir o modificar diagnósticos, usa `logger = logging.getLogger(__name__)` (hereda los handlers de `"rag_lab"`, configurados por `setup_logging()` en `rag_lab/logging_config.py`, con salida a consola y `rag_lab.log`).
- No introduzcas `print()` en código de producción fuera de la salida que forme parte del contrato CLI existente.

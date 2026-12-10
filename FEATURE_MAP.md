# FEATURE_MAP — RAG-Lab

Mapa operativo de features, límites de módulos y verificación para trabajo con agentes autónomos.
Basado estrictamente en el código actual de `rag_lab/`, `scripts/` y `tests/`.

- **Reglas globales y flujo `pstack`:** [AGENTS.md](AGENTS.md)
- **Tablero vivo de tickets:** [BACKLOG.md](BACKLOG.md)
- **Zonas prohibidas (no leer, escribir, abrir en tests ni versionar):** `storage/`, `data/`, `.env`, `rag_lab/feedback/feedback.db`, `performance/metrics.json` y `rag_lab.log`.

---

## 1. Entorno local y arranque

- **Tipo de aplicación:** CLI local puro (sin servidor HTTP ni UI web propia).
- **Entorno Python real:** Conda `rag` (`/Users/ajujo/miniconda3/envs/rag/bin/python`, Python 3.11.18, paquete `rag-lab` instalado en modo editable).
  > Nota: la documentación histórica menciona `conda activate rag-lab`, pero el entorno local real es `conda activate rag`.
- **Servicio externo opcional (LLM):** Solo requerido para `query`, `chat`, `eval run`, `--hyde`, `--rewrite`, `consistency` y `scripts/audit_answer_verifier.py` sin `--dry-run`.
  - Endpoint configurado en `.env` (`LLM_BASE_URL`): por defecto `http://localhost:8000/v1` (puerto `8000`, API compatible con OpenAI).
  - En macOS sin GPU NVIDIA, pasar `--cpu-embedding --cpu-reranker` en comandos CLI o ajustar `EMBEDDING_DEVICE=cpu` / `RERANKER_DEVICE=cpu` en `.env`.

### Comandos exactos de arranque / invocación

```bash
# Activar entorno
conda activate rag

# CLI principal (entrypoint pyproject.toml: rag-lab -> rag_lab.cli:app)
rag-lab --help
python -m rag_lab.cli --help

# Consulta puntual
rag-lab query "What is SDMX?" [--hyde] [--rewrite] [--fast] [--top-k N] [--no-feedback] [--profile] [--no-cache] [--cpu-embedding] [--cpu-reranker]

# Chat interactivo
rag-lab chat [--cpu-embedding] [--cpu-reranker] [--profile] [--no-cache]

# Gestión de documentos y etiquetas
rag-lab docs --help
rag-lab tags --help

# Scripts standalone
python scripts/audit_answer_verifier.py --dry-run
python scripts/ragas_eval.py --input data/eval_runs/v1.22_reference_baseline.jsonl --metrics auto   # requiere env conda 'ragas'
python scripts/ragas_diagnose.py --input data/eval_runs/v1.21_baseline.jsonl                       # requiere env conda 'ragas'
```

---

## 2. Comando global de verificación

```bash
# Verificación global (sintaxis, secretos en diff, lint/tipos si existen, tests unitarios rápidos)
./scripts/check-all.sh

# Verificación con guardrail estricto de alcance por feature/módulo (rutas separadas por coma)
ALLOWED_DIR="rag_lab/cache,tests/test_cache" ./scripts/check-all.sh

# Suite de integración (usa copia aislada en tmpdir del corpus real; nunca toca producción)
pytest tests/integration/ -v
```

> **Aislamiento de producción:** Todos los módulos resuelven rutas dinámicamente en runtime vía `rag_lab.config` (`get_data_dir`, `get_storage_dir`, `get_docstore_path`, `get_vector_store_path`, `get_feedback_db_path`, `get_query_cache_path`). Por ello, `tests/conftest.py` copia `storage/` y `data/` a un directorio temporal por sesión, parchea únicamente los atributos raíz de `rag_lab.config` en `_PATH_BINDINGS` y verifica los hashes SHA-256 de los ficheros de producción al terminar. Ningún test debe abrir `storage/docstore.sqlite`, `storage/chroma_db/`, `storage/doc_manager.db` ni `data/query_cache.sqlite` directamente.
>
> **Regla binaria de cierre por feature (`F1`–`F13`):** Una feature o ticket solo pasa verificación si `./scripts/check-all.sh` (cuando exista en la rama; en caso contrario el conjunto `compileall` + `ruff` + `mypy` + `pytest` en CPU indicado en [AGENTS.md](AGENTS.md)) y todos los comandos exactos listados en la feature terminan con código de salida `0`, sin cambios fuera de `Carpeta(s) permitida(s)` + `tests/`.

---

## 3. Módulos compartidos (Core transversal)

- **Archivos:** `rag_lab/config.py`, `rag_lab/exceptions.py`, `rag_lab/logging_config.py`, `rag_lab/query_engine.py`, `rag_lab/utils/tokenizer.py`, `rag_lab/utils/__init__.py`
- **Responsabilidad:** Configuración centralizada (`.env`, rutas, parámetros de chunking/retrieval/LLM/verificación), jerarquía de excepciones `RAGLabError`, logging unificado (`rag_lab.log`), motor compartido de consulta (`QueryRequest`, `QueryStores`, `QueryResult`, `run_query`) usado por `cli.py`, `cli_chat.py` y `evaluation/e2e_runner.py`, y conteo/estimación de tokens.
- **Verificación:**
  ```bash
  pytest tests/test_utils/ tests/test_query_engine/ tests/test_fase0_regressions.py -v
  ```

---

## 4. Mapa de Features

### F1. Ingesta transaccional y contrato de propiedad documental
- **Carpeta(s) permitida(s):** `rag_lab/ingest/`, `rag_lab/cli_ingest.py`, `tests/test_ingest/`
- **Punto de entrada:**
  - `rag-lab ingest [--doc PATH|DIR] [--force] [--resume] [--retry-failed] [--workers N] [--strict] [--cpu-embedding]`
  - `rag-lab ingest runs|batches|show|rollback|retry`
  - API interna: `rag_lab.ingest.preparation` (preparación paralela), `rag_lab.ingest.manifest` (manifiesto `ingested.jsonl`), `rag_lab.ingest.pipeline` (`IngestEvent`, `run_batch_ingest`, `ingest_single_document`, `resume_or_retry_legacy_runs`) y `rag_lab.ingest.ownership` (contrato de propiedad); `rag_lab/cli_ingest.py` actúa como capa fina Typer/Rich.
- **Dependencias internas permitidas:** `rag_lab.config`, `rag_lab.exceptions`, `rag_lab.logging_config`, `rag_lab.chunking`, `rag_lab.embedding`, `rag_lab.storage`, `rag_lab.utils`
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_ingest/ -v
  rag-lab ingest --help
  ```

### F2. Chunking semántico de Markdown
- **Carpeta(s) permitida(s):** `rag_lab/chunking/`, `tests/test_chunking/`
- **Punto de entrada:**
  - API interna: `rag_lab.chunking.parser`, `rag_lab.chunking.splitter:chunk_document`
  - Exposición CLI: `rag-lab docs inspect <path>`, `rag-lab docs preview-chunks <path>`
- **Dependencias internas permitidas:** `rag_lab.config`, `rag_lab.exceptions`, `rag_lab.utils`
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_chunking/ -v
  ```

### F3. Embeddings densos y dispersos (BGE-M3)
- **Carpeta(s) permitida(s):** `rag_lab/embedding/`, `tests/test_embedding/`
- **Punto de entrada:** `rag_lab.embedding.encoder:encode_chunks`, `load_embedding_model`, `reset_embedding_cache`
- **Dependencias internas permitidas:** `rag_lab.config`, `rag_lab.exceptions`
- **Pasos exactos de verificación:**
  ```bash
  python -c "import rag_lab.embedding.encoder as e; e.reset_embedding_cache()"
  pytest tests/test_embedding/ -v
  ```

### F4. Almacenamiento multi-store (ChromaDB, DocStore SQLite, FTS5, MetadataStore)
- **Carpeta(s) permitida(s):** `rag_lab/storage/`, `tests/test_storage/`
- **Punto de entrada:** `VectorStore` (`vector_store.py`), `DocStore` (`docstore.py`), `FTSStore` (`fts_store.py`), `MetadataStore` (`metadata_store.py`)
- **Dependencias internas permitidas:** `rag_lab.config`
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_storage/ tests/test_cli/test_store_isolation_guard.py -v
  ```

### F5. Recuperación híbrida, filtros, diversidad y reranking
- **Carpeta(s) permitida(s):** `rag_lab/retrieval/`, `tests/test_retrieval/`
- **Punto de entrada:** `hybrid_search`, `process_query`, `rewrite_query`, `rerank`, `FilterSpec`, `diversity`, `fusion`, `sparse_scorer`
- **Dependencias internas permitidas:** `rag_lab.config`, `rag_lab.exceptions`, `rag_lab.storage`, `rag_lab.utils`, `rag_lab.generation` *(solo para HyDE y query rewriting)*
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_retrieval/ -v
  ```

### F6. Caché de consultas de recuperación
- **Carpeta(s) permitida(s):** `rag_lab/cache/`, `tests/test_cache/`
- **Punto de entrada:**
  - CLI: `rag-lab cache stats|clear|vacuum|inspect`
  - API interna: `rag_lab.cache.query_cache` (`get_cache`, `make_cache_key`, `get_corpus_fingerprint`, `reset_cache_instance`)
- **Dependencias internas permitidas:** `rag_lab.config`
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_cache/ tests/test_cli/test_query_cache_modes.py -v
  rag-lab cache --help
  ```

### F7. Generación LLM y presupuesto de ventana de contexto
- **Carpeta(s) permitida(s):** `rag_lab/generation/`, `tests/test_generation/`
- **Punto de entrada:** `rag_lab.generation.prompt_builder:build_prompt_plan`, `build_prompt`, `rag_lab.generation.prompt_profiles:resolve_prompt_spec`, `classify_query` (`PromptStrategy`: `baseline`, `e8`, `e9`, `e8+e9`), `rag_lab.generation.llm_client:generate_response` (`context_window`, `prompt_tokens`, `total_max_tokens`); default `LLM_CONTEXT_WINDOW=32768` y `PROMPT_STRATEGY="baseline"` en `rag_lab/config.py`.
- **Dependencias internas permitidas:** `rag_lab.config`, `rag_lab.exceptions`, `rag_lab.utils`
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_generation/ -v
  ```

### F8. Verificación de citas, consistencia y trust scoring
- **Carpeta(s) permitida(s):** `rag_lab/verification/`, `scripts/audit_answer_verifier.py`, `tests/test_verification/`
- **Punto de entrada:**
  - API interna: `rag_lab.verification.pipeline:verify_and_score`
  - Script de auditoría: `python scripts/audit_answer_verifier.py [--suite answer_e2e] [--output PATH] [--dry-run]`
- **Dependencias internas permitidas:** `rag_lab.exceptions`, `rag_lab.generation` *(para consistency check)*
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_verification/ tests/test_cli/test_audit_script.py -v
  python scripts/audit_answer_verifier.py --dry-run
  ```

### F9. Consulta CLI y Chat interactivo
- **Carpeta(s) permitida(s):** `rag_lab/cli.py`, `rag_lab/cli_chat.py`, `tests/test_cli/`
- **Punto de entrada:** `rag-lab query ...`, `rag-lab chat [--cpu-embedding] [--cpu-reranker] [--profile] [--no-cache]` (`rag_lab.cli_chat:run_chat`, `ChatSession` con `/cache [on|off]`)
- **Dependencias internas permitidas:** `rag_lab.config`, `rag_lab.exceptions`, `rag_lab.logging_config`, `rag_lab.query_engine` *(ambos comandos delegan en `run_query`)*, `rag_lab.embedding`, `rag_lab.storage`, `rag_lab.retrieval`, `rag_lab.cache`, `rag_lab.generation`, `rag_lab.verification`, `rag_lab.feedback`, `rag_lab.performance`, `rag_lab.cli_ingest`, `rag_lab.cli_docs`, `rag_lab.cli_eval`, `rag_lab.doctor`, `rag_lab.benchmark`, `rag_lab.maintenance`
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_cli/test_cli_commands.py tests/test_cli/test_chat_commands.py -v
  rag-lab --help
  ```

### F10. Gestión de documentos y etiquetas
- **Carpeta(s) permitida(s):** `rag_lab/cli_docs.py`, `tests/test_cli/test_docs_scope.py`
- **Punto de entrada:** `rag-lab docs list|show|tag|untag|delete|set-source|validate|inspect|preview-chunks`, `rag-lab tags list|rename|delete`
- **Dependencias internas permitidas:** `rag_lab.config`, `rag_lab.storage`, `rag_lab.ingest`, `rag_lab.chunking`
- `rag_lab.maintenance.migrate_to_v3` conserva la importación de metadatos y etiquetas de `storage/doc_manager.db`. Sus pruebas usan una base legacy temporal.
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_cli/test_docs_scope.py tests/test_maintenance/test_migrate_v3.py -v
  rag-lab docs --help
  rag-lab tags --help
  ```

### F11. Captura y consulta de feedback observacional
- **Carpeta(s) permitida(s):** `rag_lab/feedback/`, `tests/test_feedback/`
- **Punto de entrada:**
  - Canónica (`store.py`, tabla `feedback_events` en `docstore.sqlite`): `rag-lab feedback add|list|stats|export|clear` y prompt rápido `[s/n]` en `rag-lab query` / `rag-lab chat` (`record_response_feedback`)
- **Dependencias internas permitidas:** `rag_lab.config`
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_feedback/ -v
  rag-lab feedback --help
  ```

### F12. Benchmark de recuperación y Evaluación E2E / RAGAS
- **Carpeta(s) permitida(s):** `rag_lab/benchmark/`, `rag_lab/evaluation/`, `rag_lab/cli_eval.py`, `scripts/ragas_eval.py`, `scripts/ragas_diagnose.py`, `tests/test_benchmark/`, `tests/test_evaluation/`
- **Punto de entrada:**
  - `rag-lab benchmark [run] [--queries PATH] [--variants ...] [--output PATH]` (`python -m rag_lab.benchmark`)
  - `rag-lab eval run|list|show` (`--with-reference-only` filtra las 24 queries anotadas con `expected_answer`; `--prompt-strategy [baseline|e8|e9|e8+e9]` y `--context-window N` permiten experimentos A/B reproducibles sin editar `config.py`; `rag_lab/evaluation/e2e_runner.py` delega en `rag_lab.query_engine:run_query(..., use_cache=False)` sin caché y registra telemetría aditiva en `EvalResult`: `prompt_strategy`, `query_type`, `n_used_chunks`, `n_dropped_chunks`, `prompt_tokens`, `output_tokens`; `eval run` y `eval show` muestran la media de `n_used_chunks` cuando está presente en el JSONL)
  - `rag_lab.evaluation.reference_eval` (hidratación, particionado, plan de 2 pasadas y reporte `reference_metrics` con desglose `by_language`/`by_category`)
  - `python scripts/ragas_eval.py --input ... --metrics auto [--base-url URL] [--judge-model MODEL] [--max-workers N]` (2 pasadas: reference-free + reference-based; juez OpenRouter por defecto o cualquier endpoint OpenAI-compatible como OpenCode Go vía `--base-url`/`RAGAS_JUDGE_BASE_URL` y `RAGAS_JUDGE_API_KEY`/`OPENCODE_API_KEY`/`OPENROUTER_API_KEY`; inicializa `RunConfig` en `HuggingfaceEmbeddings`) y `python scripts/ragas_diagnose.py ...` *(env `ragas`)*
  - Línea base `v1.22` con referencia (`8192`): `data/eval_runs/v1.22_reference_baseline_ragas.json`
  - Consolidación `G-06` ganadora (`Control-A`, `baseline`, `32768`): `data/eval_runs/v1.22_g06_control_a_ragas.json`
- **Dependencias internas permitidas:** `rag_lab.config`, `rag_lab.exceptions`, `rag_lab.logging_config`, `rag_lab.query_engine`, `rag_lab.embedding`, `rag_lab.storage`, `rag_lab.retrieval`, `rag_lab.cache`, `rag_lab.generation`, `rag_lab.verification`
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_benchmark/ tests/test_evaluation/ -v
  ```

### F13. Operaciones, diagnóstico, perfilado y mantenimiento
- **Carpeta(s) permitida(s):** `rag_lab/doctor.py`, `rag_lab/maintenance/`, `rag_lab/performance/`, `tests/test_maintenance/`, `tests/test_performance/`, `tests/test_cli/test_ops_commands.py`
- **Punto de entrada:**
  - `rag-lab doctor [--checks ...] [--query ...]` (`python -m rag_lab.doctor`)
  - `rag-lab reconcile [--check|--repair|--repair-fts|--repair-metadata]` (`python -m rag_lab.maintenance.reconcile`)
  - `rag-lab diagnose [--query ...] [--explain]` (`python -m rag_lab.maintenance.diagnose`)
  - Scripts de mantenimiento: `python -m rag_lab.maintenance.{backfill_sparse,hnsw_profiles,migrate_to_v2,migrate_to_v3}`
- **Dependencias internas permitidas:** `rag_lab.config`, `rag_lab.logging_config`, `rag_lab.storage`, `rag_lab.retrieval`, `rag_lab.embedding`, `rag_lab.cache`
- **Pasos exactos de verificación:**
  ```bash
  pytest tests/test_maintenance/ tests/test_performance/ tests/test_cli/test_ops_commands.py -v
  ```

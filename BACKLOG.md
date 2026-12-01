# BACKLOG — RAG-Lab

Tablero vivo único de tareas pendientes para el desarrollo y mantenimiento asistido por agentes autónomos.

- **Entorno Python:** `conda activate rag` (`/Users/ajujo/miniconda3/envs/rag/bin/python`, Python 3.11.18)
- **Guía de coordinación y reglas `pstack`:** [AGENTS.md](AGENTS.md)
- **Mapa de módulos y puntos de entrada:** [FEATURE_MAP.md](FEATURE_MAP.md)
- **Estados válidos:** `TODO` | `IN_PROGRESS` | `READY_FOR_MERGE` | `BLOCKED` | `DONE`
- **Guardrail de verificación por tarea:**
  ```bash
  ALLOWED_DIR=<carpeta_permitida> ./scripts/check-all.sh
  ```
  *(Los cambios dentro de `tests/` están permitidos siempre por defecto junto con `ALLOWED_DIR`.)*

---

## Listo para bots (Ready)

Tareas pequeñas y atómicas (aisladas a una única carpeta/ruta), ordenadas de menor a mayor complejidad.

### Oleada 2 — Arquitectura núcleo (G-02 + G-01)

> **Estrategia de paralelización (`G-02` y `G-01` sin archivos compartidos):**
> - **Ronda 1 (paralelo):** `B-22` (Antigravity `/poteto-mode` + Gemini 4 Neon High) + `B-26` (OpenBot)
> - **Ronda 2 (paralelo tras `B-22` y `B-26`):** `B-27` (Antigravity `/poteto-mode` + Gemini 4 Neon High) + `B-25` (OpenBot)
> - **Ronda 3 (paralelo tras `B-22` y `B-27`):** `B-23` → `B-24` (Antigravity Hydrogen medio) en paralelo con `B-28` (Antigravity Hydrogen medio)

- [ ] **B-22 — Crear motor compartido de consulta `rag_lab/query_engine.py` (`G-02`, 1/4)**
  - **Estado:** `READY_FOR_MERGE`
  - **Rama:** `feat/B-22` *(desde `p1-f1-cache-v2`, commit `a7f82fe`)*
  - **ALLOWED_DIR:** `rag_lab/query_engine.py` *(+ `tests/`)*
  - **Depende de:** —
  - **Enrutamiento:** `Antigravity (/poteto-mode + Gemini 4 Neon High)`
  - **Criterios de aceptación:**
    - [x] Existe `rag_lab/query_engine.py` con `QueryRequest`, `QueryStores`, `QueryResult` y `run_query()`, sin dependencias de Typer ni Rich.
    - [x] Respeta `use_for_sparse`, deduplicación por `chunk_id` (incluido `None`), filtro `doc_ids`, presupuesto `build_prompt_plan` (RAG-08), `PhaseTimer` con `profile=True`, caché por `namespace` + `filters` (con bypass seguro ante `CorpusFingerprintError`) y control explícito de verificación en resultados/respuestas vacías.
    - [x] Tests offline en `tests/test_query_engine/test_query_engine.py` en verde; `mypy` y `ruff format --check` limpios sobre el módulo nuevo.
    - [x] `ALLOWED_DIR="rag_lab/query_engine.py" ./scripts/check-all.sh` termina con `exit code 0`.
  - **Evidencia / Bloqueo:**

    | Comprobación | Comando exacto | Resultado observado | Exit code |
    | :--- | :--- | :--- | :---: |
    | Linter, formato y tipado del módulo | `/Users/ajujo/miniconda3/envs/rag/bin/ruff format --check rag_lab/query_engine.py tests/test_query_engine/test_query_engine.py && /Users/ajujo/miniconda3/envs/rag/bin/ruff check rag_lab/query_engine.py tests/test_query_engine/ && /Users/ajujo/miniconda3/envs/rag/bin/mypy rag_lab/query_engine.py` | `2 files already formatted`, `All checks passed!`, `Success: no issues found in 1 source file` | `0` |
    | Suite unitaria offline del motor | `CUDA_VISIBLE_DEVICES="" EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu /Users/ajujo/miniconda3/envs/rag/bin/pytest tests/test_query_engine/ -v` | `11 passed in 0.78s` en `tests/test_query_engine/test_query_engine.py` | `0` |
    | Gate global `check-all.sh` | `ALLOWED_DIR="rag_lab/query_engine.py" ./scripts/check-all.sh` | `ALLOWED_DIR` (`rag_lab/query_engine.py + tests/`), secretos, `compileall`, `ruff check`, `ruff format --check` (`3 files already formatted`), `mypy rag_lab` (`80 source files`), `pytest` (`1331 passed, 1 skipped, 1 warning in 93.57s`), `Fallos: 0`, `Advertencias: 0` | `0` |

- [ ] **B-23 — Migrar `rag-lab query` en `rag_lab/cli.py` al motor compartido (`G-02`, 2/4)**
  - **Estado:** `TODO`
  - **Rama:** `feat/b-23`
  - **ALLOWED_DIR:** `rag_lab/cli.py` *(+ `tests/`)*
  - **Depende de:** `B-22`
  - **Enrutamiento:** `Antigravity (Gemini 4 Hydrogen / esfuerzo medio — sin poteto-mode)`
  - **Criterios de aceptación:**
    - `cli.py:query()` delega el pipeline completo a `run_query(..., cache_namespace="cli")` eliminando la secuencia duplicada inline; preserva salida Rich, hints, feedback `[s/n]`, `--profile` y manejo de excepciones (`LLMConnectionError`, `LLMContextOverflowError`, `RAGLabError`).
    - `_CliHarness` en `tests/test_cli/test_query_cache_modes.py` y `tests/test_cli/test_cli_commands.py` pasan apuntando al motor compartido.
    - `ALLOWED_DIR="rag_lab/cli.py" ./scripts/check-all.sh` termina con `exit code 0`.

- [ ] **B-24 — Migrar `rag_lab/cli_chat.py` al motor compartido + caché (`--no-cache`, `/cache`), `use_for_sparse` y `--profile` (`G-02`, 3/4)**
  - **Estado:** `TODO`
  - **Rama:** `feat/b-24`
  - **ALLOWED_DIR:** `rag_lab/cli_chat.py,rag_lab/cli.py` *(+ `tests/`)*
  - **Depende de:** `B-23`
  - **Enrutamiento:** `Antigravity (Gemini 4 Hydrogen / esfuerzo medio — sin poteto-mode)`
  - **Criterios de aceptación:**
    - `ChatSession._run_query()` delega a `run_query(..., cache_namespace="chat", doc_ids=self.active_docs)` manteniendo la firma de retorno de 4 elementos y `_filter_results()` (compatible con `object.__new__(ChatSession)` en tests existentes).
    - Caché activa por defecto en `chat` con `filters={"doc_ids": sorted(active_docs)}` cuando hay `/docs` activo, comando `/cache [on|off]` + ayuda/banner actualizados y flag `--no-cache` en `rag-lab chat` (`rag_lab/cli.py`).
    - `use_for_sparse=False` no contamina el vector sparse en `chat` y `--profile` imprime `generate_report()` y llama a `save_report_json()` por turno.
    - Nuevos tests offline en `tests/test_cli/test_chat_commands.py` (y actualización de `TestCliChatEncoding` en `tests/test_fase0_regressions.py`) en verde.
    - `ALLOWED_DIR="rag_lab/cli_chat.py,rag_lab/cli.py" ./scripts/check-all.sh` termina con `exit code 0`.

- [ ] **B-25 — Migrar `rag_lab/evaluation/e2e_runner.py` al motor compartido sin caché (`G-02`, 4/4)**
  - **Estado:** `TODO`
  - **Rama:** `bot/b-25`
  - **ALLOWED_DIR:** `rag_lab/evaluation/e2e_runner.py` *(+ `tests/`)*
  - **Depende de:** `B-22`
  - **Enrutamiento:** `OpenBot (Builder: OpenCode Go / local)`
  - **Criterios de aceptación:**
    - `EvalRunner.run_single()` delega a `run_query(..., use_cache=False, verify_on_empty_retrieval=True, verify_on_empty_response=True, enable_consistency_check=True)` garantizando que `eval run` nunca lee ni escribe en `QueryCache`.
    - Mantiene intactos el esquema JSONL de `EvalResult`, `strip_inline_citations_for_eval`, `latency_ms` y la captura de errores por muestra sin abortar el run.
    - `tests/test_evaluation/test_e2e_runner.py` pasa con test explícito de no-uso de caché.
    - `ALLOWED_DIR="rag_lab/evaluation/e2e_runner.py" ./scripts/check-all.sh` termina con `exit code 0`.

- [ ] **B-26 — Extraer preparación paralela y utilidades de ingesta a `rag_lab/ingest/preparation.py` y `manifest.py` (`G-01`, 1/3)**
  - **Estado:** `TODO`
  - **Rama:** `bot/b-26`
  - **ALLOWED_DIR:** `rag_lab/ingest` *(+ `tests/`)*
  - **Depende de:** —
  - **Enrutamiento:** `OpenBot (Builder: OpenCode Go / local)`
  - **Criterios de aceptación:**
    - Existen `rag_lab/ingest/preparation.py` (`PrepResult`, `prepare_document`, `prepare_documents_parallel`, `collect_markdown_paths`, `attach_embedding_metadata`) y `manifest_has_hash` en `rag_lab/ingest/manifest.py`, con 0 imports de `typer` ni `rich`.
    - Tests unitarios offline en `tests/test_ingest/test_preparation.py` sin importar `cli_ingest.py`, en verde; `mypy` y `ruff format --check` limpios.
    - `ALLOWED_DIR="rag_lab/ingest" ./scripts/check-all.sh` termina con `exit code 0`.

- [ ] **B-27 — Extraer orquestación transaccional de ingesta a `rag_lab/ingest/pipeline.py` (`G-01`, 2/3)**
  - **Estado:** `TODO`
  - **Rama:** `feat/b-27`
  - **ALLOWED_DIR:** `rag_lab/ingest` *(+ `tests/`)*
  - **Depende de:** `B-26`
  - **Enrutamiento:** `Antigravity (/poteto-mode + Gemini 4 Neon High)`
  - **Criterios de aceptación:**
    - Existe `rag_lab/ingest/pipeline.py` (`IngestEvent`, `run_batch_ingest`, `ingest_single_document`, `resume_or_retry_legacy_runs`, helper único de publicación transaccional y guardia TOCTOU sobre `ownership.evaluate`), con 0 imports de `typer` ni `rich`.
    - Mantiene estrictamente la garantía *single-writer*, `versioning.recover_pending_ops` previo, deduplicación de `doc_id` en lote con `ownership.normalize_path`, rollback transaccional y actualización advisory del manifest solo tras commit.
    - Tests unitarios offline en `tests/test_ingest/test_pipeline.py` sin importar `cli_ingest.py`, en verde; `mypy` y `ruff format --check` limpios.
    - `ALLOWED_DIR="rag_lab/ingest" ./scripts/check-all.sh` termina con `exit code 0`.

- [ ] **B-28 — Adelgazar `rag_lab/cli_ingest.py` a capa CLI fina y retirar código muerto pre-P0C (`G-01`, 3/3)**
  - **Estado:** `TODO`
  - **Rama:** `feat/b-28`
  - **ALLOWED_DIR:** `rag_lab/cli_ingest.py,rag_lab/ingest/__init__.py` *(+ `tests/`)*
  - **Depende de:** `B-27`
  - **Enrutamiento:** `Antigravity (Gemini 4 Hydrogen / esfuerzo medio — sin poteto-mode)`
  - **Criterios de aceptación:**
    - `rag_lab/cli_ingest.py` queda como capa Typer/Rich fina (< 400 líneas), sin cambios en comandos ni flags (`ingest`, `runs`, `batches`, `show`, `rollback`, `retry`), delegando a `rag_lab.ingest.preparation` y `rag_lab.ingest.pipeline`.
    - Eliminadas las 10 funciones muertas pre-P0C (`_confirmed_owner`, `_identity_owner_conflict`, `_legacy_proof`, `_manifest_owner`, `_manifest_hash_for_path`, `_stored_content_md5`, `_incoming_chunk_set`, `_has_document_data`, `_active_run_id`, `_table_exists`) y `_norm_path`; preservados wrappers finos de compatibilidad (`_PrepResult`, `_prepare_no_db`, `_collect_paths`, `_manifest_has_hash`, `_run_batch_ingest`, `_ingest_one`) y actualizados los 3 patches de `_prepare_no_db` en `tests/test_ingest/test_batch_ingest.py`.
    - Toda la suite `tests/test_ingest/`, `tests/test_storage/test_fts5_idempotency.py` y `tests/test_fase0_regressions.py` en verde.
    - `ALLOWED_DIR="rag_lab/cli_ingest.py,rag_lab/ingest/__init__.py" ./scripts/check-all.sh` termina con `exit code 0`.

> **Cierre de la Oleada 2 (recordatorio obligatorio tras el último ticket `B-22`–`B-28`):** Actualizar `FEATURE_MAP.md` (secciones Core transversal para `rag_lab/query_engine.py`, **F1** para `rag_lab/ingest/{preparation,pipeline}.py` + `cli_ingest.py`, **F9** para `chat --no-cache` + `/cache`, y **F12** para `e2e_runner.py` vía motor compartido) y marcar `G-01` y `G-02` como `DONE` en `BACKLOG.md` antes de preparar la Oleada 3 (`G-05`).

---

## Ideas / Refactors grandes (Requieren grill-me)

Tareas multi-carpeta o decisiones de diseño/producto que deben discutirse con `/grill-me` antes de trocearlas en tareas atómicas.

> **Hoja de ruta aprobada (4 oleadas):** ~~**Oleada 1 (`G-03` → `G-04`)**~~ *(completada `B-16`–`B-21`)* → **Oleada 2 (`G-02` + `G-01`)** → **Oleada 3 (`G-05`)** → **Oleada 4 (`G-07` → `G-06`)**. Las siguientes oleadas se trocearán sobre el código real actualizado.

1. **G-01 — Desacoplar `rag_lab/cli_ingest.py` (1.513 líneas) hacia `rag_lab/ingest/`**
   Separar el parsing Typer/Rich de la preparación paralela y la orquestación transaccional por lotes para facilitar el aislamiento por módulo y las pruebas unitarias sin depender de la capa CLI.
   - *Decisión aprobada (Oleada 2):* Decisión técnica asumida — extraer preparación paralela, orquestación de lotes y resolución de propiedad a `rag_lab/ingest/`, dejando `cli_ingest.py` como capa fina sin cambios en comandos ni flags. *(Troceada en Oleada 2: `B-26`–`B-28`.)*

2. **G-02 — Unificar el pipeline de consulta duplicado**
   Consolidar la secuencia `process_query -> encode_chunks -> hybrid_search -> rerank -> build_prompt_plan -> generate_response -> verify_and_score`, hoy duplicada entre `rag_lab/cli.py`, `rag_lab/cli_chat.py` y `rag_lab/evaluation/e2e_runner.py` (y alinear diferencias como `query_cache` o `use_for_sparse` ausentes en `cli_chat.py`).
   - *Decisión aprobada (Oleada 2, 3A):* Unificar el pipeline de consulta en un único motor compartido; activar caché de recuperación por defecto también en `chat` (con `--no-cache` y `/cache on|off`), corregir `use_for_sparse` y `--profile` en `chat`, manteniendo `eval run` siempre sin caché. *(Troceada en Oleada 2: `B-22`–`B-25`.)*

3. [x] **G-03 — Resolver o deprecar subsistemas legacy paralelos** *(Estado: `DONE`, cerrada en Oleada 1 con `B-16`–`B-17`)*
   Definir plan de retiro o aislamiento para `rag_lab/doc_manager/` (`storage/doc_manager.db`, paralelo a `cli_docs.py` + `MetadataStore`) y `rag_lab/feedback/feedback_store.py` (`feedback.db`, paralelo a `rag_lab/feedback/store.py` sobre `docstore.sqlite`).
   - *Decisión aprobada y ejecutada (Oleada 1, 1A + 2A — `B-16` y `B-17`):* Eliminado `rag_lab/doc_manager/` conservando solo la lectura de `doc_manager.db` en `migrate_to_v3.py`; unificado el prompt rápido `[s/n]` en `query` y `chat` guardando en `docstore.sqlite` (`FeedbackStore`) y eliminados `feedback_store.py` + `analyze_feedback.py`.

4. [x] **G-04 — Inyección de rutas en runtime y corrección del typo `DOCDSTORE_SQLITE_PATH`** *(Estado: `DONE`, cerrada en Oleada 1 con `B-18`–`B-21`)*
   Sustituir las constantes de ruta importadas por valor en múltiples módulos (que obligan a 44 monkeypatches en `tests/conftest.py:_PATH_BINDINGS`) por resolución dinámica o configuración inyectable, y renombrar `DOCDSTORE_SQLITE_PATH` → `DOCSTORE_SQLITE_PATH` manteniendo alias temporal de compatibilidad.
   - *Decisión aprobada y ejecutada (Oleada 1 — `B-18`–`B-21`):* Resolución dinámica de rutas desde `rag_lab/config.py` en runtime, corregido `DOCDSTORE_SQLITE_PATH` → `DOCSTORE_SQLITE_PATH` manteniendo alias temporal solo en `rag_lab/config.py`, y reducido `_PATH_BINDINGS` en `tests/conftest.py` a 7 entradas sobre `rag_lab.config`.

5. **G-05 — Endurecimiento global de `ruff` y retirada de overrides de `mypy`**
   Una vez completadas `B-06`–`B-15` (más los entrypoints CLI `cli*.py` y `doctor.py`), retirar `[[tool.mypy.overrides]]` de `pyproject.toml`, eliminar las exclusiones heredadas de `ruff` (`F401`, `F541`, `F841`, `E7xx`) y decidir la adopción global de `ruff format`.
   - *Decisión aprobada (Oleada 3):* Decisión técnica asumida — retirar todos los overrides de `mypy` en `pyproject.toml`, activar reglas pendientes de `ruff` y aplicar `ruff format` global en un commit dedicado al cerrar la Oleada 2. *(Trocear al cerrar Oleada 2.)*

6. **G-06 — Plan `v1.22` Fase 3: elevar `answer_relevancy` (`0.7624` → `≥ 0.85`)**
   Tras descartar E1/E2/E3/E5/E6 en las Fases 1–2 de `docs/V1.22_RELEVANCY_PLAN.md` (manteniendo `faithfulness ≥ 0.88`), diseñar y benchmarkear E8 (clasificador de tipo de query + prompts diferenciados), E9 (few-shot anotados) o E10 (generate + refine).
   - *Decisión aprobada (Oleada 4 tras `G-07`, 5A):* Priorizar E8 (clasificador + prompts diferenciados) y E9 (few-shot) manteniendo latencia ~5–6s y `faithfulness ≥ 0.88`; evaluar E10 (generate + refine, 2x latencia) solo si E8+E9 no alcanzan el objetivo o como flag opcional. *(Trocear al cerrar Oleada 3.)*

7. **G-07 — Dataset anotado de benchmark E2E con respuestas esperadas**
   Crear pares `(pregunta, respuesta esperada)` para el corpus SDMX que complementen las métricas reference-free de RAGAS y permitan evaluar completitud y exactitud de extremo a extremo.
   - *Decisión aprobada (Oleada 4 antes de `G-06`, 4A):* Arrancar anotando un subconjunto equilibrado de 20–25 preguntas (`expected_answer`, ES/EN, cubriendo definiciones, procedimientos y comparativas) y conectar métricas con referencia en `scripts/ragas_eval.py` sin romper runs sin referencia. *(Trocear al cerrar Oleada 3.)*

8. **G-08 — Feedback como señal de re-ranking *(pospuesto hasta evidencia)***
   Solo abrir si se acumulan `> 50` eventos de feedback con un patrón claro de fallo evitable y un benchmark A/B demuestra mejora neta sin overfitting.

9. **G-09 — Evoluciones de largo plazo y vigilancia de escala *(congeladas salvo señal real)***
   - Reemplazar el scan sparse `O(N)` si el corpus supera `50.000` chunks o la latencia de retrieval excede `2s` (motor con soporte WAND/sparse nativo).
   - Exposición como API REST / multiusuario / autenticación.
   - Abstracción multi-provider de LLMs en la nube.
   - Pipeline auditado de conversión PDF/DOCX/HTML → Markdown limpio (solo si preserva headings, tablas y orden documental).

---

## Completadas (Done)

- [x] **B-21 — Migrar `rag_lab/maintenance/` a rutas dinámicas y simplificar `_PATH_BINDINGS` en `tests/conftest.py` (`G-04`, 4/4)** (`Estado: DONE`, `fab7879`) — migrados `backfill_sparse.py`, `hnsw_profiles.py`, `migrate_to_v2.py` y `migrate_to_v3.py` (`get_doc_manager_db_path()`) a resolución dinámica vía `rag_lab.config`, reducido `_PATH_BINDINGS` en `tests/conftest.py` a 7 entradas sobre `rag_lab.config`, añadidos tests de invariantes en `tests/test_cli/test_store_isolation_guard.py` y de rutas dinámicas en `tests/test_maintenance/test_runtime_paths.py`, actualizada la nota de aislamiento en `FEATURE_MAP.md` y verificado con `git grep "DOCDSTORE_SQLITE_PATH" rag_lab/` (solo `rag_lab/config.py`), `pytest tests/test_maintenance/ tests/test_cli/test_store_isolation_guard.py -v` (`78 passed`, `exit code 0`), `mypy rag_lab/maintenance/ --follow-imports=silent` (`0` errores) y `ALLOWED_DIR="rag_lab/maintenance,FEATURE_MAP.md" ./scripts/check-all.sh` (`1320 passed, 1 skipped`, `Fallos: 0`, `exit code 0`).
- [x] **B-20 — Migrar entrypoints CLI, `evaluation/` y `benchmark/` a rutas dinámicas (`G-04`, 3/4)** (`Estado: DONE`, `32bfd89`, merge `f8c6ae0`) — migrados `cli.py`, `cli_chat.py`, `cli_docs.py`, `cli_eval.py`, `cli_ingest.py`, `rag_lab/evaluation/{config,dataset,ragas_applicability}.py` y `rag_lab/benchmark/{__main__,calibrate,runner}.py` a resolución dinámica vía `rag_lab.config`, retirados sus bindings en `tests/conftest.py` (conflicto de merge con `B-19` resuelto en `f8c6ae0`) y verificado con `pytest tests/test_cli/test_store_isolation_guard.py tests/test_storage/ tests/test_cli/ -q` (`205 passed`, `exit code 0`).
- [x] **B-19 — Migrar `storage/`, `cache/`, `feedback/` e `ingest/` a rutas dinámicas (`G-04`, 2/4)** (`Estado: DONE`, `404539a`) — migrados `rag_lab/storage/{docstore,fts_store,metadata_store,vector_store}.py`, `rag_lab/cache/query_cache.py`, `rag_lab/feedback/store.py` y `rag_lab/ingest/{cleaner,manifest}.py` a resolución dinámica vía `rag_lab.config`, retirados sus bindings y sentinels `_DATA_DIR_AT_IMPORT` de `tests/conftest.py`, y verificado tras el merge con `pytest tests/test_cli/test_store_isolation_guard.py tests/test_storage/ tests/test_cli/ -q` (`205 passed`, `exit code 0`).
- [x] **B-18 — Corregir `DOCDSTORE_SQLITE_PATH` → `DOCSTORE_SQLITE_PATH` y resolución dinámica en `rag_lab/config.py` (`G-04`, 1/4)** (`Estado: DONE`, `7f66a93`) — constante canónica `DOCSTORE_SQLITE_PATH` con alias temporal `DOCDSTORE_SQLITE_PATH`, getters dinámicos en runtime (`get_data_dir`, `get_storage_dir`, `get_docstore_path`, `get_vector_store_path`, `get_feedback_db_path`, `get_query_cache_path`), 5 tests en `tests/test_utils/test_config_paths.py` (`23 passed`), `mypy rag_lab/config.py` (`0` errores) y `ALLOWED_DIR="rag_lab/config.py" ./scripts/check-all.sh` (`1303 passed, 1 skipped`, `Fallos: 0`, `exit code 0`).
- [x] **B-17 — Unificar feedback rápido `[s/n]` sobre `docstore.sqlite` y retirar `feedback_store.py` (`G-03`, 2A)** (`Estado: DONE`, `d33eb8f`) — añadidos `parse_feedback_answer` y `record_response_feedback` en `rag_lab/feedback/store.py`, migrados `cli.py` y `cli_chat.py` a `FeedbackStore` (`useful`/`not_useful`), eliminados `feedback_store.py`, `analyze_feedback.py`, `test_feedback_store.py`, su binding en `tests/conftest.py` y su override en `pyproject.toml`, actualizados `FEATURE_MAP.md` (F11) y `AGENTS.md`, 23 nuevos tests en `tests/test_feedback/test_response_feedback.py` (`79 passed`), `mypy rag_lab/feedback/` (`0` errores) y `ALLOWED_DIR="rag_lab/feedback,rag_lab/cli.py,rag_lab/cli_chat.py,pyproject.toml,FEATURE_MAP.md,AGENTS.md" ./scripts/check-all.sh` (`1306 passed, 1 skipped`, `Fallos: 0`, `exit code 0`).
- [x] **B-16 — Retirar subsistema legacy `rag_lab/doc_manager/` (`G-03`, 1A)** (`Estado: DONE`, `30b63c0`) — eliminado `rag_lab/doc_manager/`, `tests/test_doc_manager/`, casos de `DocManager` en `tests/test_fase0_regressions.py`, 4 bindings en `tests/conftest.py` y 2 overrides en `pyproject.toml`; actualizados `FEATURE_MAP.md` (F10) y `AGENTS.md`.
- [x] **B-15 — Tipado estricto `mypy` en `rag_lab/maintenance/`** (`Estado: DONE`, `914c59e`) — corregida deuda de tipado `mypy` en `backfill_sparse.py`, `diagnose.py`, `hnsw_profiles.py`, `migrate_to_v2.py`, `migrate_to_v3.py` y `reconcile.py`.
- [x] **B-14 — Tipado estricto `mypy` en `rag_lab/retrieval/`** (`Estado: DONE`, `e0c5dc7`) — corregida deuda de tipado `mypy` en `hybrid_search.py`, `query_processor.py`, `reranker.py` y `sparse_scorer.py`.
- [x] **B-13 — Tipado estricto `mypy` en `rag_lab/storage/`** (`Estado: DONE`, `44047a7`) — narrowing de conexiones SQLite (`_require_conn`/`_ensure_open`) en `docstore.py`, `fts_store.py` y `metadata_store.py`, narrowing de `lastrowid` en `get_or_create_tag()`, tipado ChromaDB en `vector_store.py` sin `# type: ignore`, tests offline en `tests/test_storage/` (`116 passed`), F4 (`128 passed`), `mypy` estricto sin overrides (`0` errores) y `ALLOWED_DIR=rag_lab/storage ./scripts/check-all.sh` (`1298 passed, 1 skipped`, `Fallos: 0`, `exit code 0`; retirada de overrides en `pyproject.toml` diferida a `G-05`).
- [x] **B-12 — Tipado estricto `mypy` en `rag_lab/feedback/`** (`Estado: DONE`, `2401914`) — narrowing de conexión SQLite y `lastrowid` en `store.py`, `Optional[str]` y `Counter[str]` en `analyze_feedback.py` y `feedback_store.py`, tests offline en `tests/test_feedback/` (`48 passed`), `mypy` sin overrides (`0` errores) y `ALLOWED_DIR=rag_lab/feedback ./scripts/check-all.sh` (`1289 passed, 1 skipped`, `Fallos: 0`, `exit code 0`; retirada de overrides en `pyproject.toml` diferida a `G-05`).
- [x] **B-11 — Tipado estricto `mypy` en `rag_lab/evaluation/`** (`Estado: DONE`, `c05eef8`) — corregida deuda de tipado `mypy` en `rag_lab/evaluation/e2e_runner.py` con cobertura en `tests/test_evaluation/test_e2e_runner.py`.
- [x] **B-10 — Tipado `mypy` y limpieza de estilo `ruff` en `rag_lab/chunking/`** (`Estado: DONE`, `e987474`) — tipado en `parser.py` y `splitter.py` y limpieza de advertencias `E741`.
- [x] **B-09 — Tipado estricto `mypy` en `rag_lab/verification/`** (`Estado: DONE`, `bb899ed`) — resuelta la deuda de tipado en `rag_lab/verification/pipeline.py` y anotaciones de retorno del subpaquete.
- [x] **B-08 — Tipado estricto `mypy` en `rag_lab/embedding/`** (`Estado: DONE`, `836912b`) — resuelta la deuda de tipado en `rag_lab/embedding/encoder.py`.
- [x] **B-07 — Tipado estricto `mypy` en `rag_lab/cache/`** (`Estado: DONE`, `87a4e47`) — narrowing de conexión SQLite y anotaciones en `rag_lab/cache/query_cache.py`.
- [x] **B-06 — Tipado estricto `mypy` en `rag_lab/performance/`** (`Estado: DONE`, `dd0504c`) — anotaciones completas en `timer.py` y `report.py`.
- [x] **B-05 — Añadir frontmatter YAML canónico al corpus SDMX** (`Estado: DONE`, `d9ea27d`) — cabecera YAML canónica en los documentos de `corpus_referencia/`.
- [x] **B-04 — Alinear `README.md`, `README.es.md` y `README.en.md`** (`Estado: DONE`, `960b053`) — actualizado entorno `conda activate rag`, versión `v1.22` y conteo de tests.
- [x] **B-03 — Alinear documentación técnica en `docs/`** (`Estado: DONE`, `0c25621`) — actualizado `conda activate rag`, retiradas referencias obsoletas a `SparseStore`/`sparse_index.json` y alineado a `v1.22`.
- [x] **B-02 — Sincronizar versión del paquete en `pyproject.toml`** (`Estado: DONE`, `d029c19`) — actualizada versión a `1.22.0`.
- [x] **B-01 — Actualizar nota y comando de F3 en `FEATURE_MAP.md`** (`Estado: DONE`, `74f5580`) — actualizada verificación de F3 a `pytest tests/test_embedding/ -v`.
- [x] **Enrutado de salida CLI en `rag_lab/benchmark/` vía loggers de módulo** — sustituidos `print()` en `calibration.py`, `compare.py` y `report.py` (`87bb82c`).
- [x] **Suite unitaria de embeddings (`tests/test_embedding/test_encoder.py`)** — cobertura de inicialización y batching del encoder (`0151619`).
- [x] **Guardrail `ALLOWED_DIR` con `tests/` permitido por defecto y F3 actualizada** — ajuste en `scripts/check-all.sh` y `FEATURE_MAP.md` (`60f52bb`).
- [x] **Preparación del repo para agentes autónomos (`FEATURE_MAP.md`, `scripts/check-all.sh`, Bloque A, B.1 y B.3 crítico)** — `SyntaxError` en `migrate_to_v2.py`, desacoplamiento de `test_estimate_tokens_conservative_for_emoji`, `import json` en `doc_manager/cli.py`, actualización de `SOURCES_DIR` a `corpus_referencia/`, limpieza de `test_*.py` y `pytest_errors.txt` en raíz, `.env.example`, `ruff` + `mypy` en env `rag` + `pyproject.toml`, `RERANKER_DEVICE` en `cli_chat.py` y `.gitignore` (`50a953d`).
- [x] **Aislamiento de stores de producción en tests y fix de caché F1** — guarda SHA-256 en `tests/conftest.py` y clave de caché representativa en `query_cache.py` (`6b98100`, `eea4bc2`).
- [x] **Cierre P0-C: contrato de propiedad documental** — decisión determinista `CREATE`/`NOOP`/`REPLACE`/`DENY` en `rag_lab/ingest/ownership.py` (`ff0d86d`).
- [x] **Evaluación RAGAS `v1.21` y experimentos Fase 1 + E6 (`v1.22`)** — baseline medido (`faithfulness=0.9123`, `answer_relevancy=0.7624`) y corridas E1, E2, E3, E6 registradas en `data/eval_runs/`.

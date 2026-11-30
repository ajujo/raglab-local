# BACKLOG — RAG-Lab

Tablero vivo único de tareas pendientes para el desarrollo y mantenimiento asistido por agentes autónomos.

- **Entorno Python:** `conda activate rag` (`/Users/ajujo/miniconda3/envs/rag/bin/python`, Python 3.11.18)
- **Mapa de módulos y puntos de entrada:** [FEATURE_MAP.md](FEATURE_MAP.md)
- **Guardrail de verificación por tarea:**
  ```bash
  ALLOWED_DIR=<carpeta_permitida> ./scripts/check-all.sh
  ```
  *(Los cambios dentro de `tests/` están permitidos siempre por defecto junto con `ALLOWED_DIR`.)*

---

## Listo para bots (Ready)

Tareas pequeñas y atómicas (aisladas a una única carpeta/ruta), ordenadas de menor a mayor complejidad.

- [x] **B-01 — Actualizar nota y comando de F3 en `FEATURE_MAP.md`**
  - **ALLOWED_DIR:** `FEATURE_MAP.md`
  - **Objetivo:** Retirar la nota obsoleta que indica que `rag_lab/embedding/` carece de suite unitaria propia (ya existe `tests/test_embedding/test_encoder.py`) y actualizar la verificación de F3 a `pytest tests/test_embedding/ -v`.
  - **Verificación:** `ALLOWED_DIR=FEATURE_MAP.md ./scripts/check-all.sh` y revisar que la sección `F3` muestra `pytest tests/test_embedding/ -v`.

- [x] **B-02 — Sincronizar versión del paquete en `pyproject.toml`**
  - **ALLOWED_DIR:** `pyproject.toml`
  - **Objetivo:** Actualizar `version = "1.5.1"` a `version = "1.22.0"` en `pyproject.toml` para reflejar el estado real de la versión del proyecto.
  - **Verificación:** `ALLOWED_DIR=pyproject.toml ./scripts/check-all.sh` y `python -c "import importlib.metadata as m; print(m.version('rag-lab'))"`.

- [x] **B-03 — Alinear documentación técnica en `docs/`**
  - **ALLOWED_DIR:** `docs`
  - **Objetivo:** Actualizar `docs/PROJECT_STATUS.md`, `docs/ROADMAP.es.md`, `docs/INSTALLATION.es.md`, `docs/INSTALLATION.en.md`, `docs/API_REFERENCE.es.md` y `docs/V1.22_RELEVANCY_PLAN.md`: cambiar `conda activate rag-lab` por `conda activate rag`, retirar referencias obsoletas a `SparseStore`/`storage/sparse_index.json` y actualizar versión y conteo de tests a `v1.22` (P0-C cerrado).
  - **Verificación:** `ALLOWED_DIR=docs ./scripts/check-all.sh` y `grep -rn "conda activate rag-lab\|sparse_index\.json\|SparseStore" docs/PROJECT_STATUS.md docs/ROADMAP.es.md docs/INSTALLATION.es.md docs/INSTALLATION.en.md docs/API_REFERENCE.es.md docs/V1.22_RELEVANCY_PLAN.md` sin coincidencias activas.

- [ ] **B-04 — Alinear `README.md`, `README.es.md` y `README.en.md`**
  - **ALLOWED_DIR:** `README.md,README.es.md,README.en.md`
  - **Objetivo:** Corregir `conda activate rag-lab` por `conda activate rag` y sincronizar la versión actual (`v1.22`) y el conteo de tests en los tres READMEs.
  - **Verificación:** `ALLOWED_DIR=README.md,README.es.md,README.en.md ./scripts/check-all.sh`.

- [ ] **B-05 — Añadir frontmatter YAML canónico al corpus SDMX**
  - **ALLOWED_DIR:** `corpus_referencia`
  - **Objetivo:** Añadir la cabecera YAML canónica (`doc_id`, `domain`, `source_type`, `language`, `version`) a los documentos SDMX en `corpus_referencia/` para habilitar filtrado por metadatos sin afectar el contenido.
  - **Verificación:** `rag-lab docs validate corpus_referencia/Notas_Tecnicas_SDMX_2.1.md --strict`, `rag-lab docs validate corpus_referencia/SDMX_Glossary_Test.md --strict` y `ALLOWED_DIR=corpus_referencia ./scripts/check-all.sh`.

- [x] **B-06 — Tipado estricto `mypy` en `rag_lab/performance/`**
  - **ALLOWED_DIR:** `rag_lab/performance`
  - **Objetivo:** Añadir anotaciones de tipos completas en `timer.py` y `report.py` para eliminar las notas `annotation-unchecked` de `mypy`.
  - **Verificación:** `mypy rag_lab/performance/ --check-untyped-defs`, `pytest tests/test_performance/ -v` y `ALLOWED_DIR=rag_lab/performance ./scripts/check-all.sh`.

- [ ] **B-07 — Tipado estricto `mypy` en `rag_lab/cache/`**
  - **ALLOWED_DIR:** `rag_lab/cache`
  - **Objetivo:** Resolver los errores de `mypy` en `rag_lab/cache/query_cache.py` (anotaciones y narrowing de conexión SQLite) para poder retirar su override en `pyproject.toml`.
  - **Verificación:** `mypy rag_lab/cache/ --follow-imports=silent`, `pytest tests/test_cache/ -v` y `ALLOWED_DIR=rag_lab/cache ./scripts/check-all.sh`.

- [ ] **B-08 — Tipado estricto `mypy` en `rag_lab/embedding/`**
  - **ALLOWED_DIR:** `rag_lab/embedding`
  - **Objetivo:** Resolver la deuda de tipado `mypy` en `rag_lab/embedding/encoder.py` (tipos de modelo cargado, dispositivos y retornos denso/disperso).
  - **Verificación:** `mypy rag_lab/embedding/ --follow-imports=silent`, `pytest tests/test_embedding/ -v` y `ALLOWED_DIR=rag_lab/embedding ./scripts/check-all.sh`.

- [ ] **B-09 — Tipado estricto `mypy` en `rag_lab/verification/`**
  - **ALLOWED_DIR:** `rag_lab/verification`
  - **Objetivo:** Resolver la deuda de tipado `mypy` en `rag_lab/verification/pipeline.py` y verificar anotaciones de retorno en todo el subpaquete.
  - **Verificación:** `mypy rag_lab/verification/ --follow-imports=silent`, `pytest tests/test_verification/ -v` y `ALLOWED_DIR=rag_lab/verification ./scripts/check-all.sh`.

- [ ] **B-10 — Tipado `mypy` y limpieza de estilo `ruff` en `rag_lab/chunking/`**
  - **ALLOWED_DIR:** `rag_lab/chunking`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `parser.py` y `splitter.py` junto con las advertencias de estilo heredadas (`E741` nombres ambiguos como `l`).
  - **Verificación:** `mypy rag_lab/chunking/ --follow-imports=silent`, `pytest tests/test_chunking/ -v` y `ALLOWED_DIR=rag_lab/chunking ./scripts/check-all.sh`.

- [ ] **B-11 — Tipado estricto `mypy` en `rag_lab/evaluation/`**
  - **ALLOWED_DIR:** `rag_lab/evaluation`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `rag_lab/evaluation/e2e_runner.py`.
  - **Verificación:** `mypy rag_lab/evaluation/ --follow-imports=silent`, `pytest tests/test_evaluation/ -v` y `ALLOWED_DIR=rag_lab/evaluation ./scripts/check-all.sh`.

- [ ] **B-12 — Tipado estricto `mypy` en `rag_lab/feedback/`**
  - **ALLOWED_DIR:** `rag_lab/feedback`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `store.py` y `analyze_feedback.py` (narrowing de conexiones SQLite y anotaciones explícitas).
  - **Verificación:** `mypy rag_lab/feedback/ --follow-imports=silent`, `pytest tests/test_feedback/ -v` y `ALLOWED_DIR=rag_lab/feedback ./scripts/check-all.sh`.

- [ ] **B-13 — Tipado estricto `mypy` en `rag_lab/storage/`**
  - **ALLOWED_DIR:** `rag_lab/storage`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `docstore.py`, `fts_store.py`, `metadata_store.py` y `vector_store.py` (manejo explícito de `self._conn` y tipos de retorno).
  - **Verificación:** `mypy rag_lab/storage/ --follow-imports=silent`, `pytest tests/test_storage/ -v` y `ALLOWED_DIR=rag_lab/storage ./scripts/check-all.sh`.

- [ ] **B-14 — Tipado estricto `mypy` en `rag_lab/retrieval/`**
  - **ALLOWED_DIR:** `rag_lab/retrieval`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `hybrid_search.py`, `query_processor.py`, `reranker.py` y `sparse_scorer.py`.
  - **Verificación:** `mypy rag_lab/retrieval/ --follow-imports=silent`, `pytest tests/test_retrieval/ -v` y `ALLOWED_DIR=rag_lab/retrieval ./scripts/check-all.sh`.

- [ ] **B-15 — Tipado estricto `mypy` en `rag_lab/maintenance/`**
  - **ALLOWED_DIR:** `rag_lab/maintenance`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `backfill_sparse.py`, `diagnose.py`, `hnsw_profiles.py`, `migrate_to_v2.py`, `migrate_to_v3.py` y `reconcile.py`.
  - **Verificación:** `mypy rag_lab/maintenance/ --follow-imports=silent`, `pytest tests/test_maintenance/ -v` y `ALLOWED_DIR=rag_lab/maintenance ./scripts/check-all.sh`.

---

## Ideas / Refactors grandes (Requieren grill-me)

Tareas multi-carpeta o decisiones de diseño/producto que deben discutirse con `/grill-me` antes de trocearlas en tareas atómicas.

1. **G-01 — Desacoplar `rag_lab/cli_ingest.py` (1.513 líneas) hacia `rag_lab/ingest/`**
   Separar el parsing Typer/Rich de la preparación paralela y la orquestación transaccional por lotes para facilitar el aislamiento por módulo y las pruebas unitarias sin depender de la capa CLI.

2. **G-02 — Unificar el pipeline de consulta duplicado**
   Consolidar la secuencia `process_query -> encode_chunks -> hybrid_search -> rerank -> build_prompt_plan -> generate_response -> verify_and_score`, hoy duplicada entre `rag_lab/cli.py`, `rag_lab/cli_chat.py` y `rag_lab/evaluation/e2e_runner.py` (y alinear diferencias como `query_cache` o `use_for_sparse` ausentes en `cli_chat.py`).

3. **G-03 — Resolver o deprecar subsistemas legacy paralelos**
   Definir plan de retiro o aislamiento para `rag_lab/doc_manager/` (`storage/doc_manager.db`, paralelo a `cli_docs.py` + `MetadataStore`) y `rag_lab/feedback/feedback_store.py` (`feedback.db`, paralelo a `rag_lab/feedback/store.py` sobre `docstore.sqlite`).

4. **G-04 — Inyección de rutas en runtime y corrección del typo `DOCDSTORE_SQLITE_PATH`**
   Sustituir las constantes de ruta importadas por valor en múltiples módulos (que obligan a 44 monkeypatches en `tests/conftest.py:_PATH_BINDINGS`) por resolución dinámica o configuración inyectable, y renombrar `DOCDSTORE_SQLITE_PATH` → `DOCSTORE_SQLITE_PATH` manteniendo alias temporal de compatibilidad.

5. **G-05 — Endurecimiento global de `ruff` y retirada de overrides de `mypy`**
   Una vez completadas `B-06`–`B-15` (más los entrypoints CLI `cli*.py` y `doctor.py`), retirar `[[tool.mypy.overrides]]` de `pyproject.toml`, eliminar las exclusiones heredadas de `ruff` (`F401`, `F541`, `F841`, `E7xx`) y decidir la adopción global de `ruff format`.

6. **G-06 — Plan `v1.22` Fase 3: elevar `answer_relevancy` (`0.7624` → `≥ 0.85`)**
   Tras descartar E1/E2/E3/E5/E6 en las Fases 1–2 de `docs/V1.22_RELEVANCY_PLAN.md` (manteniendo `faithfulness ≥ 0.88`), diseñar y benchmarkear E8 (clasificador de tipo de query + prompts diferenciados), E9 (few-shot anotados) o E10 (generate + refine).

7. **G-07 — Dataset anotado de benchmark E2E con respuestas esperadas**
   Crear pares `(pregunta, respuesta esperada)` para el corpus SDMX que complementen las métricas reference-free de RAGAS y permitan evaluar completitud y exactitud de extremo a extremo.

8. **G-08 — Feedback como señal de re-ranking *(pospuesto hasta evidencia)***
   Solo abrir si se acumulan `> 50` eventos de feedback con un patrón claro de fallo evitable y un benchmark A/B demuestra mejora neta sin overfitting.

9. **G-09 — Evoluciones de largo plazo y vigilancia de escala *(congeladas salvo señal real)***
   - Reemplazar el scan sparse `O(N)` si el corpus supera `50.000` chunks o la latencia de retrieval excede `2s` (motor con soporte WAND/sparse nativo).
   - Exposición como API REST / multiusuario / autenticación.
   - Abstracción multi-provider de LLMs en la nube.
   - Pipeline auditado de conversión PDF/DOCX/HTML → Markdown limpio (solo si preserva headings, tablas y orden documental).

---

## Completadas (Done)

- [x] **Enrutado de salida CLI en `rag_lab/benchmark/` vía loggers de módulo** — sustituidos `print()` en `calibration.py`, `compare.py` y `report.py` (`87bb82c`).
- [x] **Suite unitaria de embeddings (`tests/test_embedding/test_encoder.py`)** — cobertura de inicialización y batching del encoder (`0151619`).
- [x] **Guardrail `ALLOWED_DIR` con `tests/` permitido por defecto y F3 actualizada** — ajuste en `scripts/check-all.sh` y `FEATURE_MAP.md` (`60f52bb`).
- [x] **Preparación del repo para agentes autónomos (`FEATURE_MAP.md`, `scripts/check-all.sh`, Bloque A, B.1 y B.3 crítico)** — `SyntaxError` en `migrate_to_v2.py`, desacoplamiento de `test_estimate_tokens_conservative_for_emoji`, `import json` en `doc_manager/cli.py`, actualización de `SOURCES_DIR` a `corpus_referencia/`, limpieza de `test_*.py` y `pytest_errors.txt` en raíz, `.env.example`, `ruff` + `mypy` en env `rag` + `pyproject.toml`, `RERANKER_DEVICE` en `cli_chat.py` y `.gitignore` (`50a953d`).
- [x] **Aislamiento de stores de producción en tests y fix de caché F1** — guarda SHA-256 en `tests/conftest.py` y clave de caché representativa en `query_cache.py` (`6b98100`, `eea4bc2`).
- [x] **Cierre P0-C: contrato de propiedad documental** — decisión determinista `CREATE`/`NOOP`/`REPLACE`/`DENY` en `rag_lab/ingest/ownership.py` (`ff0d86d`).
- [x] **Evaluación RAGAS `v1.21` y experimentos Fase 1 + E6 (`v1.22`)** — baseline medido (`faithfulness=0.9123`, `answer_relevancy=0.7624`) y corridas E1, E2, E3, E6 registradas en `data/eval_runs/`.

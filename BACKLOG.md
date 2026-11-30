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

- [x] **B-11 — Tipado estricto `mypy` en `rag_lab/evaluation/`**
  - **Estado:** `TODO`
  - **Rama:** `—` *(usar `feat/B-11` o `bot/B-11`)*
  - **ALLOWED_DIR:** `rag_lab/evaluation`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `rag_lab/evaluation/e2e_runner.py` y retirar su override en `pyproject.toml` si aplica.
  - **Criterios de aceptación:**
    - [ ] `mypy rag_lab/evaluation/ --follow-imports=silent` termina con código `0`.
    - [ ] `pytest tests/test_evaluation/ -v` pasa al 100% en CPU (`exit code 0`).
    - [ ] `ALLOWED_DIR=rag_lab/evaluation ./scripts/check-all.sh` (si está disponible en la rama) termina con código `0`.
  - **Evidencia / Bloqueo:** Pendiente.

- [x] **B-13 — Tipado estricto `mypy` en `rag_lab/storage/`**
  - **Estado:** `READY_FOR_MERGE`
  - **Rama:** `feat/B-13` *(commit `44047a7`)*
  - **ALLOWED_DIR:** `rag_lab/storage`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `docstore.py`, `fts_store.py`, `metadata_store.py` y `vector_store.py` (manejo explícito de `self._conn` y tipos de retorno) y retirar sus overrides en `pyproject.toml` si aplica.
  - **Criterios de aceptación:**
    - [x] `mypy rag_lab/storage/ --follow-imports=silent` termina con código `0`.
    - [x] `pytest tests/test_storage/ -v` pasa al 100% en CPU (`exit code 0`).
    - [x] `ALLOWED_DIR=rag_lab/storage ./scripts/check-all.sh` (si está disponible en la rama) termina con código `0`.
  - **Evidencia / Bloqueo:** Overrides en `pyproject.toml` diferidos a `G-05` para respetar `ALLOWED_DIR=rag_lab/storage`; verificado sin overrides mediante `--config-file /dev/null --no-implicit-optional --check-untyped-defs`. Auditoría `interrogate` sobre `p1-f1-cache-v2..HEAD`: sin hallazgos verificados. Comandos tras la última edición de código y tests:

    | Comando | Salida relevante | Código |
    | --- | --- | --- |
    | `/Users/ajujo/miniconda3/envs/rag/bin/mypy --config-file /dev/null --python-version 3.11 --ignore-missing-imports --no-implicit-optional --check-untyped-defs --warn-unused-ignores --warn-redundant-casts --follow-imports=silent rag_lab/storage/` | `Success: no issues found in 5 source files` | `0` |
    | `/Users/ajujo/miniconda3/envs/rag/bin/mypy --config-file /dev/null --python-version 3.11 --ignore-missing-imports --no-implicit-optional --check-untyped-defs --warn-unused-ignores --warn-redundant-casts rag_lab/storage/` | `Success: no issues found in 5 source files` | `0` |
    | `/Users/ajujo/miniconda3/envs/rag/bin/mypy rag_lab/storage/ --follow-imports=silent` | `Success: no issues found in 5 source files` | `0` |
    | `HF_HOME=/tmp/rag_lab_hf_empty HF_HUB_CACHE=/tmp/rag_lab_hf_empty/hub PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /Users/ajujo/miniconda3/envs/rag/bin/python -B -m pytest --noconftest -p no:cacheprovider tests/test_storage/ -v` | `116 passed in 4.02s` | `0` |
    | `CUDA_VISIBLE_DEVICES="" EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu /Users/ajujo/miniconda3/envs/rag/bin/pytest tests/test_storage/ tests/test_cli/test_store_isolation_guard.py -v` | `128 passed in 5.07s` | `0` |
    | `CUDA_VISIBLE_DEVICES="" EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu /Users/ajujo/miniconda3/envs/rag/bin/pytest tests/test_maintenance/test_reconcile_v2.py tests/test_ingest/test_versioning_p0.py -v` | `22 passed in 5.13s` | `0` |
    | `ALLOWED_DIR=rag_lab/storage ./scripts/check-all.sh` | `[PASS]` alcance, secretos, `compileall`, `ruff check`, `ruff format --check`, `mypy rag_lab` (`86 source files`) y `pytest` (`1298 passed, 1 skipped` en `92.89s`), `Fallos: 0` | `0` |

- [ ] **B-14 — Tipado estricto `mypy` en `rag_lab/retrieval/`**
  - **Estado:** `TODO`
  - **Rama:** `—` *(usar `feat/B-14` o `bot/B-14`)*
  - **ALLOWED_DIR:** `rag_lab/retrieval`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `hybrid_search.py`, `query_processor.py`, `reranker.py` y `sparse_scorer.py` y retirar sus overrides en `pyproject.toml` si aplica.
  - **Criterios de aceptación:**
    - [ ] `mypy rag_lab/retrieval/ --follow-imports=silent` termina con código `0`.
    - [ ] `pytest tests/test_retrieval/ -v` pasa al 100% en CPU (`exit code 0`).
    - [ ] `ALLOWED_DIR=rag_lab/retrieval ./scripts/check-all.sh` (si está disponible en la rama) termina con código `0`.
  - **Evidencia / Bloqueo:** Pendiente.

- [ ] **B-15 — Tipado estricto `mypy` en `rag_lab/maintenance/`**
  - **Estado:** `TODO`
  - **Rama:** `—` *(usar `feat/B-15` o `bot/B-15`)*
  - **ALLOWED_DIR:** `rag_lab/maintenance`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `backfill_sparse.py`, `diagnose.py`, `hnsw_profiles.py`, `migrate_to_v2.py`, `migrate_to_v3.py` y `reconcile.py` y retirar sus overrides en `pyproject.toml` si aplica.
  - **Criterios de aceptación:**
    - [ ] `mypy rag_lab/maintenance/ --follow-imports=silent` termina con código `0`.
    - [ ] `pytest tests/test_maintenance/ -v` pasa al 100% en CPU (`exit code 0`).
    - [ ] `ALLOWED_DIR=rag_lab/maintenance ./scripts/check-all.sh` (si está disponible en la rama) termina con código `0`.
  - **Evidencia / Bloqueo:** Pendiente.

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

- [x] **B-12 — Tipado estricto `mypy` en `rag_lab/feedback/`** (`Estado: DONE`, `2401914`) — narrowing de conexión SQLite y `lastrowid` en `store.py`, `Optional[str]` y `Counter[str]` en `analyze_feedback.py` y `feedback_store.py`, tests offline en `tests/test_feedback/` (`48 passed`), `mypy` sin overrides (`0` errores) y `ALLOWED_DIR=rag_lab/feedback ./scripts/check-all.sh` (`1289 passed, 1 skipped`, `Fallos: 0`, `exit code 0`; retirada de overrides en `pyproject.toml` diferida a `G-05`).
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

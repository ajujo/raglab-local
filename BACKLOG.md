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

### Oleada 3 — Candado de calidad (G-05)

> **Estrategia de paralelización (`G-05`, cero solapamiento de archivos):**
> - **Ronda 1 (paralelo):** `B-29`, `B-32`, `B-33`, `B-34` (OpenBot) + `B-30`, `B-31` (Antigravity Hydrogen)
> - **Ronda 2 (tras merge de `B-29`):** `B-35` (Antigravity Hydrogen)
> - **Ronda 3 (cierre tras merge de `B-29`–`B-35`):** `B-36` (Antigravity Hydrogen)

- [ ] **B-29 — Overload de `hybrid_search` y limpieza `F401` en `retrieval`, `cache`, `storage`, `verification` y `evaluation` (`G-05`, 1/8)**
  - **Estado:** `TODO`
  - **Rama:** `bot/b-29`
  - **ALLOWED_DIR:** `rag_lab/retrieval,rag_lab/cache,rag_lab/storage,rag_lab/verification,rag_lab/evaluation`
  - **Dependencias:** Ninguna (Ronda 1)
  - **Enrutamiento:** `OpenBot (Builder: DeepSeek v4.1 Flash Max)`
  - **Objetivo:** Añadir `@overload` para `_return_stats: Literal[True]` → `tuple[List[dict], _SearchStats]` antes del overload genérico `_return_stats: bool = False` en `rag_lab/retrieval/hybrid_search.py`, y eliminar los 26 avisos `F401` en los 12 archivos afectados de `rag_lab/retrieval/`, `rag_lab/cache/`, `rag_lab/storage/`, `rag_lab/verification/` y `rag_lab/evaluation/`, conservando `QUERY_CACHE_TTL_SECONDS` en `rag_lab/cache/query_cache.py` (usado y parcheado en tests). No modificar `tests/`.
  - **Criterios de aceptación:**
    - `ruff check --isolated --target-version py311 --line-length 120 --select E4,E7,E9,F rag_lab/retrieval rag_lab/cache rag_lab/storage rag_lab/verification rag_lab/evaluation` → `exit code 0`.
    - `mypy --config-file /dev/null --python-version 3.11 --ignore-missing-imports --implicit-optional --no-check-untyped-defs --warn-unused-ignores rag_lab/retrieval rag_lab/cache rag_lab/storage rag_lab/verification rag_lab/evaluation` → `exit code 0` (sin nuevos `# type: ignore`).
    - `pytest tests/test_retrieval/ tests/test_cache/ tests/test_storage/ tests/test_verification/ tests/test_evaluation/ -q` → `exit code 0`.
    - `git diff --name-only` no contiene ningún archivo bajo `tests/`.
    - `ALLOWED_DIR="rag_lab/retrieval,rag_lab/cache,rag_lab/storage,rag_lab/verification,rag_lab/evaluation" ./scripts/check-all.sh` → `Fallos: 0`, `exit code 0`.

- [ ] **B-30 — Tipado `mypy` y limpieza `ruff` en `rag_lab/ingest/` (`G-05`, 2/8)**
  - **Estado:** `READY_FOR_MERGE`
  - **Rama:** `feat/B-30`
  - **ALLOWED_DIR:** `rag_lab/ingest`
  - **Dependencias:** Ninguna (Ronda 1)
  - **Enrutamiento:** `Antigravity (Gemini 4 Hydrogen — sin poteto-mode)`
  - **Objetivo:** Corregir los 5 errores `mypy` en `rag_lab/ingest/transaction.py` (`params: list[Any]`, `self._handle: Optional[VersionHandle] = None`, `__exit__ -> Literal[False]`, narrowing de `self.run_id`) sin añadir `# type: ignore`, y corregir los 2 avisos `ruff` (`E713` en `rag_lab/ingest/cleaner.py`, `F401` en `rag_lab/ingest/transaction.py`). No modificar `tests/`.
  - **Criterios de aceptación:**
    - `ruff check --isolated --target-version py311 --line-length 120 --select E4,E7,E9,F rag_lab/ingest` → `exit code 0`.
    - `mypy --config-file /dev/null --python-version 3.11 --ignore-missing-imports --implicit-optional --no-check-untyped-defs --warn-unused-ignores rag_lab/ingest` → `exit code 0` (sin nuevos `# type: ignore`).
    - `pytest tests/test_ingest/ -v` → `exit code 0`.
    - `git diff --name-only` no contiene ningún archivo bajo `tests/`.
    - `ALLOWED_DIR="rag_lab/ingest" ./scripts/check-all.sh` → `Fallos: 0`, `exit code 0`.
  - **Evidencia:**

    | Verificación | Comando | Salida relevante | Exit code |
    | :--- | :--- | :--- | :---: |
    | `ruff` | `ruff check --isolated --target-version py311 --line-length 120 --select E4,E7,E9,F rag_lab/ingest` | `All checks passed!` | `0` |
    | `mypy` | `mypy --config-file /dev/null --python-version 3.11 --ignore-missing-imports --implicit-optional --no-check-untyped-defs --warn-unused-ignores rag_lab/ingest` | `Success: no issues found in 11 source files` | `0` |
    | `pytest` | `CUDA_VISIBLE_DEVICES="" EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu pytest tests/test_ingest/ -v` | `332 passed in 28.71s` | `0` |
    | `git diff` | `git diff --name-only` | `rag_lab/ingest/cleaner.py`, `rag_lab/ingest/transaction.py` (sin `tests/`) | `0` |
    | `check-all.sh` | `ALLOWED_DIR="rag_lab/ingest" ./scripts/check-all.sh` | `1367 passed, 1 skipped`, `Fallos: 0`, `Advertencias: 0` | `0` |

- [ ] **B-31 — Tipado `mypy` y limpieza `ruff` en entrypoints CLI, `doctor.py` y `logging_config.py` (`G-05`, 3/8)**
  - **Estado:** `READY_FOR_MERGE`
  - **Rama:** `feat/B-31`
  - **ALLOWED_DIR:** `rag_lab/cli.py,rag_lab/cli_docs.py,rag_lab/cli_eval.py,rag_lab/cli_ingest.py,rag_lab/doctor.py,rag_lab/logging_config.py`
  - **Dependencias:** Ninguna (Ronda 1)
  - **Enrutamiento:** `Antigravity (Gemini 4 Hydrogen — sin poteto-mode)`
  - **Objetivo:** Corregir los 17 errores `mypy` y 23 avisos `ruff` en `cli.py`, `cli_docs.py`, `cli_eval.py`, `cli_ingest.py`, `doctor.py` y `logging_config.py`: preservar compatibilidad con mocks en tests (`mock_ds._conn` / `mock_vs._collection`) mediante narrowing local (`conn = ds._conn; if conn is None: raise RuntimeError(...)`) en lugar de sustituir por `ds._require_conn()`, usar `Sequence[tuple[str, ...]]` en `_render_table` de `cli_ingest.py`, tipar `n_errs: int | str` en `cli_eval.py` y `handlers: list[logging.Handler]` en `logging_config.py`, y limpiar `F401`/`F541`/`E741`. No modificar `tests/`.
  - **Criterios de aceptación:**
    - `ruff check --isolated --target-version py311 --line-length 120 --select E4,E7,E9,F rag_lab/cli.py rag_lab/cli_docs.py rag_lab/cli_eval.py rag_lab/cli_ingest.py rag_lab/doctor.py rag_lab/logging_config.py` → `exit code 0`.
    - `mypy --config-file /dev/null --python-version 3.11 --ignore-missing-imports --implicit-optional --no-check-untyped-defs --warn-unused-ignores rag_lab/cli.py rag_lab/cli_docs.py rag_lab/cli_eval.py rag_lab/cli_ingest.py rag_lab/doctor.py rag_lab/logging_config.py` → `exit code 0` (sin nuevos `# type: ignore`).
    - `pytest tests/test_cli/ tests/test_evaluation/test_cli_eval.py -v` → `exit code 0`.
    - `git diff --name-only` no contiene ningún archivo bajo `tests/`.
    - `ALLOWED_DIR="rag_lab/cli.py,rag_lab/cli_docs.py,rag_lab/cli_eval.py,rag_lab/cli_ingest.py,rag_lab/doctor.py,rag_lab/logging_config.py" ./scripts/check-all.sh` → `Fallos: 0`, `exit code 0`.
  - **Evidencia:**

    | Verificación | Comando | Salida relevante | Exit code |
    | :--- | :--- | :--- | :---: |
    | `ruff` | `ruff check --isolated --target-version py311 --line-length 120 --select E4,E7,E9,F rag_lab/cli.py rag_lab/cli_docs.py rag_lab/cli_eval.py rag_lab/cli_ingest.py rag_lab/doctor.py rag_lab/logging_config.py` | `All checks passed!` | `0` |
    | `mypy` | `mypy --config-file /dev/null --python-version 3.11 --ignore-missing-imports --implicit-optional --no-check-untyped-defs --warn-unused-ignores --follow-imports=silent rag_lab/cli.py rag_lab/cli_docs.py rag_lab/cli_eval.py rag_lab/cli_ingest.py rag_lab/doctor.py rag_lab/logging_config.py` | `Success: no issues found in 6 source files` | `0` |
    | `pytest` | `CUDA_VISIBLE_DEVICES="" EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu pytest tests/test_cli/ tests/test_evaluation/test_cli_eval.py -v` | `103 passed, 1 warning in 43.61s` | `0` |
    | `git diff` | `git diff --name-only` | `rag_lab/cli.py`, `rag_lab/cli_docs.py`, `rag_lab/cli_eval.py`, `rag_lab/cli_ingest.py`, `rag_lab/doctor.py`, `rag_lab/logging_config.py` (sin `tests/`) | `0` |
    | `check-all.sh` | `ALLOWED_DIR="rag_lab/cli.py,rag_lab/cli_docs.py,rag_lab/cli_eval.py,rag_lab/cli_ingest.py,rag_lab/doctor.py,rag_lab/logging_config.py" ./scripts/check-all.sh` | `1367 passed, 1 skipped`, `Fallos: 0`, `Advertencias: 0` | `0` |

- [ ] **B-32 — Limpieza `ruff` en `rag_lab/maintenance/` y `scripts/` (`G-05`, 4/8)**
  - **Estado:** `TODO`
  - **Rama:** `bot/b-32`
  - **ALLOWED_DIR:** `rag_lab/maintenance,scripts`
  - **Dependencias:** Ninguna (Ronda 1)
  - **Enrutamiento:** `OpenBot (Builder: DeepSeek v4.1 Flash Max)`
  - **Objetivo:** Eliminar los 28 avisos `ruff` (`F401`, `F541`, `F841`) en `rag_lab/maintenance/` (`diagnose.py`, `hnsw_profiles.py`, `migrate_to_v2.py`, `reconcile.py`) y `scripts/` (`audit_answer_verifier.py`, `ragas_diagnose.py`). No modificar `tests/`.
  - **Criterios de aceptación:**
    - `ruff check --isolated --target-version py311 --line-length 120 --select E4,E7,E9,F rag_lab/maintenance scripts` → `exit code 0`.
    - `mypy --config-file /dev/null --python-version 3.11 --ignore-missing-imports --implicit-optional --no-check-untyped-defs --warn-unused-ignores rag_lab/maintenance` → `exit code 0`.
    - `pytest tests/test_maintenance/ tests/test_cli/test_audit_script.py -v` y `python scripts/audit_answer_verifier.py --dry-run` → `exit code 0`.
    - `git diff --name-only` no contiene ningún archivo bajo `tests/`.
    - `ALLOWED_DIR="rag_lab/maintenance,scripts" ./scripts/check-all.sh` → `Fallos: 0`, `exit code 0`.

- [ ] **B-33 — Limpieza `ruff` en `tests/test_ingest/` (`G-05`, 5/8)**
  - **Estado:** `TODO`
  - **Rama:** `bot/b-33`
  - **ALLOWED_DIR:** `tests/test_ingest`
  - **Dependencias:** Ninguna (Ronda 1)
  - **Enrutamiento:** `OpenBot (Builder: DeepSeek v4.1 Flash Max)`
  - **Objetivo:** Eliminar los 66 avisos `ruff` (`E702`, `F401`, `F841`, `E741`) en los 11 archivos de `tests/test_ingest/`, sustituyendo `try: import yaml` en `tests/test_ingest/test_validation.py:183` por `importlib.util.find_spec("yaml") is not None` para conservar la comprobación de disponibilidad. No tocar archivos fuera de `tests/test_ingest/`.
  - **Criterios de aceptación:**
    - `ruff check --isolated --target-version py311 --line-length 120 --select E4,E7,E9,F tests/test_ingest` → `exit code 0`.
    - `pytest tests/test_ingest/ -q` → `exit code 0`.
    - `git diff --name-only` solo lista archivos bajo `tests/test_ingest/`.
    - `ALLOWED_DIR="tests/test_ingest" ./scripts/check-all.sh` → `Fallos: 0`, `exit code 0`.

- [ ] **B-34 — Limpieza `ruff` en el resto de `tests/` excluyendo `tests/test_ingest/` (`G-05`, 6/8)**
  - **Estado:** `TODO`
  - **Rama:** `bot/b-34`
  - **ALLOWED_DIR:** `tests` *(excluyendo `tests/test_ingest/`)*
  - **Dependencias:** Ninguna (Ronda 1)
  - **Enrutamiento:** `OpenBot (Builder: DeepSeek v4.1 Flash Max)`
  - **Objetivo:** Eliminar los 92 avisos `ruff` (`F401`, `E712`, `F841`, `E741`) en los 35 archivos afectados del resto de `tests/` (`tests/integration/`, `tests/test_benchmark/`, `tests/test_cache/`, `tests/test_cli/`, `tests/test_evaluation/`, `tests/test_feedback/`, `tests/test_maintenance/`, `tests/test_retrieval/`, `tests/test_storage/`, `tests/test_utils/`, `tests/test_verification/`, `tests/test_fase0_regressions.py`). Prohibido editar archivos bajo `tests/test_ingest/`.
  - **Criterios de aceptación:**
    - `ruff check --isolated --target-version py311 --line-length 120 --select E4,E7,E9,F --exclude tests/test_ingest tests` → `exit code 0`.
    - `pytest tests/ --ignore=tests/integration -q` → `exit code 0`.
    - `git diff --name-only` solo lista archivos bajo `tests/` y ningún archivo bajo `tests/test_ingest/`.
    - `ALLOWED_DIR="tests" ./scripts/check-all.sh` → `Fallos: 0`, `exit code 0`.

- [ ] **B-35 — Tipado `mypy` y limpieza `ruff` en `rag_lab/benchmark/` (`G-05`, 7/8)**
  - **Estado:** `TODO`
  - **Rama:** `feat/b-35`
  - **ALLOWED_DIR:** `rag_lab/benchmark`
  - **Dependencias:** `B-29` (Ronda 2, tras merge de `B-29`)
  - **Enrutamiento:** `Antigravity (Gemini 4 Hydrogen — sin poteto-mode)`
  - **Objetivo:** Corregir los 22 errores `mypy` residuales en `rag_lab/benchmark/calibration.py` (separar `dense_raw`/`bm25_raw`, tipar `query_data`/`grid_rows`, narrowing de `self.ds._conn` y `q_sparse`) y `rag_lab/benchmark/runner.py` (narrowing de `self.doc_store._conn`, `_make_cache_key` y `ck`), verificar que `rag_lab/benchmark/pipeline_variants.py` pasa con `0` errores sin `cast` ni `# type: ignore` gracias al `@overload` de `B-29`, y eliminar los 15 avisos `ruff` en `rag_lab/benchmark/`. No modificar `tests/`.
  - **Criterios de aceptación:**
    - `ruff check --isolated --target-version py311 --line-length 120 --select E4,E7,E9,F rag_lab/benchmark` → `exit code 0`.
    - `mypy --config-file /dev/null --python-version 3.11 --ignore-missing-imports --implicit-optional --no-check-untyped-defs --warn-unused-ignores rag_lab/benchmark` → `exit code 0` (sin nuevos `# type: ignore`).
    - `pytest tests/test_benchmark/ -v` → `exit code 0`.
    - `git diff --name-only` no contiene ningún archivo bajo `tests/`.
    - `ALLOWED_DIR="rag_lab/benchmark" ./scripts/check-all.sh` → `Fallos: 0`, `exit code 0`.

- [ ] **B-36 — Cierre `G-05`: retirar overrides de `mypy` y exclusiones de `ruff`, `ruff format` global y `check-all.sh` global (`G-05`, 8/8)**
  - **Estado:** `TODO`
  - **Rama:** `feat/b-36`
  - **ALLOWED_DIR:** `pyproject.toml,scripts/check-all.sh,rag_lab,scripts,tests,BACKLOG.md`
  - **Dependencias:** `B-29`, `B-30`, `B-31`, `B-32`, `B-33`, `B-34`, `B-35` (Ronda 3, tras merge de toda la Oleada 3)
  - **Enrutamiento:** `Antigravity (Gemini 4 Hydrogen — sin poteto-mode)`
  - **Objetivo:** Retirar `[[tool.mypy.overrides]]` y `ignore = [...]` de `[tool.ruff.lint]` en `pyproject.toml`, ejecutar `ruff format rag_lab scripts tests` en un commit dedicado y limpio, actualizar `scripts/check-all.sh` (líneas `187`–`202`) para exigir `ruff format --check rag_lab scripts tests` de forma global en lugar de solo archivos nuevos sin trackear, y marcar `G-05` como `DONE` en `BACKLOG.md`.
  - **Criterios de aceptación:**
    - `pyproject.toml` no contiene `[[tool.mypy.overrides]]` ni `ignore = [...]` bajo `[tool.ruff.lint]`.
    - `ruff check rag_lab scripts tests` → `exit code 0`.
    - `ruff format --check rag_lab scripts tests` → `exit code 0`.
    - `mypy --no-incremental rag_lab` → `exit code 0`.
    - `./scripts/check-all.sh` → `Fallos: 0`, `exit code 0`.
    - `G-05` marcado `[x]` (`Estado: DONE`) en `BACKLOG.md`.

---

## Ideas / Refactors grandes (Requieren grill-me)

Tareas multi-carpeta o decisiones de diseño/producto que deben discutirse con `/grill-me` antes de trocearlas en tareas atómicas.

> **Hoja de ruta aprobada (4 oleadas):** ~~**Oleada 1 (`G-03` → `G-04`)**~~ *(completada `B-16`–`B-21`)* → ~~**Oleada 2 (`G-02` + `G-01`)**~~ *(completada `B-22`–`B-28`)* → **Oleada 3 (`G-05`)** → **Oleada 4 (`G-07` → `G-06`)**. Las siguientes oleadas se trocearán sobre el código real actualizado.

1. [x] **G-01 — Desacoplar `rag_lab/cli_ingest.py` (1.513 líneas) hacia `rag_lab/ingest/`** *(Estado: `DONE`, cerrada en Oleada 2 con `B-26`–`B-28`)*
   Separar el parsing Typer/Rich de la preparación paralela y la orquestación transaccional por lotes para facilitar el aislamiento por módulo y las pruebas unitarias sin depender de la capa CLI.
   - *Decisión aprobada y ejecutada (Oleada 2 — `B-26`–`B-28`):* Extraídos `rag_lab/ingest/preparation.py`, `rag_lab/ingest/manifest.py` y `rag_lab/ingest/pipeline.py` (`IngestEvent`, `run_batch_ingest`, `ingest_single_document`, `resume_or_retry_legacy_runs`), dejando `rag_lab/cli_ingest.py` reducido a `374` líneas como capa fina Typer/Rich sin cambios en comandos ni flags.

2. [x] **G-02 — Unificar el pipeline de consulta duplicado** *(Estado: `DONE`, cerrada en Oleada 2 con `B-22`–`B-25`)*
   Consolidar la secuencia `process_query -> encode_chunks -> hybrid_search -> rerank -> build_prompt_plan -> generate_response -> verify_and_score`, hoy duplicada entre `rag_lab/cli.py`, `rag_lab/cli_chat.py` y `rag_lab/evaluation/e2e_runner.py` (y alinear diferencias como `query_cache` o `use_for_sparse` ausentes en `cli_chat.py`).
   - *Decisión aprobada y ejecutada (Oleada 2, 3A — `B-22`–`B-25`):* Creado motor compartido `rag_lab/query_engine.py` (`run_query`); migrados `cli.py:query()`, `cli_chat.py:ChatSession._run_query()` (con caché activa por defecto, `--no-cache`, `/cache [on|off]`, `use_for_sparse` y `--profile`) y `evaluation/e2e_runner.py` (`use_cache=False`).

3. [x] **G-03 — Resolver o deprecar subsistemas legacy paralelos** *(Estado: `DONE`, cerrada en Oleada 1 con `B-16`–`B-17`)*
   Definir plan de retiro o aislamiento para `rag_lab/doc_manager/` (`storage/doc_manager.db`, paralelo a `cli_docs.py` + `MetadataStore`) y `rag_lab/feedback/feedback_store.py` (`feedback.db`, paralelo a `rag_lab/feedback/store.py` sobre `docstore.sqlite`).
   - *Decisión aprobada y ejecutada (Oleada 1, 1A + 2A — `B-16` y `B-17`):* Eliminado `rag_lab/doc_manager/` conservando solo la lectura de `doc_manager.db` en `migrate_to_v3.py`; unificado el prompt rápido `[s/n]` en `query` y `chat` guardando en `docstore.sqlite` (`FeedbackStore`) y eliminados `feedback_store.py` + `analyze_feedback.py`.

4. [x] **G-04 — Inyección de rutas en runtime y corrección del typo `DOCDSTORE_SQLITE_PATH`** *(Estado: `DONE`, cerrada en Oleada 1 con `B-18`–`B-21`)*
   Sustituir las constantes de ruta importadas por valor en múltiples módulos (que obligan a 44 monkeypatches en `tests/conftest.py:_PATH_BINDINGS`) por resolución dinámica o configuración inyectable, y renombrar `DOCDSTORE_SQLITE_PATH` → `DOCSTORE_SQLITE_PATH` manteniendo alias temporal de compatibilidad.
   - *Decisión aprobada y ejecutada (Oleada 1 — `B-18`–`B-21`):* Resolución dinámica de rutas desde `rag_lab/config.py` en runtime, corregido `DOCDSTORE_SQLITE_PATH` → `DOCSTORE_SQLITE_PATH` manteniendo alias temporal solo en `rag_lab/config.py`, y reducido `_PATH_BINDINGS` en `tests/conftest.py` a 7 entradas sobre `rag_lab.config`.

5. **G-05 — Endurecimiento global de `ruff` y retirada de overrides de `mypy`**
   Una vez completadas `B-06`–`B-15` (más los entrypoints CLI `cli*.py` y `doctor.py`), retirar `[[tool.mypy.overrides]]` de `pyproject.toml`, eliminar las exclusiones heredadas de `ruff` (`F401`, `F541`, `F841`, `E7xx`) y decidir la adopción global de `ruff format`.
   - *Decisión aprobada (Oleada 3):* Decisión técnica asumida — retirar todos los overrides de `mypy` en `pyproject.toml`, activar reglas pendientes de `ruff` y aplicar `ruff format` global en un commit dedicado al cerrar la Oleada 2. *(Troceada en Oleada 3: `B-29`–`B-36`.)*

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

- [x] **B-24 — Migrar `rag_lab/cli_chat.py` al motor compartido + caché (`--no-cache`, `/cache`), `use_for_sparse` y `--profile` (`G-02`, 3/4)** (`Estado: DONE`, `d1699a4`, merge `67e8a13`) — migrado `ChatSession._run_query()` a `run_query(..., cache_namespace="chat", doc_ids=self._get_doc_ids())` manteniendo el retorno de 4 elementos, `_filter_results()` y compatibilidad con `object.__new__(ChatSession)`, activada caché por defecto con `filters={"doc_ids": sorted(active_docs)}`, añadidos `/cache [on|off]`, `--no-cache` en `rag_lab/cli.py`, ayuda/banner actualizados, prevención de contaminación `use_for_sparse=False` y `--profile` por turno (`generate_report()` + `save_report_json()`); actualizados `TestCliChatEncoding` en `tests/test_fase0_regressions.py` y nuevos tests offline en `tests/test_cli/test_chat_commands.py`; verificado con `ruff check` (`All checks passed!`), `pytest tests/test_cli/ tests/test_fase0_regressions.py -v` (`104 passed in 44.34s`), `ALLOWED_DIR="rag_lab/cli_chat.py,rag_lab/cli.py" ./scripts/check-all.sh` (`1367 passed, 1 skipped`, `Fallos: 0`, `exit code 0`) y tras el merge con `pytest tests/test_ingest/test_pipeline.py tests/test_evaluation/test_e2e_runner.py -q` (`31 passed in 0.57s`, `exit code 0`).
- [x] **B-28 — Adelgazar `rag_lab/cli_ingest.py` a capa CLI fina y retirar código muerto pre-P0C (`G-01`, 3/3)** (`Estado: DONE`, `e53e6fd`, merge `08a9409`) — reducido `rag_lab/cli_ingest.py` de `1513` a `374` líneas como capa Typer/Rich fina delegando a `rag_lab.ingest.preparation` y `rag_lab.ingest.pipeline` vía `_render_ingest_event`, eliminadas las 10 funciones muertas pre-P0C y `_norm_path`, preservados los wrappers finos de compatibilidad (`_PrepResult`, `_prepare_no_db`, `_collect_paths`, `_manifest_has_hash`, `_run_batch_ingest`, `_ingest_one`), re-exportadas las APIs en `rag_lab/ingest/__init__.py` y actualizados los 3 patches de `_prepare_no_db` en `tests/test_ingest/test_batch_ingest.py`; verificado con `ruff check` (`All checks passed!`), `pytest tests/test_ingest/ tests/test_storage/test_fts5_idempotency.py tests/test_fase0_regressions.py -v --tb=short` (`358 passed in 27.01s`), `ALLOWED_DIR="rag_lab/cli_ingest.py,rag_lab/ingest/__init__.py" ./scripts/check-all.sh` (`1360 passed, 1 skipped`, `Fallos: 0`, `exit code 0`) y tras el merge con `pytest tests/test_ingest/test_pipeline.py tests/test_evaluation/test_e2e_runner.py -q` (`31 passed in 0.74s`, `exit code 0`).
- [x] **B-23 — Migrar `rag-lab query` en `rag_lab/cli.py` al motor compartido (`G-02`, 2/4)** (`Estado: DONE`, `d5e9f83`, merge `8f88bbd`) — migrado `cli.py:query()` al motor compartido `run_query(..., cache_namespace="cli", raise_on_verification_error=False)` eliminando la secuencia duplicada inline y preservando salida Rich, hints, feedback `[s/n]`, `--profile` y manejo de excepciones; actualizados `_CliHarness` en `tests/test_cli/test_query_cache_modes.py`, `tests/test_cli/test_cli_commands.py` y `tests/test_ingest/test_p0_hardening.py` (`13 passed in 1.26s`, `ruff check` OK), `ALLOWED_DIR="rag_lab/cli.py" ./scripts/check-all.sh` (`1360 passed, 1 skipped`, `Fallos: 0`, `exit code 0`) y tras el merge con `pytest tests/test_ingest/test_pipeline.py tests/test_evaluation/test_e2e_runner.py -q` (`31 passed in 0.56s`, `exit code 0`).
- [x] **B-27 — Extraer orquestación transaccional de ingesta a `rag_lab/ingest/pipeline.py` (`G-01`, 2/3)** (`Estado: DONE`, `b1d8543`, merge `7f6ab4a`) — creado `rag_lab/ingest/pipeline.py` (`IngestEvent`, `run_batch_ingest`, `ingest_single_document`, `resume_or_retry_legacy_runs`, publicación transaccional única y guardia TOCTOU sobre `ownership.evaluate`) sin dependencias de Typer ni Rich y con tests offline en `tests/test_ingest/test_pipeline.py`, verificado con `ruff format --check` + `ruff check` + `mypy rag_lab/ingest` (`0` errores), `pytest tests/test_ingest/ -v` (`332 passed in 28.83s`), `ALLOWED_DIR="rag_lab/ingest" ./scripts/check-all.sh` (`1352 passed, 1 skipped`, `Fallos: 0`, `exit code 0`) y tras el merge con `pytest tests/test_ingest/test_pipeline.py tests/test_evaluation/test_e2e_runner.py -q` (`31 passed in 0.94s`, `exit code 0`).
- [x] **B-25 — Migrar `rag_lab/evaluation/e2e_runner.py` al motor compartido sin caché (`G-02`, 4/4)** (`Estado: DONE`, `9fbb1ac`, merge `173f953`) — migrado `EvalRunner.run_single()` al motor compartido `run_query(..., use_cache=False)` manteniendo el esquema JSONL de `EvalResult` y captura de errores por muestra, con tests offline en `tests/test_evaluation/test_e2e_runner.py`, integrado en `p1-f1-cache-v2` y verificado conjuntamente tras el merge con `pytest tests/test_ingest/test_pipeline.py tests/test_evaluation/test_e2e_runner.py -q` (`31 passed in 0.94s`, `exit code 0`).
- [x] **B-26 — Extraer preparación paralela y utilidades de ingesta a `rag_lab/ingest/preparation.py` y `manifest.py` (`G-01`, 1/3)** (`Estado: DONE`, `1aa00a0`, merge `b001460`) — creados `rag_lab/ingest/preparation.py` y `rag_lab/ingest/manifest.py` con tests offline en `tests/test_ingest/test_preparation.py`, integrados en `p1-f1-cache-v2` y verificados conjuntamente tras el merge con `pytest tests/test_query_engine/ tests/test_ingest/test_preparation.py -q` (`20 passed in 0.49s`, `exit code 0`).
- [x] **B-22 — Crear motor compartido de consulta `rag_lab/query_engine.py` (`G-02`, 1/4)** (`Estado: DONE`, `a7f82fe`, merge `38fd7d3`) — creado `rag_lab/query_engine.py` (`QueryRequest`, `QueryStores`, `QueryResult`, `run_query`) sin dependencias de Typer ni Rich y con 11 tests offline en `tests/test_query_engine/test_query_engine.py`, verificado con `ruff format --check` + `ruff check` + `mypy rag_lab/query_engine.py` (`0` errores), `pytest tests/test_query_engine/ -v` (`11 passed in 0.78s`), `ALLOWED_DIR="rag_lab/query_engine.py" ./scripts/check-all.sh` (`1331 passed, 1 skipped`, `Fallos: 0`, `exit code 0`) y tras el merge con `pytest tests/test_query_engine/ tests/test_ingest/test_preparation.py -q` (`20 passed in 0.49s`, `exit code 0`).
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

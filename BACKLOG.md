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
  - **Estado:** `DONE`
  - **Rama:** `—` *(usar `feat/B-11` o `bot/B-11`)*
  - **ALLOWED_DIR:** `rag_lab/evaluation`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `rag_lab/evaluation/e2e_runner.py` y retirar su override en `pyproject.toml` si aplica.
  - **Criterios de aceptación:**
    - [ ] `mypy rag_lab/evaluation/ --follow-imports=silent` termina con código `0`.
    - [ ] `pytest tests/test_evaluation/ -v` pasa al 100% en CPU (`exit code 0`).
    - [ ] `ALLOWED_DIR=rag_lab/evaluation ./scripts/check-all.sh` (si está disponible en la rama) termina con código `0`.
  - **Evidencia / Bloqueo:** Pendiente.
  - **Enrutamiento:** `OpenBot` | Modelo: `Builder: OpenCode Go / local` | Esfuerzo: `bajo` — Tipado `mypy` aislado en un archivo con tests claros.

- [x] **B-14 — Tipado estricto `mypy` en `rag_lab/retrieval/`**
  - **Estado:** `DONE`
  - **Rama:** `—` *(usar `feat/B-14` o `bot/B-14`)*
  - **ALLOWED_DIR:** `rag_lab/retrieval`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `hybrid_search.py`, `query_processor.py`, `reranker.py` y `sparse_scorer.py` y retirar sus overrides en `pyproject.toml` si aplica.
  - **Criterios de aceptación:**
    - [ ] `mypy rag_lab/retrieval/ --follow-imports=silent` termina con código `0`.
    - [ ] `pytest tests/test_retrieval/ -v` pasa al 100% en CPU (`exit code 0`).
    - [ ] `ALLOWED_DIR=rag_lab/retrieval ./scripts/check-all.sh` (si está disponible en la rama) termina con código `0`.
  - **Evidencia / Bloqueo:** Pendiente.
  - **Enrutamiento:** `OpenBot` | Modelo: `Builder: OpenCode Go / local` | Esfuerzo: `bajo` — Tipado `mypy` mecánico en cuatro archivos, único módulo.

- [x] **B-15 — Tipado estricto `mypy` en `rag_lab/maintenance/`**
  - **Estado:** `DONE`
  - **Rama:** `—` *(usar `feat/B-15` o `bot/B-15`)*
  - **ALLOWED_DIR:** `rag_lab/maintenance`
  - **Objetivo:** Corregir la deuda de tipado `mypy` en `backfill_sparse.py`, `diagnose.py`, `hnsw_profiles.py`, `migrate_to_v2.py`, `migrate_to_v3.py` y `reconcile.py` y retirar sus overrides en `pyproject.toml` si aplica.
  - **Criterios de aceptación:**
    - [ ] `mypy rag_lab/maintenance/ --follow-imports=silent` termina con código `0`.
    - [ ] `pytest tests/test_maintenance/ -v` pasa al 100% en CPU (`exit code 0`).
    - [ ] `ALLOWED_DIR=rag_lab/maintenance ./scripts/check-all.sh` (si está disponible en la rama) termina con código `0`.
  - **Evidencia / Bloqueo:** Pendiente.
  - **Enrutamiento:** `OpenBot` | Modelo: `Builder: OpenCode Go / local` | Esfuerzo: `medio` — Tipado `mypy` mecánico en seis archivos, único módulo.

### Oleada 1 — Limpieza de cimientos (`G-03` + `G-04`)

- [ ] **B-16 — Retirar subsistema legacy `rag_lab/doc_manager/` (`G-03`, 1A)**
  - **Estado:** `TODO`
  - **Rama:** `—` *(usar `feat/B-16` o `bot/B-16`)*
  - **ALLOWED_DIR:** `rag_lab/doc_manager,pyproject.toml,FEATURE_MAP.md,AGENTS.md`
  - **Dependencias / Coordinación:** Puede lanzarse **inmediatamente** (sin dependencias previas).
  - **Objetivo:** Eliminar el paquete `rag_lab/doc_manager/`, sus tests obsoletos (`tests/test_doc_manager/` y los casos de `DocManager` en `tests/test_fase0_regressions.py`), sus 4 entradas en `_PATH_BINDINGS` de `tests/conftest.py` (conservando `_PROD_STORAGE / "doc_manager.db"` y el binding de `migrate_to_v3.py` para lectura de datos legacy si existieran) y sus 2 overrides de `[[tool.mypy.overrides]]` en `pyproject.toml`. Actualizar F10 en `FEATURE_MAP.md` y la referencia en `AGENTS.md`.
  - **Criterios de aceptación:**
    - [ ] `rag_lab/doc_manager/` y `tests/test_doc_manager/` eliminados; `git grep "rag_lab.doc_manager" rag_lab/ tests/ pyproject.toml` devuelve vacío (`exit code 1` sin coincidencias).
    - [ ] `pytest tests/test_cli/test_docs_scope.py tests/test_maintenance/test_migrate_v3.py tests/test_fase0_regressions.py -v` termina con `exit code 0`.
    - [ ] `ALLOWED_DIR="rag_lab/doc_manager,pyproject.toml,FEATURE_MAP.md,AGENTS.md" ./scripts/check-all.sh` termina con `exit code 0`.
  - **Evidencia / Bloqueo:** Pendiente.
  - **Enrutamiento:** `OpenBot` | Modelo: `Builder: OpenCode Go / local` | Esfuerzo: `bajo` — Borrado limpio de un paquete aislado y actualización mecánica de referencias.

- [ ] **B-17 — Unificar feedback rápido `[s/n]` sobre `docstore.sqlite` y retirar `feedback_store.py` (`G-03`, 2A)**
  - **Estado:** `TODO`
  - **Rama:** `—` *(usar `feat/B-17` o `bot/B-17`)*
  - **ALLOWED_DIR:** `rag_lab/feedback,rag_lab/cli.py,rag_lab/cli_chat.py,pyproject.toml,FEATURE_MAP.md,AGENTS.md`
  - **Dependencias / Coordinación:** Esperar al merge de **`B-16`** para evitar conflictos en `pyproject.toml`, `tests/conftest.py`, `FEATURE_MAP.md` y `AGENTS.md`.
  - **Objetivo:** Añadir un helper compartido en `rag_lab/feedback/store.py` (p. ej. `record_response_feedback`) y redirigir el prompt `[s/n]` de `rag_lab/cli.py` y `rag_lab/cli_chat.py` a `FeedbackStore` (`docstore.sqlite`, valores `useful`/`not_useful`, sin migrar datos de prueba de `feedback.db`). Eliminar `rag_lab/feedback/feedback_store.py`, `rag_lab/feedback/analyze_feedback.py`, `tests/test_feedback/test_feedback_store.py`, su entrada en `_PATH_BINDINGS` (`tests/conftest.py`) y el override `rag_lab.feedback.analyze_feedback` en `pyproject.toml`. Añadir tests unitarios offline del nuevo flujo en `tests/test_feedback/` y actualizar F11 en `FEATURE_MAP.md` y `AGENTS.md`.
  - **Criterios de aceptación:**
    - [ ] `rag_lab/feedback/feedback_store.py` y `rag_lab/feedback/analyze_feedback.py` eliminados; `git grep "feedback_store\|analyze_feedback" rag_lab/ tests/ pyproject.toml` devuelve vacío (`exit code 1` sin coincidencias).
    - [ ] `pytest tests/test_feedback/ tests/test_cli/test_cli_commands.py tests/test_cli/test_chat_commands.py -v` termina con `exit code 0`.
    - [ ] `mypy rag_lab/feedback/ --follow-imports=silent` termina con `exit code 0`.
    - [ ] `ALLOWED_DIR="rag_lab/feedback,rag_lab/cli.py,rag_lab/cli_chat.py,pyproject.toml,FEATURE_MAP.md,AGENTS.md" ./scripts/check-all.sh` termina con `exit code 0`.
  - **Evidencia / Bloqueo:** Pendiente.
  - **Enrutamiento:** `Antigravity (/poteto-mode + Gemini 4 Neon High)` — Contrato compartido entre `FeedbackStore`, `cli.py` y `cli_chat.py` preservando el comportamiento del prompt `[s/n]`.

- [ ] **B-18 — Corregir `DOCDSTORE_SQLITE_PATH` → `DOCSTORE_SQLITE_PATH` y resolución dinámica en `rag_lab/config.py` (`G-04`, 1/4)**
  - **Estado:** `READY_FOR_MERGE`
  - **Rama:** `feat/B-18` *(desde `p1-f1-cache-v2`)*
  - **ALLOWED_DIR:** `rag_lab/config.py`
  - **Dependencias / Coordinación:** Puede lanzarse **inmediatamente** en paralelo con `B-16` (solo toca `rag_lab/config.py`).
  - **Objetivo:** Definir `DOCSTORE_SQLITE_PATH` como constante canónica en `rag_lab/config.py` manteniendo `DOCDSTORE_SQLITE_PATH` como alias temporal de compatibilidad, y exponer getters ligeros en runtime (`get_data_dir`, `get_storage_dir`, `get_docstore_path`, `get_vector_store_path`, `get_feedback_db_path`, `get_query_cache_path`) que resuelvan dinámicamente desde `rag_lab.config`. Añadir tests unitarios en `tests/test_utils/` validando alias y monkeypatch dinámico.
  - **Criterios de aceptación:**
    - [x] `python -c "import rag_lab.config as c; assert c.DOCSTORE_SQLITE_PATH == c.DOCDSTORE_SQLITE_PATH"` termina con `exit code 0`.
    - [x] `pytest tests/test_utils/ -v` (incluyendo los nuevos tests de resolución dinámica) termina con `exit code 0`.
    - [x] `mypy rag_lab/config.py --follow-imports=silent` termina con `exit code 0`.
    - [x] `ALLOWED_DIR="rag_lab/config.py" ./scripts/check-all.sh` termina con `exit code 0`.
  - **Evidencia / Bloqueo:**
    - `python -c "import rag_lab.config as c; assert c.DOCSTORE_SQLITE_PATH == c.DOCDSTORE_SQLITE_PATH"` → `exit code 0`.
    - `pytest tests/test_utils/ -v` → `23 passed in 12.14s`, `exit code 0` (incluye 5 tests en `tests/test_utils/test_config_paths.py`).
    - `mypy rag_lab/config.py --follow-imports=silent` → `Success: no issues found in 1 source file`, `exit code 0`.
    - `ALLOWED_DIR="rag_lab/config.py" ./scripts/check-all.sh` → `compileall`, `ruff check`, `ruff format --check`, `mypy rag_lab` (`86 source files`), `pytest` (`1303 passed, 1 skipped`), `Fallos: 0`, `exit code 0`.
  - **Enrutamiento:** `Antigravity (Gemini 4 Hydrogen / esfuerzo medio — sin poteto-mode)` — Define el contrato base de resolución dinámica del que dependen `B-19`, `B-20` y `B-21`.

- [ ] **B-19 — Migrar `storage/`, `cache/`, `feedback/` e `ingest/` a rutas dinámicas (`G-04`, 2/4)**
  - **Estado:** `TODO`
  - **Rama:** `—` *(usar `feat/B-19` o `bot/B-19`)*
  - **ALLOWED_DIR:** `rag_lab/storage,rag_lab/cache,rag_lab/feedback,rag_lab/ingest`
  - **Dependencias / Coordinación:** Esperar al merge de **`B-17` y `B-18`** (depende de los helpers de `B-18` y evita colisión con `B-17` en `rag_lab/feedback/`).
  - **Objetivo:** Sustituir los imports por valor de rutas (`DOCDSTORE_SQLITE_PATH`, `STORAGE_DIR`, `VECTOR_STORE_PATH`, `FEEDBACK_DB_PATH`, `QUERY_CACHE_PATH`, `DATA_DIR`) y los sentinels `_DATA_DIR_AT_IMPORT` por resolución dinámica vía `rag_lab.config` en `rag_lab/storage/{docstore,fts_store,metadata_store,vector_store}.py`, `rag_lab/cache/query_cache.py`, `rag_lab/feedback/store.py` y `rag_lab/ingest/{cleaner,manifest}.py`.
  - **Criterios de aceptación:**
    - [ ] `git grep "DOCDSTORE_SQLITE_PATH\|_DATA_DIR_AT_IMPORT" rag_lab/storage/ rag_lab/cache/ rag_lab/feedback/ rag_lab/ingest/` devuelve vacío (`exit code 1` sin coincidencias).
    - [ ] `pytest tests/test_storage/ tests/test_cache/ tests/test_feedback/ tests/test_ingest/ -v` termina con `exit code 0`.
    - [ ] `ALLOWED_DIR="rag_lab/storage,rag_lab/cache,rag_lab/feedback,rag_lab/ingest" ./scripts/check-all.sh` termina con `exit code 0`.
  - **Evidencia / Bloqueo:** Pendiente.
  - **Enrutamiento:** `OpenBot` | Modelo: `Builder: OpenCode Go / local` | Esfuerzo: `medio` — Sustitución mecánica siguiendo el patrón de `B-18`.

- [ ] **B-20 — Migrar entrypoints CLI, `evaluation/` y `benchmark/` a rutas dinámicas (`G-04`, 3/4)**
  - **Estado:** `TODO`
  - **Rama:** `—` *(usar `feat/B-20` o `bot/B-20`)*
  - **ALLOWED_DIR:** `rag_lab/cli.py,rag_lab/cli_chat.py,rag_lab/cli_docs.py,rag_lab/cli_eval.py,rag_lab/cli_ingest.py,rag_lab/evaluation,rag_lab/benchmark`
  - **Dependencias / Coordinación:** Esperar al merge de **`B-17` y `B-18`** (puede ejecutarse en paralelo con `B-19`).
  - **Objetivo:** Sustituir imports por valor de rutas (`DOCDSTORE_SQLITE_PATH`, `DATA_DIR`, `STORAGE_DIR`, `EVAL_OUTPUT_DIR`, `EVAL_BENCHMARK_QUERIES_PATH`, `DEFAULT_BENCHMARK_YAML`, `_DEFAULT_QUERIES`, `QUERY_CACHE_PATH`) por resolución dinámica derivada de `rag_lab.config` en `cli.py`, `cli_chat.py`, `cli_docs.py`, `cli_eval.py`, `cli_ingest.py`, `rag_lab/evaluation/{config,dataset,ragas_applicability}.py` y `rag_lab/benchmark/{__main__,calibrate,runner}.py`.
  - **Criterios de aceptación:**
    - [ ] `git grep "DOCDSTORE_SQLITE_PATH" rag_lab/cli*.py rag_lab/evaluation/ rag_lab/benchmark/` devuelve vacío (`exit code 1` sin coincidencias).
    - [ ] `pytest tests/test_cli/ tests/test_evaluation/ tests/test_benchmark/ -v` termina con `exit code 0`.
    - [ ] `ALLOWED_DIR="rag_lab/cli.py,rag_lab/cli_chat.py,rag_lab/cli_docs.py,rag_lab/cli_eval.py,rag_lab/cli_ingest.py,rag_lab/evaluation,rag_lab/benchmark" ./scripts/check-all.sh` termina con `exit code 0`.
  - **Evidencia / Bloqueo:** Pendiente.
  - **Enrutamiento:** `OpenBot` | Modelo: `Builder: OpenCode Go / local` | Esfuerzo: `medio` — Sustitución mecánica siguiendo `B-18`.

- [ ] **B-21 — Migrar `rag_lab/maintenance/` a rutas dinámicas y simplificar `_PATH_BINDINGS` en `tests/conftest.py` (`G-04`, 4/4)**
  - **Estado:** `TODO`
  - **Rama:** `—` *(usar `feat/B-21` o `bot/B-21`)*
  - **ALLOWED_DIR:** `rag_lab/maintenance,FEATURE_MAP.md`
  - **Dependencias / Coordinación:** Esperar al cierre de **`B-16`, `B-17`, `B-18`, `B-19` y `B-20`** (cierra `G-04` y la Oleada 1).
  - **Objetivo:** Migrar `rag_lab/maintenance/{backfill_sparse,hnsw_profiles,migrate_to_v2,migrate_to_v3}.py` a resolución dinámica desde `rag_lab.config`, reducir `_PATH_BINDINGS` en `tests/conftest.py` a únicamente las rutas raíz de `rag_lab.config` (manteniendo intacta la guarda SHA-256 de producción), añadir un test en `tests/test_cli/test_store_isolation_guard.py` (o `tests/test_utils/`) que verifique cero referencias residuales a `DOCDSTORE_SQLITE_PATH` fuera del alias en `rag_lab/config.py`, y actualizar la nota de aislamiento en `FEATURE_MAP.md`.
  - **Criterios de aceptación:**
    - [ ] `git grep "DOCDSTORE_SQLITE_PATH" rag_lab/` solo devuelve `rag_lab/config.py` (el alias temporal).
    - [ ] `_PATH_BINDINGS` en `tests/conftest.py` solo parchea atributos de `rag_lab.config` (≤ 7 entradas).
    - [ ] `pytest tests/test_maintenance/ tests/test_cli/test_store_isolation_guard.py -v` termina con `exit code 0`.
    - [ ] `ALLOWED_DIR="rag_lab/maintenance,FEATURE_MAP.md" ./scripts/check-all.sh` termina con `exit code 0`.
  - **Evidencia / Bloqueo:** Pendiente.
  - **Enrutamiento:** `Antigravity (/poteto-mode + Gemini 4 Neon High)` — Simplificación final de `tests/conftest.py` y validación integral del aislamiento SHA-256.

---

## Ideas / Refactors grandes (Requieren grill-me)

Tareas multi-carpeta o decisiones de diseño/producto que deben discutirse con `/grill-me` antes de trocearlas en tareas atómicas.

> **Hoja de ruta aprobada (4 oleadas):** **Oleada 1 (`G-03` → `G-04`)** → **Oleada 2 (`G-02` + `G-01`)** → **Oleada 3 (`G-05`)** → **Oleada 4 (`G-07` → `G-06`)**. Solo la Oleada 1 está troceada en tickets atómicos (`B-16`–`B-21`); las siguientes oleadas se trocearán al cerrar la anterior sobre el código real actualizado.

1. **G-01 — Desacoplar `rag_lab/cli_ingest.py` (1.513 líneas) hacia `rag_lab/ingest/`**
   Separar el parsing Typer/Rich de la preparación paralela y la orquestación transaccional por lotes para facilitar el aislamiento por módulo y las pruebas unitarias sin depender de la capa CLI.
   - *Decisión aprobada (Oleada 2):* Decisión técnica asumida — extraer preparación paralela, orquestación de lotes y resolución de propiedad a `rag_lab/ingest/`, dejando `cli_ingest.py` como capa fina sin cambios en comandos ni flags. *(Trocear al cerrar Oleada 1.)*

2. **G-02 — Unificar el pipeline de consulta duplicado**
   Consolidar la secuencia `process_query -> encode_chunks -> hybrid_search -> rerank -> build_prompt_plan -> generate_response -> verify_and_score`, hoy duplicada entre `rag_lab/cli.py`, `rag_lab/cli_chat.py` y `rag_lab/evaluation/e2e_runner.py` (y alinear diferencias como `query_cache` o `use_for_sparse` ausentes en `cli_chat.py`).
   - *Decisión aprobada (Oleada 2, 3A):* Unificar el pipeline de consulta en un único motor compartido; activar caché de recuperación por defecto también en `chat` (con `--no-cache` y `/cache on|off`), corregir `use_for_sparse` y `--profile` en `chat`, manteniendo `eval run` siempre sin caché. *(Trocear al cerrar Oleada 1.)*

3. **G-03 — Resolver o deprecar subsistemas legacy paralelos**
   Definir plan de retiro o aislamiento para `rag_lab/doc_manager/` (`storage/doc_manager.db`, paralelo a `cli_docs.py` + `MetadataStore`) y `rag_lab/feedback/feedback_store.py` (`feedback.db`, paralelo a `rag_lab/feedback/store.py` sobre `docstore.sqlite`).
   - *Decisión aprobada (Oleada 1, 1A + 2A — troceada en `B-16`–`B-17`):* Eliminar `rag_lab/doc_manager/` conservando solo la lectura de `doc_manager.db` en `migrate_to_v3.py`; mantener el prompt rápido `[s/n]` en `query` y `chat` guardando en `docstore.sqlite` (`FeedbackStore`) sin migrar datos de prueba de `feedback.db`, y eliminar `feedback_store.py` + `analyze_feedback.py`.

4. **G-04 — Inyección de rutas en runtime y corrección del typo `DOCDSTORE_SQLITE_PATH`**
   Sustituir las constantes de ruta importadas por valor en múltiples módulos (que obligan a 44 monkeypatches en `tests/conftest.py:_PATH_BINDINGS`) por resolución dinámica o configuración inyectable, y renombrar `DOCDSTORE_SQLITE_PATH` → `DOCSTORE_SQLITE_PATH` manteniendo alias temporal de compatibilidad.
   - *Decisión aprobada (Oleada 1 — troceada en `B-18`–`B-21`):* Decisión técnica asumida — resolución dinámica de rutas desde `rag_lab/config.py` en runtime, corregir `DOCDSTORE_SQLITE_PATH` → `DOCSTORE_SQLITE_PATH` manteniendo alias temporal, y reducir `_PATH_BINDINGS` en `tests/conftest.py` a solo `rag_lab.config`.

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

- [x] **B-13 — Tipado estricto `mypy` en `rag_lab/storage/`** (`Estado: DONE`, `44047a7`) — narrowing de conexiones SQLite (`_require_conn`/`_ensure_open`) en `docstore.py`, `fts_store.py` y `metadata_store.py`, narrowing de `lastrowid` en `get_or_create_tag()`, tipado ChromaDB en `vector_store.py` sin `# type: ignore`, tests offline en `tests/test_storage/` (`116 passed`), F4 (`128 passed`), `mypy` estricto sin overrides (`0` errores) y `ALLOWED_DIR=rag_lab/storage ./scripts/check-all.sh` (`1298 passed, 1 skipped`, `Fallos: 0`, `exit code 0`; retirada de overrides en `pyproject.toml` diferida a `G-05`).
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

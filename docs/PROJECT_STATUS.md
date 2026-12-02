# RAG-Lab — Estado del Proyecto

- **Versión actual** v1.22
- **Estado** Estable, apto para uso real controlado
- **P0-C** Cerrado el 2026-10-30 con dictamen favorable de revisión independiente. [Informe de cierre](P0C_CIERRE.md)

---

## Resumen ejecutivo

RAG-Lab es un sistema RAG (Retrieval-Augmented Generation) en producción local para
consultar documentación técnica SDMX en Markdown. A partir de v1.18.1 el sistema está
completo para uso real controlado: retrieval híbrido calibrado, verificador de citas
activo, capa de confianza auditada E2E, y feedback recogido (pero no usado aún para
re-ranking, por decisión explícita).

No se abren nuevas funcionalidades hasta que el uso real genere problemas concretos
que justifiquen nuevas fases.

---

## Corpus actual

| Documento | Chunks | Sparse | Embedding model |
|-----------|--------|--------|----------------|
| Notas_Tecnicas_SDMX_2.1 | 115 | ✓ | BAAI/bge-m3 v2024-09 |
| SDMX-Training-introduction-2015 | 18 | ✓ | BAAI/bge-m3 v2024-09 |
| SDMX_2-1_User_Guide_6 | 197 | ✓ | BAAI/bge-m3 v2024-09 |
| SDMX_Glossary | 277 | ✓ | BAAI/bge-m3 v2024-09 |
| SDMX_Glossary_Test | 3 | ✓ | BAAI/bge-m3 v2024-09 |
| **Total** | **610** | **100%** | |

El cierre P0-C verificó la coherencia de los 610 chunks entre ChromaDB y DocStore.
DocStore guarda el texto, los metadatos y los vectores dispersos (BLOB) en
`storage/docstore.sqlite`, donde también reside el índice FTS5.

---

## Retrieval activo

| Componente | Configuración | Estado |
|-----------|---------------|--------|
| Embedding | BAAI/bge-m3 (dense + sparse) | activo |
| Dense search | ChromaDB cosine, HNSW M=16 ef=100 | activo |
| BM25 | FTS5 SQLite | activo |
| Sparse | BGE-M3 sparse vectors (SQLite BLOB, `sparse_scorer.py`) | activo |
| Fusión | RRF (k=60), top_k=50 candidates | activo |
| Diversidad | MMR post-RRF | activo |
| Reranker | BAAI/bge-reranker-v2-m3, heading context | activo |
| HyDE | implementado | **desactivado** (`HYDE_ENABLED=False`) |
| Query rewriting | implementado | **desactivado** por defecto |
| Query variants | implementado | **desactivados** por defecto |

---

## Verificador de respuestas y citas (v1.18+)

| Capa | Estado |
|------|--------|
| Citation verifier | activo — regex `[[N] Fuente: … | Sección: … | Líneas: …]`, VALID/PARTIAL/INVALID |
| Consistency check | activo — segundo LLM call, detección de hallucinations |
| Scoring | activo — citation 35% + retrieval 30% + consistency 25% + coverage 10% |
| `evidence_map` | disponible — `VerificationResult.evidence_map` (computed property) |
| `format_verification_block(verbose=True)` | disponible — trazabilidad por cita |

Auditoría E2E v1.18.1: **10/10 PASS** (3 easy, 3 technical, 2 Spanish, 1 ambiguous,
1 out-of-corpus). Informe: `data/audits/v1.18.1_answer_verifier_e2e.json`.

---

## Benchmark de referencia (v1.11)

Suite: `official`, variante `full`, 65 queries, no-cache.

| Métrica | Valor |
|---------|-------|
| R@5 | 0.821 |
| R@10 | 0.896 |
| R@30 | 0.978 |
| MRR | 0.939 |
| nDCG@10 | 0.837 |
| P50ms | ~250 |

Resultados guardados en `data/baselines/v1.11_official_full_eval.json`.

---

## Feedback

| Aspecto | Estado |
|---------|--------|
| Recogida | activa — `FeedbackStore`, SQLite, 8 tipos de evento |
| Análisis | `python -m rag_lab.feedback.analyze_feedback` |
| Uso como señal | **NO activo** — recogida pero sin efecto sobre ranking |

El feedback acumulado servirá de base para decisiones de re-ranking cuando haya
suficiente volumen y análisis real. Ver sección "Qué NO está activado".

---

## Tests

La suite rápida de `./scripts/check-all.sh`, ejecutada en Conda `rag` sin conexión al
servidor LLM, obtuvo **1282 pruebas aprobadas, 1 omitida y 0 fallos**. La prueba omitida
requiere el servidor LLM. El chequeo excluye `tests/integration/`.

| Subconjunto | Aprobadas | Omitidas |
|-------------|-----------|----------|
| `tests/test_verification/` | 56 | 0 |
| `tests/test_ingest/test_frontmatter_contract.py` | 52 | 0 |
| `tests/test_cli/test_audit_script.py` | 21 | 0 |
| `tests/test_cli/test_store_isolation_guard.py` | 12 | 0 |

---

## Qué NO está activado todavía

Las siguientes funcionalidades están **explícitamente congeladas** hasta nueva orden:

1. **Feedback como señal de re-ranking.**  
   El `FeedbackStore` recoge eventos, pero ningún componente del pipeline consulta
   ese feedback para modificar scores o ranking. Activar esto requiere un benchmark
   A/B completo antes de mergearlo.

2. **Ingesta directa de PDF, DOCX, HTML.**  
   No existen loaders para estos formatos. Toda ingesta debe pasar por Markdown limpio
   y validado. Añadir loaders requiere análisis de calidad de la extracción (heading
   structure, tables, formulas) antes de tocar el chunker.

3. **Cualquier automatismo que modifique el ranking basándose en feedback.**  
   Boost/penalización por `query_hash` match, clustering de feedback, etc.
   Ninguno de estos mecanismos está implementado ni parcialmente activo.

4. **Cualquier loader que ingeste documentos sin pasar antes por Markdown limpio y
   validado.** El gate de calidad (`--strict`) debe ejecutarse antes de ingestar.

5. **HyDE activado por defecto.**  
   HyDE está implementado y funciona, pero los benchmarks mostraron R@5 -0.038 y
   latencia ×12.5 respecto al baseline. Queda disponible vía `--hyde` para casos
   concretos donde se justifique.

6. **Query rewriting / query variants por defecto.**  
   Ambos disponibles vía flags (`--rewrite`, `QUERY_VARIANT_*`), pero desactivados
   en producción hasta que haya un caso de uso que justifique la latencia adicional.

---

## Protocolo de uso real controlado

### Añadir un documento nuevo

```bash
# 1. Validar calidad del Markdown antes de ingestar
rag-lab docs validate path/to/doc.md --strict

# 2. Previsualizar la estructura de chunks resultante
rag-lab docs preview-chunks path/to/doc.md

# 3. Añadir al catálogo de documentos
rag-lab docs add path/to/doc.md --tag sdmx

# 4. Ingestar
python -m rag_lab.cli ingest --doc path/to/doc.md

# 5. Verificar integridad después del ingesto
rag-lab doctor
rag-lab reconcile --check
```

### Después de cualquier cambio en stores o configuración

```bash
rag-lab doctor          # health check completo
rag-lab reconcile --check   # confirmar DocStore=ChromaDB=FTS5=Sparse
```

### Registrar feedback cuando una respuesta falle

```bash
# Feedback sobre un chunk concreto (chunk_id visible en el bloque de verificación)
rag-lab feedback add --chunk-id <id> --type wrong_doc
rag-lab feedback add --chunk-id <id> --type bad_citation

# Ver estadísticas acumuladas
rag-lab feedback stats
python -m rag_lab.feedback.analyze_feedback
```

### Auditar la capa de verificación periódicamente

```bash
python scripts/audit_answer_verifier.py --suite answer_e2e
```

### Antes de cualquier cambio en retrieval

```bash
# 1. Ejecutar benchmark de referencia
rag-lab benchmark run --suite official --variants full --no-cache

# 2. Aplicar el cambio

# 3. Ejecutar benchmark de nuevo
rag-lab benchmark run --suite official --variants full --no-cache

# 4. Comparar. Aceptar solo si Δ ≥ 0 en R@5, MRR y nDCG@10.
```

### Nunca hacer

- Ingestar PDF/DOCX/HTML directamente sin conversión a Markdown limpio.
- Activar feedback como señal de re-ranking sin benchmark A/B previo.
- Modificar pesos RRF/MMR/scoring sin documentar el baseline antes.
- Ignorar warnings del verificador de citas en producción.

---

## Documentación de referencia

| Documento | Descripción |
|-----------|-------------|
| [docs/FRONTMATTER.es.md](FRONTMATTER.es.md) | Contrato canónico de frontmatter — campos, tags derivados, validación, filtros |
| [docs/OPERATIONS.es.md](OPERATIONS.es.md) | Guía operativa — comandos, diagnóstico, mantenimiento |
| [docs/BENCHMARKS.en.md](BENCHMARKS.en.md) | Histórico de benchmarks y baseline activo |
| [docs/ANSWER_VERIFICATION.md](ANSWER_VERIFICATION.md) | Verificador de citas y consistencia |

---

## Historial de versiones relevante

| Versión | Cambio principal |
|---------|-----------------|
| v1.22 | Cierre P0-C y contrato de propiedad documental (`CREATE`, `NOOP`, `REPLACE`, `DENY`) |
| v1.19.1 | Documentación canónica frontmatter — `docs/FRONTMATTER.es.md`, tabla de códigos en OPERATIONS.es.md |
| v1.19 | Frontmatter metadata contract — doc_id, domain, source_type, language, version, tags |
| v1.18.2 | Retiro del índice disperso en JSON. Los vectores dispersos se almacenan en columnas BLOB de SQLite. |
| v1.18.1 | E2E audit verificador citas — 10/10 PASS; script + docs |
| v1.18 | Verification hardening — 4 bugs, evidence_map, verbose trace, prompt hardening |
| v1.17 | Release candidate audit — guard tests, docs, smoke E2E |
| v1.16.3 | `--repair-metadata`, `benchmark run` alias, diagnose metadata display |
| v1.16.2 | Exponer doctor/benchmark/reconcile/diagnose en CLI (`rag-lab <cmd>`) |
| v1.16.1 | FTS5 idempotency fix (DELETE-then-INSERT) |
| v1.16 | Parallel + resumable ingest (`--workers N`) |
| v1.15 | Feedback capture (recogida, sin efecto en ranking) |
| v1.14.1 | Cache metadata invalidation (tags + deletes invalidan caché) |
| v1.14 | Caché persistente de retrieval/reranking (SQLite, TTL 7 días) |
| v1.13.1 | Fix HNSW false mismatch warning |
| v1.13 | HNSW configurable, perfiles de benchmark |
| v1.12 | HyDE + query rewriter (implementados, HyDE desactivado por benchmark) |
| v1.11 | Query variants cleanup — **baseline activo de CI** |
| v1.10 | Reranker structural context (heading path prefix) |

---

## Versión y cierre v1.22

- **Cierre `v1.22` (`G-01`–`G-07`, `B-45`–`B-47`):** Completado el desacoplamiento de `cli_ingest.py`, la unificación en `query_engine.py`, el endurecimiento global de `ruff`/`mypy`, la evaluación con referencia (`n=24`) y la consolidación `G-06` (`Control-A`, `LLM_CONTEXT_WINDOW=32768`, `8.00/8` chunks): `answer_relevancy_applicable = 0.9532` (`0/55` ceros), `faithfulness_applicable = 0.9348`, `context_recall = 0.5937`, `context_precision = 0.7116`, `answer_correctness = 0.5911` y `no_answer_correctness = 1.000` (`3/3`).

## Validación operativa y mejoras a corto plazo (post-v1.22)

1. **Validación de inferencia acelerada en GPU dedicada:** ejecutar en RTX 5090 / Arch Linux con `Qwen3.8-27B Q6` para medir la caída de latencia frente a Mac Studio FP16 y verificar el `trust_score` real tras `B-46`.
2. **Calibración opcional de `LLM_TOKENIZER_MODEL` en `.env`:** obtener en `prompt_tokens` el conteo exacto de tokens del modelo en lugar de la cota conservadora por bytes UTF-8.
3. **Higiene del repositorio Git:** limpieza y archivo de ramas históricas previas a `v1.22`.
4. **Evolución v2 a corto plazo:** exposición de `rag-lab` como servidor **MCP** o API REST ligera para integración directa con Open WebUI, Claude Code y flujos diarios de normalización estadística (ISTAC), además de ampliación controlada del corpus.

---

## Próximo trabajo recomendado

**Recomendación:** pausa activa de desarrollo de features. Usar el sistema en producción
real, observar fallos, recoger feedback, y dejar que los problemas reales dicten la
siguiente fase.

Señales que justificarían una nueva iteración:

- Feedback acumulado suficiente (>50 eventos) con patrón claro de fallos evitables.
- Corpus nuevo (documento real a ingestar) que revele un problema de chunking o calidad.
- Una pregunta de usuario que el sistema falle sistemáticamente con HIGH confidence
  (falso positivo del verificador).

Hasta entonces: usar, observar, registrar feedback.

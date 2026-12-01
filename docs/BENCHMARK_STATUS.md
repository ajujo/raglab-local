# RAG-Lab — Estado del sistema y benchmark

Informe actualizable del estado de calidad del sistema. Actualizar tras cada versión
que cambie el pipeline de retrieval, generación o verificación.

---

## Versión actual

**v1.22** · 2026-12-01 · 1400 tests unitarios · corpus: 581 chunks SDMX en ChromaDB

---

## Resultados de benchmark

### Retrieval (benchmark propio, reference-based)

Suite oficial, **62 queries** (v1.21.1: q039/q041/q042 movidas a `suite: negative`),
variante `full`, sin caché. Baseline comparativo: v1.11 (65 queries).

| Métrica | v1.21.1 (62q) | v1.11 ref (65q) | Interpretación |
|---------|--------------|-----------------|----------------|
| R@5 | **0.812** | 0.821 | El 81% de las queries tienen el documento relevante en los 5 primeros chunks |
| R@10 | **0.891** | 0.896 | El 89% lo tienen en los 10 primeros |
| R@30 | **0.977** | 0.978 | El 98% lo tienen en los 30 primeros |
| MRR | **0.944** | 0.939 | El documento relevante aparece de media en la posición 1.06 |
| nDCG@10 | **0.839** | 0.837 | Calidad ordenada de los 10 primeros resultados |

Las diferencias vs. v1.11 son estadísticamente insignificantes — el cambio de
65 → 62 queries elimina 3 queries sin `doc_relevance`, no un cambio de calidad.

### Calidad de respuesta (RAGAS, reference-free)

- `v1.21` / `v1.21.1`: 65 queries (55 aplicables), generador `Qwen3.6-27B`, juez `deepseek/deepseek-v4-flash`.
- `v1.22`: 62 queries oficiales (55 aplicables), generador `mtplx-qwen38-27b-optimized-quality-fp16` (`LLM_CONTEXT_WINDOW=8192`, promedio `2.63/8` chunks en prompt), juez `deepseek/deepseek-v4.1-flash`.

| Métrica | v1.21 (raw) | v1.21 eval (clean) | v1.21.1 applicable (55q) | v1.22 all (62q) | v1.22 applicable (55q) | Señal (`v1.22`) |
|---------|-------------|---------------------|--------------------------|-----------------|------------------------|-----------------|
| `faithfulness` | 0.9123 | 0.9296 | 0.9659 | 0.8566 | **0.8917** | Sólido en aplicables; cae bajo recorte de presupuesto (`2.63/8` chunks). |
| `answer_relevancy (all)` | 0.7624 | 0.7775 | 0.7676 | 0.7417 | — | Comparación histórica cross-version. |
| `answer_relevancy (applicable)` | — | — | 0.8529 | — | **0.8017** | Métrica principal. Baja frente a v1.21.1 tras cambio de modelo/juez y recorte de contexto. |

**Métrica principal recomendada (`v1.22`): `answer_relevancy_applicable = 0.8017`** (55 queries aplicables).

### Calidad de respuesta con referencia (RAGAS reference-based, n=24)

Medido sobre las 24 queries oficiales anotadas con `expected_answer` (`19` EN, `5` ES) usando `scripts/ragas_eval.py --metrics auto` y juez `deepseek/deepseek-v4.1-flash` (`data/eval_runs/v1.22_reference_baseline_ragas.json`).

| Métrica | Global (24q) | EN (19q) | ES (5q) | Interpretación |
|---------|--------------|----------|---------|----------------|
| `answer_correctness` | **0.5040** | 0.4911 | 0.5532 | Factualidad (0.75) + similitud semántica (0.25) vs `expected_answer`. |
| `context_recall` | **0.2986** | 0.2982 | 0.3000 | Fracción de sentencias de referencia cubiertas por los chunks entregados al LLM. |
| `context_precision` | **0.7083** | 0.6842 | 0.8000 | El ranking del retriever coloca chunks relevantes arriba, aunque entren pocos al prompt. |

Desglose por categoría (`n=24`):

| Categoría | n | `answer_correctness` | `context_recall` | `context_precision` |
|-----------|---:|---------------------:|-----------------:|--------------------:|
| `acronym_or_exact_term` | 2 | 0.6815 | 0.5000 | 1.0000 |
| `regression_known_hard` | 1 | 0.6752 | 0.6667 | 1.0000 |
| `glossary_definition` | 6 | 0.6062 | 0.3056 | 0.9167 |
| `cross_lingual_es_en` | 5 | 0.5532 | 0.3000 | 0.8000 |
| `technical_standard` | 7 | 0.4140 | 0.3095 | 0.5714 |
| `table_or_structured_reference` | 1 | 0.3420 | 0.0000 | 0.5000 |
| `multi_chunk_same_doc` | 1 | 0.3011 | 0.0000 | 0.0000 |
| `multi_doc_synthesis` | 1 | 0.1147 | 0.0000 | 0.0000 |

> **Nota sobre `context_recall = 0.2986` bajo `LLM_CONTEXT_WINDOW=8192`:** el presupuesto de prompt recorta `rerank_top_k=8` a una media de `2.63` chunks incluidos en `contexts` (`EvalRunner` registra solo los chunks entregados al generador). Es la fotografía real previa a `G-06` sin modificar `LLM_CONTEXT_WINDOW`.

### Abstención ante preguntas no respondibles (no_answer_correctness)

`suite: negative`, 3 queries (q039, q041, q042). Medido con `rag-lab eval run --suite negative`
+ heurístico `is_abstention()` (patrones de abstención en español e inglés + trust_score < 0.25).

| Métrica | v1.21.1 |
|---------|---------|
| `no_answer_correctness` | **1.000** (3/3) |

Las 3 queries obtienen como respuesta "No encuentro esta información en los documentos
proporcionados." — el pipeline abstiene correctamente ante preguntas cuya respuesta está
ausente del corpus. Esta es la conducta deseada: **no fabricar una respuesta cuando no hay
información fiable**. Trust scores: q039=0.96, q041=0.56, q042=0.66 (el sistema de
verificación detecta ausencia de citas y reduce la confianza en q041 y q042).

La métrica global (all) sigue siendo útil para comparaciones históricas, pero las 10 queries
clasificadas como no aplicables (`answer_relevancy_applicable: false` en `benchmark_queries.yaml`)
tienen causas estructurales que las hacen no evaluables con RAGAS:
- q039, q041, q042: `answer_not_present_in_current_corpus` — movidas a `suite: negative`; abstención correcta es la respuesta esperada
- q048, q050: `ambiguity_test` — diseñadas para ser polisémicas
- q013, q032, q038, q054, q065: `meta_synthesis` / `ragas_evaluator_limitation`

Ver RAGAS_USAGE.md §"Applicability reporting" y §"Suite negative" para el desglose completo.

### Pipeline interno (auto-evaluación)

| Métrica | v1.21 (65q) | v1.22 (62q) |
|---------|-------------|-------------|
| avg trust_score | 0.909 | 0.845 |
| HIGH | 61 / 65 (94%) | 56 / 62 (90%) |
| MEDIUM | 4 / 65 (6%) | 6 / 62 (10%) |
| LOW | 0 / 65 (0%) | 0 / 62 (0%) |
| avg latencia E2E | 6 209 ms | 19 446 ms |
| p50 latencia | 5 594 ms | 19 856 ms |
| p95 latencia | 10 259 ms | 25 589 ms |
| errores | — | 0 |

---

## Diagnóstico — puntos fuertes y débiles

### Puntos fuertes

**Retrieval de alta calidad.** R@5=0.821 y MRR=0.939 sobre un corpus técnico
especializado son números competitivos. La arquitectura dense+sparse+reranking con RRF
está bien calibrada para la especificidad del corpus SDMX.

**Bajo nivel de alucinación.** `faithfulness=0.91` confirma que el LLM se ciñe a los
contextos recuperados. Para un corpus técnico donde una afirmación incorrecta tiene
consecuencias reales (implementaciones de estándares), esto es la métrica más crítica.

**Trust score interno consistente con evaluación externa.** El avg trust_score interno
(0.909) y la faithfulness externa (0.912) van en la misma dirección, lo que valida el
sistema de verificación propio del pipeline.

### Puntos débiles

**`answer_relevancy=0.78` es el talón de Aquiles (con diagnóstico acotado).**
La distribución es bimodal — 54 queries tienen score >0.85 (media 0.906), pero
11 outliers con score=0.000 hunden la media global a 0.78. Las causas son cuatro:
corpus incompleto (3 queries), diseño por polisemia (2 queries), incompatibilidad
RAGAS con preguntas meta (5 queries), y contaminación por citas (1 query, ya corregida
con `answer_for_eval`). El problema real de generación afecta a un subconjunto acotado,
no al 24% de las queries.

**Latencia p95=10s inaceptable para uso interactivo.** El modelo Qwen3.6-27B con
razonamiento interno añade 3–8 s antes de generar la respuesta visible. Tolerable para
consultas técnicas esporádicas; problemático para uso fluido o demos.

---

## Umbrales de referencia por caso de uso

| Métrica | Uso propio / investigación | Producto interno empresa | Producto externo / SaaS |
|---------|---------------------------|--------------------------|-------------------------|
| `faithfulness` | >0.80 | >0.88 | >0.92 |
| `answer_relevancy` | >0.70 | >0.80 | >0.88 |
| R@5 | >0.70 | >0.80 | >0.85 |
| Latencia p95 | <30s | <5s | <2s |

**Estado actual (v1.22, applicable subset n=55 / reference subset n=24):**
- Uso propio / investigación: cumple `faithfulness` (`0.892 > 0.80`), `answer_relevancy` (`0.802 > 0.70`) y `R@5` (`0.812 > 0.70`).
- Producto interno empresa: `faithfulness` OK (`0.892 > 0.88`), retrieval OK (`0.812 > 0.80`), `answer_relevancy` en el umbral (`0.802 vs 0.80`), latencia p95 fuera de umbral (`25.6s vs 5s`).
- Producto externo: `answer_relevancy` (`0.802 vs 0.88`), `context_recall` (`0.299`) y latencia (`25.6s vs 2s`) requieren trabajo antes de producción externa (`G-06`).

---

## Hoja de ruta hacia mejores métricas

### Mejorar answer_relevancy (0.76 → >0.85) — alta prioridad

**Causa probable:** el prompt del sistema es demasiado amplio o el LLM recibe 8 chunks
de contexto con información periférica que lo anima a responder de forma general.

**Experimentos sugeridos (coste: 1–2 tardes cada uno):**

1. **Reducir `RERANK_TOP_K` de 8 a 4.** Menos contexto = respuesta más focalizada.
   Riesgo bajo si R@5 se mantiene. Medir con `rag-lab eval run` + `ragas_eval.py`.

2. **Prompt más directivo.** Añadir instrucción explícita en el system prompt:
   *"Responde SOLO y directamente a la pregunta formulada. No añadas contexto general
   no solicitado."* Coste: 0 código, solo un cambio en `prompt_builder.py`.

3. **Query rewriting activado.** Ya implementado (`--rewrite`), sin benchmark oficial.
   Podría mejorar la recuperación de chunks más específicos. Medir con benchmark.

### Reducir latencia (p95=10s → <5s) — media prioridad

Ver sección "Análisis del servidor LLM" más abajo.

### Métricas con ground truth (completado en v1.22 / G-07)

Dataset de 24 queries anotadas (`expected_answer` + `expected_answer_sources`) integrado en
`data/benchmark_queries.yaml` y conectado en `scripts/ragas_eval.py --metrics auto`. La línea base
`v1.22` fija `answer_correctness = 0.5040`, `context_recall = 0.2986` y `context_precision = 0.7083`.

---

## Análisis del servidor LLM y latencia

### Configuración actual

```bash
vllm serve "sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP" \
  --max-model-len 80000 \
  --gpu-memory-utilization 0.75 \
  --attention-backend flashinfer \
  --performance-mode interactivity \
  --language-model-only \
  --kv-cache-dtype fp8_e4m3 \
  --max-num-seqs 2 \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-prefix-caching \
  --host 0.0.0.0 --port 8000
```

### Lo que ya está bien optimizado

- `--performance-mode interactivity` — prioriza TTFT (time-to-first-token)
- `--enable_thinking: false` — desactiva el razonamiento interno (correcto, ya viene del config)
- `--kv-cache-dtype fp8_e4m3` — KV cache comprimido, más contexto con menos VRAM
- `--speculative-config mtp 3 tokens` — decodificación especulativa, +20–40% throughput
- `--enable-prefix-caching` — reutiliza el prefijo del system prompt entre queries
- `--attention-backend flashinfer` — atención más rápida que la implementación base

### Causa real de la latencia alta

Con todas esas optimizaciones y p95=10s, el cuello de botella es el **tamaño del modelo**.
Un 27B NVFP4 genera ~25–40 tokens/s en RTX 5090. Una respuesta RAG típica tiene 200–400 tokens → 5–10 s de generación pura. No hay configuración vLLM que cambie eso sin cambiar el modelo.

### Opciones para reducir latencia

**Opción A — Modelo más pequeño (recomendado para probar)**

Un modelo 8B-9B en FP16 o NVFP4 generaría ~80–120 tokens/s en RTX 5090 → 2–4 s p95.
El VRAM liberado (~20 GB) permitiría aumentar `--gpu-memory-utilization` y el batch size.

Candidatos razonables:
- `Qwen3-8B` — misma familia, instruction-tuned, buen razonamiento técnico
- `Qwen2.5-7B-Instruct` — probado y estable, bajo coste de inferencia
- `Qwen3-14B` — compromiso: +calidad vs 8B, -latencia vs 27B

El comando vLLM sería casi idéntico — solo cambiar el model ID y ajustar
`--gpu-memory-utilization` (puede subir a 0.85–0.90 con un modelo más pequeño).

**Opción B — Reducir prompt** (complementaria, sin cambiar modelo)

Reducir `RERANK_TOP_K` de 8 a 4 chunks → prompt ~800 tokens más corto → ~1–2 s menos
de generación. Doble beneficio: menos latencia y posiblemente mejor `answer_relevancy`.

**Opción C — Prefill caching agresivo** (ya activado, pero limitado)

`--enable-prefix-caching` ya está activo. El system prompt se cachea entre queries,
pero el contexto de chunks cambia en cada query y no se beneficia del prefill cache.

### Recomendación

Probar `Qwen3-8B` con el benchmark completo. El ciclo es:
1. Lanzar vLLM con `Qwen3-8B` en lugar del 27B
2. `rag-lab eval run --suite official --output data/eval_runs/v1.22_qwen3_8b.jsonl`
3. `python scripts/ragas_eval.py --input ... --output data/eval_runs/v1.22_qwen3_8b_ragas.json`
4. Comparar faithfulness y answer_relevancy contra el baseline v1.21

Si faithfulness se mantiene >0.85 y answer_relevancy sube (los modelos más pequeños
tienden a ser más directos y menos verbosos), el cambio es un win neto en calidad Y latencia.

---

## Historial de cambios de este informe

| Fecha | Versión | Cambio |
|-------|---------|--------|
| 2026-06-08 | v1.21 | Primera versión del informe. Baseline RAGAS establecido. |
| 2026-06-09 | v1.21 eval | Diagnóstico answer_relevancy (bimodal, 11 zeros). Nuevo campo answer_for_eval. Métricas actualizadas a clean answers. |
| 2026-06-09 | v1.21.1 | Applicability reporting. answer_relevancy_applicable=0.8529 (55 queries). 10 queries clasificadas como no aplicables en YAML. q039/q041/q042 reclasificadas a suite:negative (abstención correcta = conducta esperada). no_answer_correctness=1.0 (3/3). 1132 tests. |
| 2026-12-01 | v1.22 | Línea base con referencia (`G-07`, `B-41`). 62 queries oficiales (55 aplicables), 24 con `expected_answer`. `faithfulness_applicable=0.8917`, `answer_relevancy_applicable=0.8017`, `answer_correctness=0.5040`, `context_recall=0.2986`, `context_precision=0.7083` (`deepseek/deepseek-v4.1-flash`, generador `mtplx-qwen38-27b-optimized-quality-fp16`). |

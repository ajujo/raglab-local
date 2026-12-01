# RAG-Lab — Benchmark History

Registro histórico de las métricas de evaluación por versión.
Cada entrada es reproducible con los comandos al pie.

---

## Cómo reproducir un benchmark completo

```bash
# 1. Capturar salida del pipeline (env rag)
conda activate rag
EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu rag-lab eval run \
  --suite official \
  --output data/eval_runs/<version>_reference_baseline.jsonl

# 2. Evaluar con RAGAS (env ragas)
conda activate ragas
CUDA_VISIBLE_DEVICES="" python scripts/ragas_eval.py \
  --input  data/eval_runs/<version>_reference_baseline.jsonl \
  --metrics auto \
  --output data/eval_runs/<version>_reference_baseline_ragas.json
```

Tiempo estimado: ~20 min pipeline en CPU + ~7 min RAGAS = ~27 min total.

---

## Métricas de retrieval (benchmark propio)

Suite oficial, 65 queries, variante `full`, sin caché. Baseline: v1.11.

| Versión | R@5 | R@10 | R@30 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| v1.11 (baseline) | 0.821 | 0.896 | 0.978 | 0.939 | 0.837 |

Reproducir:
```bash
rag-lab benchmark --suite official --variants full --no-cache
```

---

## Métricas de calidad de respuesta (RAGAS)

Suite oficial, 65 queries, juez externo DeepSeek v4 Flash vía OpenRouter.
**Reference-free** — no requiere respuestas de referencia.

| Versión | faithfulness | answer_relevancy | n queries | juez | fecha | notas |
|---|---|---|---|---|---|---|
| **v1.21** | **0.9123** | **0.7624** | 65 | deepseek/deepseek-v4-flash | 2026-06-08 | Baseline. Campo `answer` completo con citas inline. |
| v1.22-E1 | 0.9250 ↑ | 0.7673 ↑ | 65 | deepseek/deepseek-v4-flash | 2026-06-09 | RERANK_TOP_K=4. Leve mejora en ambas, latencia p50 empeora. |
| v1.22-E2 | 0.9032 ↓ | 0.7408 ↓ | 65 | deepseek/deepseek-v4-flash | 2026-06-09 | System prompt directivo. Latencia p50 −22% pero ambas métricas RAGAS empeoran. |
| v1.22-E3 | 0.8357 ↓↓ | 0.7192 ↓↓ | 65 | deepseek/deepseek-v4-flash | 2026-06-09 | User prompt concisión. Faithfulness colapsa, descartado. |
| v1.22-E6 | 0.9147 | 0.7576 | 65 | deepseek/deepseek-v4-flash | 2026-06-09 | Query rewriting activado. Plano, sin mejora significativa. |
| **v1.21 eval** | **0.9296 ↑** | **0.7775 ↑** | 65 | deepseek/deepseek-v4-flash | 2026-06-09 | Campo `answer_for_eval` (citas inline eliminadas). +1.7pp faith, +1.5pp relevancy vs baseline. Sin cambios en producción. |
| **v1.21.1** | **0.9276** | **0.7676** (all) · **0.8529** (applicable) | 65 (55 aplic.) | deepseek/deepseek-v4-flash | 2026-06-09 | Applicability reporting. Métrica principal: `answer_relevancy_applicable=0.8529` sobre 55 queries. 10 queries no aplicables clasificadas en YAML. |
| **v1.22** | **0.8566** (all) · **0.8917** (aplic.) | **0.7417** (all) · **0.8017** (aplic.) | 62 (55 aplic.) | deepseek/deepseek-v4.1-flash | 2026-12-01 | Línea base con referencia (`G-07`). Generador `mtplx-qwen38-27b-optimized-quality-fp16`, `LLM_CONTEXT_WINDOW=8192` (`2.63/8` chunks/query). `data/eval_runs/v1.22_reference_baseline_ragas.json`. |

### Métricas de calidad con referencia (RAGAS reference-based, 24 queries anotadas)

Evaluación sobre el subconjunto oficial con `expected_answer` (`19` EN, `5` ES) usando `scripts/ragas_eval.py --metrics auto` y juez `deepseek/deepseek-v4.1-flash`.

| Versión | `answer_correctness` | `context_recall` | `context_precision` | EN (n=19) AC / CR / CP | ES (n=5) AC / CR / CP | fecha | notas |
|---|---:|---:|---:|---|---|---|-------|
| **v1.22** | **0.5040** | **0.2986** | **0.7083** | 0.4911 / 0.2982 / 0.6842 | 0.5532 / 0.3000 / 0.8000 | 2026-12-01 | Primera línea base con referencia (`LLM_CONTEXT_WINDOW=8192`, promedio `2.63/8` chunks en `contexts`). |

Desglose `v1.22` por categoría (`n=24`):

| Categoría | n | `answer_correctness` | `context_recall` | `context_precision` |
|---|---:|---:|---:|---:|
| `acronym_or_exact_term` | 2 | 0.6815 | 0.5000 | 1.0000 |
| `regression_known_hard` | 1 | 0.6752 | 0.6667 | 1.0000 |
| `glossary_definition` | 6 | 0.6062 | 0.3056 | 0.9167 |
| `cross_lingual_es_en` | 5 | 0.5532 | 0.3000 | 0.8000 |
| `technical_standard` | 7 | 0.4140 | 0.3095 | 0.5714 |
| `table_or_structured_reference` | 1 | 0.3420 | 0.0000 | 0.5000 |
| `multi_chunk_same_doc` | 1 | 0.3011 | 0.0000 | 0.0000 |
| `multi_doc_synthesis` | 1 | 0.1147 | 0.0000 | 0.0000 |

### Guía de interpretación

| Métrica | Qué mide | Escala orientativa |
|---|---|---|
| `faithfulness` | Fracción de statements respaldados por los contextos recuperados. Mide alucinación. | <0.80 preocupante · 0.80–0.90 aceptable · >0.90 bueno |
| `answer_relevancy` | Grado en que la respuesta aborda directamente la pregunta formulada. | <0.70 débil · 0.70–0.85 aceptable · >0.85 bueno · >0.90 excelente |
| `answer_correctness` | Factualidad (`0.75`) y similitud semántica (`0.25`) frente a `expected_answer`. | <0.45 débil · 0.45–0.65 aceptable · >0.65 bueno |
| `context_recall` | Fracción de afirmaciones de `expected_answer` cubiertas por los chunks incluidos en `contexts`. | Depende directamente de cuántos chunks entran en `LLM_CONTEXT_WINDOW` |
| `context_precision` | Precisión ordenada de los contextos entregados frente a `expected_answer`. | >0.70 indica buen ranking en los primeros puestos |

### Métricas de pipeline (internas, v1.21 vs v1.22)

| Métrica | v1.21 (65q) | v1.22 (62q) |
|---|---|---|
| avg trust_score | 0.909 | 0.845 |
| HIGH | 61 / 65 | 56 / 62 |
| MEDIUM | 4 / 65 | 6 / 62 |
| LOW | 0 / 65 | 0 / 62 |
| avg latency (E2E) | 6209 ms | 19446 ms |
| p50 latency | 5594 ms | 19856 ms |
| p95 latency | 10259 ms | 25589 ms |
| errores | — | 0 |

> **Nota latencia y contexto (`v1.22`):** en `v1.22` se evaluó con `mtplx-qwen38-27b-optimized-quality-fp16` y `LLM_CONTEXT_WINDOW=8192`, donde el presupuesto de prompt incluyó una media de `2.63/8` chunks por consulta. La latencia de retrieval puro (sin LLM) sigue por debajo de `200 ms`.

---

## Notas metodológicas

- Los benchmarks de retrieval (R@5, MRR, nDCG@10) y los de calidad de respuesta (RAGAS)
  miden dimensiones distintas y no son directamente comparables.
- `faithfulness` y `answer_relevancy` son **reference-free** — no requieren respuestas
  de referencia anotadas. Esto los hace más fáciles de mantener pero ligeramente
  más ruidosos que métricas supervisadas.
- `answer_correctness`, `context_recall` y `context_precision` son **reference-based** y
  se calculan en una segunda pasada sobre las `24` queries oficiales con `expected_answer`
  en `data/benchmark_queries.yaml`.
- El juez LLM introduce varianza. Comparar versiones indicando siempre modelo generador y modelo juez (`deepseek/deepseek-v4-flash` en `v1.21`/`v1.21.1`, `deepseek/deepseek-v4.1-flash` en `v1.22`).

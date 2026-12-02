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
| **v1.22-G06** | **0.9196** (all) · **0.9348** (aplic.) | **0.9037** (all) · **0.9532** (aplic.) | 62 (55 aplic.) | deepseek/deepseek-v4.1-flash | 2026-12-02 | Campaña `G-06` (`B-45`), ganador `Control-A` (`baseline`, `LLM_CONTEXT_WINDOW=32768`, `8.00/8` chunks/query, `0/55` ceros en `answer_relevancy`). `q035`/`q053` `faithfulness=None` por timeout RAGAS (cota inferior aplic. `>= 0.9008`). `data/eval_runs/v1.22_g06_control_a_ragas.json`. |

### Cribado rápido `G-06` (`B-45`, 24 queries con referencia, `context_window=32768`)

Cribado con `--with-reference-only` (`8.00/8` chunks en todas las corridas, `0` errores, generador `mtplx-qwen38-27b-optimized-quality-fp16`, juez `deepseek/deepseek-v4.1-flash`).

| Variante | Estrategia / Ventana | `faithfulness` | `answer_relevancy` | `answer_correctness` | `context_recall` | `context_precision` | Latencia media / p50 | Decisión |
|---|---|---:|---:|---:|---:|---:|---|---|
| `v1.22` ref | `baseline` / `8192` | 0.8745 | 0.7991 (4 ceros) | 0.5040 | 0.2986 (12 ceros) | 0.7083 | ~19.4 s | Línea base (`2.63/8` chunks) |
| **Exp A (`Control-A`)** | `baseline` / `32768` | **0.9583** | **0.9637** (0 ceros) | **0.5965** | 0.5972 (3 ceros) | 0.6884 | 32.66 s / 31.23 s | **Ganador** (veto latencia relajado en Opción 2) |
| Exp B | `e8` / `32768` | 0.9535 | 0.9462 (0 ceros) | 0.5627 *(23/24, `q069` timeout)* | **0.6076** (2 ceros) | **0.7474** | 39.04 s / 39.50 s | Descartado (`-0.0175` AR, `-0.0338` AC) |
| Exp C | `e9` / `32768` | 0.9511 | 0.9391 (0 ceros) | 0.5861 | 0.5833 (3 ceros) | 0.7175 | 33.15 s / 30.60 s | Descartado (`-0.0246` AR, `-0.0104` AC) |
| Exp D | `e8+e9` / `32768` | — | — | — | — | — | — | Omitido (B y C por debajo de `Control-A`) |

### Métricas de calidad con referencia (RAGAS reference-based, 24 queries anotadas)

Evaluación sobre el subconjunto oficial con `expected_answer` (`19` EN, `5` ES) usando `scripts/ragas_eval.py --metrics auto` y juez `deepseek/deepseek-v4.1-flash`.

| Versión | `answer_correctness` | `context_recall` | `context_precision` | EN (n=19) AC / CR / CP | ES (n=5) AC / CR / CP | fecha | notas |
|---|---:|---:|---:|---|---|---|-------|
| **v1.22** | **0.5040** | **0.2986** | **0.7083** | 0.4911 / 0.2982 / 0.6842 | 0.5532 / 0.3000 / 0.8000 | 2026-12-01 | Primera línea base con referencia (`LLM_CONTEXT_WINDOW=8192`, promedio `2.63/8` chunks en `contexts`). |
| **v1.22-G06** | **0.5911** | **0.5937** | **0.7116** | 0.6110 / 0.5921 / 0.6691 | 0.5156 / 0.6000 / 0.8733 | 2026-12-02 | Consolidación `Control-A` (`baseline`, `32768`, `8.00/8` chunks, `24/24` sin nulos). `no_answer_correctness=1.000` (`3/3`). |

Desglose `v1.22` vs `v1.22-G06` por categoría (`n=24`):

| Categoría | n | `v1.22` AC / CR / CP | `v1.22-G06` AC / CR / CP |
|---|---:|---|---|
| `acronym_or_exact_term` | 2 | 0.6815 / 0.5000 / 1.0000 | 0.7181 / 0.7500 / 0.8548 |
| `regression_known_hard` | 1 | 0.6752 / 0.6667 / 1.0000 | 0.6971 / 0.6667 / 1.0000 |
| `glossary_definition` | 6 | 0.6062 / 0.3056 / 0.9167 | 0.6003 / 0.7500 / 0.7759 |
| `cross_lingual_es_en` | 5 | 0.5532 / 0.3000 / 0.8000 | 0.5156 / 0.6000 / 0.8733 |
| `technical_standard` | 7 | 0.4140 / 0.3095 / 0.5714 | 0.6112 / 0.4524 / 0.6210 |
| `table_or_structured_reference` | 1 | 0.3420 / 0.0000 / 0.5000 | 0.7939 / 0.6667 / 1.0000 |
| `multi_chunk_same_doc` | 1 | 0.3011 / 0.0000 / 0.0000 | 0.2897 / 0.2500 / 0.0000 |
| `multi_doc_synthesis` | 1 | 0.1147 / 0.0000 / 0.0000 | 0.5109 / 0.5000 / 0.0000 |

### Guía de interpretación

| Métrica | Qué mide | Escala orientativa |
|---|---|---|
| `faithfulness` | Fracción de statements respaldados por los contextos recuperados. Mide alucinación. | <0.80 preocupante · 0.80–0.90 aceptable · >0.90 bueno |
| `answer_relevancy` | Grado en que la respuesta aborda directamente la pregunta formulada. | <0.70 débil · 0.70–0.85 aceptable · >0.85 bueno · >0.90 excelente |
| `answer_correctness` | Factualidad (`0.75`) y similitud semántica (`0.25`) frente a `expected_answer`. | <0.45 débil · 0.45–0.65 aceptable · >0.65 bueno |
| `context_recall` | Fracción de afirmaciones de `expected_answer` cubiertas por los chunks incluidos en `contexts`. | Depende directamente de cuántos chunks entran en `LLM_CONTEXT_WINDOW` |
| `context_precision` | Precisión ordenada de los contextos entregados frente a `expected_answer`. | >0.70 indica buen ranking en los primeros puestos |

### Métricas de pipeline (internas, v1.21 vs v1.22 vs v1.22-G06)

| Métrica | v1.21 (65q) | v1.22 (62q, `8192`) | v1.22-G06 (62q, `32768`) |
|---|---|---|---:|
| avg trust_score | 0.909 | 0.845 | 0.797 *(consistency en 0.5)* |
| HIGH | 61 / 65 | 56 / 62 | 56 / 62 |
| MEDIUM | 4 / 65 | 6 / 62 | 6 / 62 |
| LOW | 0 / 65 | 0 / 62 | 0 / 62 |
| avg latency (E2E) | 6209 ms | 19446 ms | 31985 ms |
| p50 latency | 5594 ms | 19856 ms | 28959 ms |
| p95 latency | 10259 ms | 25589 ms | 45002 ms |
| errores | — | 0 | 0 |

> **Nota latencia y contexto (`v1.22` vs `v1.22-G06`):** en `v1.22` con `LLM_CONTEXT_WINDOW=8192` solo entraban `2.63/8` chunks por consulta. En `v1.22-G06` (`Control-A`, `32768`) entran los `8.00/8` chunks completos (`18 956` tokens estimados de media), lo que eleva `answer_relevancy_applicable` a `0.9532` y `context_recall` a `0.5937`, con latencia media `31.99 s` en FP16 local. En `v1.22-G06` se re-evaluó RAGAS con `max_workers=2` para evitar errores `402 in_flight_budget_exhausted` de OpenRouter (`B-47`). La latencia de retrieval puro (sin LLM) sigue por debajo de `200 ms`.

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

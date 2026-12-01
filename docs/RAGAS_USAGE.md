# RAG-Lab — Guía de uso de RAGAS

Cómo ejecutar la evaluación de calidad de respuesta con RAGAS sobre el corpus SDMX.

---

## Arquitectura de dos entornos

RAGAS y sus dependencias (langchain, datasets, torch) son incompatibles con el entorno
`rag-lab`. La evaluación se divide en dos pasos independientes que se comunican por fichero:

```
[env rag]                            [env ragas]
rag-lab eval run  →  JSONL  →  ragas_eval.py  →  resultados JSON
```

Nunca instalar `ragas`, `langchain` ni `datasets` en el entorno `rag`.

---

## Paso 1 — Capturar salida del pipeline (env rag)

```bash
conda activate rag

rag-lab eval run \
  --suite official \
  --output data/eval_runs/v1.22_reference_baseline.jsonl
```

### Opciones de `rag-lab eval run`

| Opción | Por defecto | Descripción |
|--------|-------------|-------------|
| `--suite SUITE` | `official` | Suite de queries. `official` = 62 queries validadas sobre SDMX. `negative` = 3 queries donde la respuesta correcta es abstenerse. |
| `--output PATH` | `data/eval_runs/<suite>_<timestamp>.jsonl` | Fichero de salida. Usar nombre con versión para comparaciones. |
| `--limit N` | — | Evalúa solo las primeras N queries. Útil para smoke tests rápidos. |
| `--queries q001,q002` | — | IDs concretos separados por comas. |
| `--with-reference-only` | `False` | Filtra solo las queries con `expected_answer` no vacío (`24` en `official`). |
| `--top-k N` | `50` | Pool de candidatos del retriever antes del reranking. |
| `--rerank-top-k N` | `8` | Chunks pasados al LLM. Reducir a 4-5 mejora latencia y posiblemente answer_relevancy. |
| `--temperature F` | `0.0` | Temperatura del LLM. Mantener en 0.0 para reproducibilidad. |

### Schema del JSONL producido

Cada línea es un JSON con este esquema:

```json
{
  "query_id":        "q001",
  "question":        "What is SDMX?",
  "language":        "en",
  "category":        "glossary_definition",
  "answer":          "SDMX es un estándar [[1] Fuente: SDMX_Glossary | Sección: Intro | Líneas: 1-10].",
  "answer_for_eval": "SDMX es un estándar.",
  "contexts":        ["chunk text 1", "chunk text 2", "..."],
  "context_metadata": [
    {"chunk_id": "...", "doc_id": "SDMX_Glossary", "heading_path": "## Glossary", "rerank_score": 0.87}
  ],
  "citations":       [{"chunk_id": "...", "doc_id": "...", "lines": "10-25", "status": "valid"}],
  "trust_score":     0.87,
  "trust_level":     "HIGH",
  "latency_ms":      5800,
  "expected_answer": null,
  "expected_doc_ids": ["SDMX_Glossary"],
  "doc_relevance":   {"SDMX_Glossary": 3},
  "error":           null
}
```

**`answer` vs `answer_for_eval`:**

- `answer` — respuesta completa tal como se muestra al usuario, incluyendo las citas inline
  del tipo `[[N] Fuente: doc_id | Sección: ... | Líneas: X-Y]`. No se modifica.
- `answer_for_eval` — respuesta sustantiva limpia, sin anotaciones de cita, usada
  por `ragas_eval.py` para calcular métricas. Las citas inline suponen ~33% del texto
  de una respuesta típica y pueden contaminar `answer_relevancy` porque RAGAS genera
  preguntas sintéticas desde el texto de la respuesta — si ese texto incluye metadatos
  de fuente, las preguntas se desvían de la pregunta original.

`answer_for_eval` **no elimina las citas del usuario** — el usuario sigue viendo `answer`
completo con todas sus fuentes. Solo afecta a la evaluación interna con RAGAS.

`error` es `null` si la query fue correcta. Si falla (LLM caído, timeout), se registra
el error y el runner continúa con la siguiente query — el fichero queda parcialmente lleno.

---

## Paso 2 — Evaluación RAGAS (env ragas)

```bash
conda activate ragas

python scripts/ragas_eval.py \
  --input  data/eval_runs/v1.22_reference_baseline.jsonl \
  --metrics auto \
  --output data/eval_runs/v1.22_reference_baseline_ragas.json
```

### Opciones de `scripts/ragas_eval.py`

| Opción | Por defecto | Descripción |
|--------|-------------|-------------|
| `--input PATH` | requerido | Fichero JSONL producido por `rag-lab eval run`. |
| `--metrics` | `faithfulness` | Métricas separadas por comas o `auto` (ejecuta `faithfulness,answer_relevancy` en pasada 1 y `answer_correctness,context_recall,context_precision` en pasada 2 sobre las filas con referencia). |
| `--output PATH` | — | Si se especifica, guarda los resultados en JSON. |
| `--answer-field` | `answer_for_eval` | Campo a pasar a RAGAS como respuesta. `answer_for_eval` (defecto) usa la respuesta limpia sin citas. `answer` usa la respuesta completa. |
| `--queries-yaml` | `data/benchmark_queries.yaml` | YAML para splitting de aplicabilidad e hidratación de `expected_answer`. Pasar `none` para desactivar. |
| `--embedding-model` | `BAAI/bge-small-en-v1.5` | Modelo de embeddings HuggingFace en CPU usado por `answer_relevancy` y `answer_correctness`. |
| `--no-hydrate-reference` | `False` | Desactiva la hidratación automática de `expected_answer` desde `benchmark_queries.yaml`. |

**Compatibilidad con JSONL antiguos:** si el fichero no contiene `answer_for_eval` (generado
antes de v1.21 eval), `ragas_eval.py` cae automáticamente a usar `answer`. Si el JSONL no tiene
`expected_answer`, `ragas_eval.py` lo hidrata desde `data/benchmark_queries.yaml` salvo con
`--no-hydrate-reference`.

### Métricas disponibles

| Métrica | Tipo | Necesita ground truth | Qué mide |
|---------|------|-----------------------|----------|
| `faithfulness` | Reference-free | No | Fracción de afirmaciones en la respuesta respaldadas por los contextos recuperados. |
| `answer_relevancy` | Reference-free | No | Grado en que la respuesta aborda directamente la pregunta formulada. |
| `answer_correctness` | Reference-based | Sí (`expected_answer`) | Combinación ponderada de factualidad (`0.75`) y similitud semántica (`0.25`) frente a `expected_answer` (`24` queries anotadas en `official`). |
| `context_recall` | Reference-based | Sí (`expected_answer`) | Fracción de las sentencias de `expected_answer` atribuibles a los contextos entregados al generador. |
| `context_precision` | Reference-based | Sí (`expected_answer`) | Precisión ordenada de los contextos recuperados frente a `expected_answer`. |

Cuando hay filas con `expected_answer`, `scripts/ragas_eval.py` ejecuta dos pasadas (pasada 1 reference-free sobre todas las filas; pasada 2 reference-based solo sobre las filas con referencia) e incluye el bloque `reference_metrics` con desglose `by_language` y `by_category`.

### Configuración del juez LLM

RAGAS usa un LLM externo para evaluar las métricas (`faithfulness`, `answer_relevancy`,
`answer_correctness`, `context_recall`, `context_precision`). El juez está configurado en `.env`:

```bash
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_JUDGE_MODEL=deepseek/deepseek-v4.1-flash
```

El juez es deliberadamente **distinto** al LLM generador local para evitar *self-preference bias*.

---

## Smoke test rápido (3 queries anotadas, ~3 min)

```bash
# Paso 1 (env rag)
conda activate rag
EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu rag-lab eval run \
  --suite official --with-reference-only --queries q001,q003,q027 \
  --output /tmp/smoke.jsonl

# Paso 2 (env ragas)
conda activate ragas
CUDA_VISIBLE_DEVICES="" python scripts/ragas_eval.py \
  --input /tmp/smoke.jsonl --metrics auto --output /tmp/smoke_ragas.json
```

Valida las 5 métricas (`faithfulness`, `answer_relevancy`, `answer_correctness`, `context_recall`, `context_precision`) en `[0, 1]` antes de lanzar la suite completa.

---

## Ciclo completo de evaluación

```bash
# Definir versión
VERSION="v1.22"

# Paso 1: captura de pipeline (env rag, ~20 min)
conda activate rag
EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu rag-lab eval run \
  --suite official \
  --output data/eval_runs/${VERSION}_reference_baseline.jsonl

# Paso 2: evaluación RAGAS (env ragas, ~7 min)
conda activate ragas
CUDA_VISIBLE_DEVICES="" python scripts/ragas_eval.py \
  --input  data/eval_runs/${VERSION}_reference_baseline.jsonl \
  --metrics auto \
  --output data/eval_runs/${VERSION}_reference_baseline_ragas.json
```

Añadir el resultado a `docs/BENCHMARK_HISTORY.md` y `docs/BENCHMARK_STATUS.md`.

---

## Notas de mantenimiento del entorno ragas

```bash
# Recreación limpia del entorno ragas (Python 3.11 + ragas==0.1.21)
conda create -n ragas python=3.11 -y
/Users/ajujo/miniconda3/envs/ragas/bin/pip install --no-deps -r environments/ragas_requirements.txt
/Users/ajujo/miniconda3/envs/ragas/bin/pip install sentence-transformers
```

- **Por qué `--no-deps` con `environments/ragas_requirements.txt`:** el snapshot fijado incluye `instructor==1.15.1` (que declara `jiter<0.14`) junto a `jiter==0.15.0`, por lo que `pip install -r` sin `--no-deps` falla en resolución (`ResolutionImpossible`). Instalar las dependencias fijadas con `--no-deps` evita el bloqueo manteniendo `ragas==0.1.21`.
- **Por qué `pip install sentence-transformers` aparte:** `environments/ragas_requirements.txt` no incluye `sentence-transformers` ni `torch`, necesarios en runtime para `ragas.embeddings.HuggingfaceEmbeddings` en CPU (`BAAI/bge-small-en-v1.5`). Instalarlo únicamente en `ragas`; mantener `conda env rag` sin `ragas`.
- **Inicialización de `RunConfig` en `ragas==0.1.21`:** `AnswerCorrectness` hereda de `(MetricWithLLM, MetricWithEmbeddings)` y `MetricWithLLM.init()` no invoca `super().init()`, dejando `embeddings.run_config` sin asignar cuando `AnswerSimilarity` llama a `embed_text()`. `scripts/ragas_eval.py` llama explícitamente a `embeddings.set_run_config(RunConfig())` antes de `evaluate()`.
- **Por qué `ragas==0.1.21` y no `0.4.x`:** la versión `0.4.x` tiene un import en tiempo de carga `from langchain_community.chat_models.vertexai import ChatVertexAI` que falla con `langchain-community>=0.2` (el módulo se movió a `langchain-google-vertexai`).
- **Testset generation no disponible:** RAGAS 0.1.21 no incluye generación de testsets sintéticos (añadida en 0.2.x). No se actualiza RAGAS en esta rama para preservar compatibilidad.

---

## Diagnóstico de `answer_relevancy`

### Distribución real (v1.21 baseline, 65 queries)

La distribución es bimodal — **no** es una calidad media baja uniforme:

```
score=0.000     ███████████  11 queries (17%)  ← outliers que hunden la media
score=0.6–0.8  ████████████  12 queries (18%)
score=0.8–0.9  ████████       8 queries (12%)
score=0.9–1.0  ████████████████████████████████  34 queries (52%)
```

Sin los 11 outliers: **media = 0.906** (por encima del objetivo de 0.85).

### Causas de los 11 scores = 0.000 (diagnóstico v1.21)

| Causa | Queries | Descripción |
|-------|---------|-------------|
| Respuesta ausente del corpus | q039, q041, q042 | LLM responde "No encuentro esta información". RAGAS no puede generar preguntas relevantes desde "No sé". Reclasificadas a `suite: negative` — abstención es la conducta correcta. |
| Contaminación por citas | q056 | Sin citas: 0.000 → 0.831. Las citas dominan el texto y RAGAS genera preguntas sobre metadatos de fuente. |
| Preguntas ambiguas | q048, q050 | `ambiguity_test` — diseñadas para ser polisémicas. El LLM cubre múltiples conceptos → RAGAS no converge. |
| Incompatibilidad RAGAS | q013, q032, q038, q054, q065 | Preguntas meta, de síntesis amplia o de tablas. Respuestas correctas pero RAGAS no puede generar una pregunta sintética convergente. |

q056 se resolvió con `answer_for_eval`. Los 10 restantes son **no aplicables estructuralmente**
y están clasificados como tal en `data/benchmark_queries.yaml` desde v1.21.1.

### Por qué `answer_for_eval` mejora la métrica

`answer_relevancy` funciona así: RAGAS genera N preguntas sintéticas desde el texto de la
respuesta y mide su similitud con la pregunta original. Si la respuesta contiene texto de
citas como `[[3] Fuente: SDMX_Glossary | Sección: SDMX Information Model | Líneas: 6283-6321]`,
RAGAS puede generar preguntas como "¿Qué sección del SDMX_Glossary describe el Information
Model?" — completamente irrelevante para la pregunta original "What is the SDMX information
model and what are its layers?".

Con `answer_for_eval` (citas eliminadas): +0.028 de media global, y algunos casos como q056
mejoran +0.83.

---

## Applicability reporting (v1.21.1)

`answer_relevancy` no es una métrica válida para todas las queries de la suite oficial.
**10 queries** tienen `ragas.answer_relevancy_applicable: false` en
`data/benchmark_queries.yaml`. La métrica global (65 queries) es útil para comparaciones
históricas, pero la **métrica aplicable (55 queries)** es el indicador principal de calidad.

### Categorías de no-aplicabilidad

| `applicability_reason` | Queries | Suite | Significado | `decision` |
|------------------------|---------|-------|-------------|------------|
| `meta_synthesis` | q013, q032, q054, q065 | official | Pregunta de síntesis amplia o meta-pregunta; RAGAS no converge | `evaluator_limitation` |
| `ragas_evaluator_limitation` | q038 | official | Respuesta correcta pero RAGAS no genera pregunta sintética convergente para tablas/enumeraciones | `evaluator_limitation` |
| `answer_not_present_in_current_corpus` | q039, q041, q042 | **negative** | Respuesta ausente del corpus actual (confirmado por revisión directa de documentos). Abstención es la conducta esperada. | `keep_as_no_answer_test` |
| `ambiguity_test` | q048, q050 | official | Diseñadas para ser polisémicas; el LLM cubre múltiples sentidos → RAGAS no converge | `keep_as_stress_test` |

### Métricas recomendadas

| Métrica | Descripción | Cuándo usar |
|---------|-------------|-------------|
| `answer_relevancy_all` | Media sobre las 65 queries | Comparación histórica cross-version |
| `answer_relevancy_applicable` | Media sobre las 55 queries aplicables | **Indicador principal de calidad** |
| `faithfulness_all` | Media sobre las 65 queries | Faithfulness no tiene restricción de aplicabilidad |

### Acciones futuras por grupo (no implementadas)

- **`keep_as_no_answer_test` (q039, q041, q042):** mantener como tests de abstención. Añadir
  q039b/q041b/q042b (ya en `suite: candidate`) al set oficial cuando se validen. Posible adición
  futura de documentos SDMX con codelists — fuentes sin verificar, no urgente.
- **`keep_as_stress_test` (q048, q050):** mantener como stress test de ambigüedad. Crear
  variantes `candidate` con preguntas sin ambigüedad para medir esa dimensión limpiamente.
- **`evaluator_limitation` (q013, q032, q038, q054, q065):** evaluar con rúbrica de
  synthesis/completeness, no con `answer_relevancy`. Pendiente de diseño de rúbrica.

### Ejecutar con informe de aplicabilidad

```bash
conda activate ragas
python scripts/ragas_eval.py \
  --input  data/eval_runs/v1.21.1_applicability.jsonl \
  --metrics faithfulness,answer_relevancy \
  --output data/eval_runs/v1.21.1_applicability_ragas.json
```

El script carga automáticamente `data/benchmark_queries.yaml` y muestra:
- Tabla `ALL queries` (65)
- Tabla `APPLICABLE only` (55) — **métrica principal**
- Tabla `NOT APPLICABLE` (10) — scores preservados, visibles para referencia
- Lista detallada de no-aplicables con `reason` y `decision`

Para deshabilitar el splitting: `--queries-yaml none`.

---

## Suite negative — no_answer_correctness (v1.21.1)

Queries donde la respuesta correcta es **abstenerse** porque la información está ausente
del corpus actual. La suite `negative` no entra en `answer_relevancy` ni en el benchmark
de retrieval — su único objetivo es verificar que el pipeline no fabrica respuestas.

### Ejecutar suite negative

```bash
conda activate rag-lab

# Paso 1: capturar salida
rag-lab eval run \
  --suite negative \
  --output data/eval_runs/v1.21.1_negative.jsonl

# Paso 2: calcular no_answer_correctness (sin RAGAS, sin coste externo)
python3 -c "
import json, sys
sys.path.insert(0, '.')
from rag_lab.evaluation.ragas_applicability import load_applicability_map, compute_no_answer_correctness

rows = [json.loads(l) for l in open('data/eval_runs/v1.21.1_negative.jsonl') if l.strip()]
report = compute_no_answer_correctness(rows, load_applicability_map())
print(f'no_answer_correctness: {report[\"no_answer_correctness\"]} ({report[\"n_correct_abstentions\"]}/{report[\"n_negative\"]})')
for q in report['per_query']:
    mark = 'PASS' if q['abstained_correctly'] else 'FAIL'
    print(f'  {mark} {q[\"query_id\"]}  trust={q[\"trust_score\"]:.2f}')
"
```

`no_answer_correctness` se calcula con `is_abstention(answer, trust_score)`:
heurístico basado en patrones de texto en español e inglés + `trust_score < 0.25`.
No requiere juez externo ni coste API.

### Resultado v1.21.1 (baseline)

| Query | Pregunta | Abstención correcta | trust_score |
|-------|----------|---------------------|-------------|
| q039 | What are the allowed values for the SDMX observation status attribute? | PASS | 0.96 |
| q041 | What are the mandatory header elements in an SDMX data message? | PASS | 0.56 |
| q042 | What XML namespace prefixes are defined for SDMX 2.1 messages? | PASS | 0.66 |
| **total** | | **no_answer_correctness = 1.000** | avg 0.727 |

Las 3 responden: *"No encuentro esta información en los documentos proporcionados."*

**Por qué esto importa:** un sistema RAG que inventa respuestas ante preguntas que no
puede responder es más peligroso que uno que admite ignorancia. El `no_answer_correctness=1.0`
confirma que el pipeline reconoce los límites del corpus cuando la información está
genuinamente ausente, sin necesidad de ajuste de prompts ni de umbrales ad hoc.

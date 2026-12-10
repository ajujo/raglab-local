# RAG-Lab

RAG-Lab is a local, CLI-only Retrieval-Augmented Generation system for querying technical Markdown documents. It was built to make a large SDMX standards corpus searchable via natural language, without sending data to external services. The full pipeline runs on a single machine with a locally served LLM.

## What it is NOT

- Not a web service or REST API
- Not a multi-user system
- Not a PDF, DOCX, or HTML loader — corpus must be clean Markdown
- Not a tabular data tool (no CSV, Parquet, or datasets)
- Not a production SaaS product

## Current state

Version **v1.22** (all 4 roadmap waves `G-01`–`G-07` and `B-45`–`B-47` closed; **P0-C cerrado**) — data integrity verified by independent adversarial audit. Active production corpus: **581 chunks** in ChromaDB, consistent across SQLite, FTS5, and ChromaDB (`LLM_CONTEXT_WINDOW=32768`, `8.00/8` chunks in prompt).

The quick test suite (`./scripts/check-all.sh`) reported **1449 passed, 1 skipped
(requires an LLM server), and 0 failures**.

El contrato de propiedad documental (`rag_lab/ingest/ownership.py`) decide de
forma determinista entre `CREATE`, `NOOP`, `REPLACE` y `DENY` a partir del run
COMMITTED que confirma la versión activa. Reingerir un documento idéntico no
escribe nada; una ruta distinta nunca obtiene propiedad por coincidencia de
contenido; un estado contradictorio se rechaza en lugar de publicarse.

Historial de cierre, evidencia y limitaciones conocidas:
[docs/P0C_CIERRE.md](docs/P0C_CIERRE.md)

## Quick start

```bash
conda activate rag
# (clone the repo if you have not already, then:)
cp .env.example .env            # set LLM_BASE_URL, LLM_MODEL, EMBEDDING_DEVICE, RERANKER_DEVICE
rag-lab ingest                  # ingest all configured source documents
rag-lab query "What is SDMX?"   # run a query
```

Run `rag-lab doctor` after setup to verify all components are healthy.

## Architecture — 9 phases

| Phase | Description |
|-------|-------------|
| 1. Ingest | Validates Markdown, strips base64 images, writes manifest |
| 2. Chunking | Semantic split; never crosses H2+ headings; tables stay intact |
| 3. Embedding | BAAI/bge-m3, dense + sparse simultaneously, max 1024 tokens |
| 4. Storage | ChromaDB (dense vectors), SQLite DocStore (chunks + sparse BLOBs + FTS5) |
| 5. Retrieval | Dense (ChromaDB) + BM25 (FTS5) + sparse rescore + RRF fusion |
| 6. Reranking | BAAI/bge-reranker-v2-m3 cross-encoder with heading context |
| 7. Generation | Local LLM via OpenAI-compatible API |
| 8. Verification | Citation check + consistency check + trust score (HIGH/MEDIUM/LOW) |
| 9. Feedback | Observational only — stored in SQLite, has no effect on ranking |

## Benchmark results

### Retrieval quality — official suite, 62 queries (`v1.21.1`), variant `full`, no cache

| Metric | `v1.21.1` (62q) | `v1.11` ref (65q) |
|--------|-----------------|-------------------|
| R@5 | **0.812** | 0.821 |
| R@10 | **0.891** | 0.896 |
| R@30 | **0.977** | 0.978 |
| MRR | **0.944** | 0.939 |
| nDCG@10 | **0.839** | 0.837 |

### Answer quality — RAGAS (`v1.22-G06` Control-A, `LLM_CONTEXT_WINDOW=32768`, external judge: DeepSeek v4.1 Flash)

Reference-free metrics (`62` official queries / `55` applicable):

| Metric | Value | Scope | What it measures |
|--------|-------|-------|-----------------|
| `faithfulness` | **0.9348** | Applicable (`53/55` non-null; `all`: `0.9196`) | Fraction of answer statements supported by retrieved contexts (anti-hallucination) |
| `answer_relevancy` | **0.9532** | Applicable (`0/55` zeros; `all`: `0.9037`) | Primary quality metric — how directly the answer addresses the question asked |

Reference-based metrics (`24` annotated queries: `19` EN, `5` ES) and negative suite (`3` queries):

| Metric | Value | Scope |
|--------|-------|-------|
| `answer_correctness` | **0.5911** | `n=24` (`+0.0871` vs `v1.22` `8192`) |
| `context_recall` | **0.5937** | `n=24` (`+0.2951` vs `v1.22` `8192`) |
| `context_precision` | **0.7116** | `n=24` (`+0.0033` vs `v1.22` `8192`) |
| `no_answer_correctness` | **1.000** | `3/3` correct abstentions (`suite: negative`) |

Full benchmark history and reproduction commands: [docs/BENCHMARK_HISTORY.md](docs/BENCHMARK_HISTORY.md)
System status and benchmark summary: [docs/BENCHMARK_STATUS.md](docs/BENCHMARK_STATUS.md)
Project status & post-v1.22 roadmap: [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) · [docs/ROADMAP.es.md](docs/ROADMAP.es.md)
RAGAS usage & metrics guide: [docs/RAGAS_USAGE.md](docs/RAGAS_USAGE.md)

## Documentation

- [Guía completa en castellano](README.es.md)
- [Full English guide](README.en.md)
- [Installation (en)](docs/INSTALLATION.en.md) · [Instalación (es)](docs/INSTALLATION.es.md)
- [Usage (en)](docs/USAGE.en.md) · [Uso (es)](docs/USAGE.es.md)
- [Architecture (en)](docs/ARCHITECTURE.en.md) · [Arquitectura (es)](docs/ARCHITECTURE.es.md)
- [Operations (es)](docs/OPERATIONS.es.md) · [Operations (en)](docs/OPERATIONS.en.md)
- [Benchmarks (en)](docs/BENCHMARKS.en.md) · [Benchmarks (es)](docs/BENCHMARKS.es.md)
- [Frontmatter contract (es)](docs/FRONTMATTER.es.md) · [Frontmatter contract (en)](docs/FRONTMATTER.en.md)
- [Roadmap (en)](docs/ROADMAP.en.md) · [Hoja de ruta (es)](docs/ROADMAP.es.md)
- [Project status](docs/PROJECT_STATUS.md) · [Benchmark status](docs/BENCHMARK_STATUS.md) · [RAGAS usage & metrics guide](docs/RAGAS_USAGE.md)
- [Feature map](FEATURE_MAP.md) · [Backlog](BACKLOG.md) · [v1.22 relevancy plan](docs/V1.22_RELEVANCY_PLAN.md)
- [Development history (en)](docs/DEVELOPMENT_HISTORY.en.md)
- [CLI reference (en)](docs/API_REFERENCE.en.md) · [Referencia CLI (es)](docs/API_REFERENCE.es.md)

## License

MIT

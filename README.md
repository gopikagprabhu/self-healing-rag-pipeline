# Self-Healing RAG Pipeline

## Overview

An intelligent Retrieval-Augmented Generation (RAG) pipeline designed to detect retrieval failures and
improve retrieval quality.

A retrieval-augmented generation (RAG) system that **notices when retrieval has failed, tries a fix,
and keeps the fix only if measured quality improves**. If nothing helps, it says so and shows the
closest passages instead of guessing.

Everything runs locally and free: sentence-transformers for embeddings and reranking, ChromaDB as the
vector store, and a small LLM served by Ollama. No API keys are needed.

> **Status: all components are built and unit-tested; no benchmark results have been published yet.**
> The numbers that show whether self-healing helps on *your* documents come from running
> `scripts/benchmark.py` (see [Results](#results)). Nothing in this README claims an improvement.

## Objectives

- Detect retrieval failures.
- Identify indexing issues.
- Improve document retrieval.
- Optimize reranking.
- Evaluate answer quality.

## Technologies

- Python
- LangChain
- Vector Database
- Embeddings
- LLMs

## What "self-healing" means here

| Layer        | Problem it handles         | What it does                                                                                                                                                                                   | Where                           |
| ------------ | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| Per question | Wrong chunks reach the LLM | Detects the failure type, climbs a ladder of fixes (rerank, hybrid keyword search, LLM query expansion, wider context), **accepts a fix only if quality rises, otherwise rolls it back** | `recovery/controller.py`      |
| Per question | Nothing recoverable        | Honest fallback: "not found" plus the closest passages. The LLM is not asked to guess on bad context                                                                                           | same                            |
| Whole index  | Chunking itself is wrong   | Rebuilds the index with other chunk sizes as new versions, scores them on the **dev** set, promotes only a proven win, rollback in one command                                           | `recovery/index_optimizer.py` |
| Over time    | Quality drifts             | Every question and every recovery decision is stored in SQLite; health checks flag a degraded system                                                                                           | `monitoring/`                 |

Detector thresholds are **calibrated from your dev questions**, never hard-coded guesses.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for diagrams and [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) for the reasoning.

## Quick start (Windows PowerShell)

Prerequisites: Python 3.12+, Git, [Ollama](https://ollama.com), enough RAM for a 4B-parameter model (several GB) and a few GB of disk for models.

```powershell
git clone <your-repo-url> self-healing-rag
cd self-healing-rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
Copy-Item .env.example .env
ollama pull qwen3.5:4b
python scripts/check_environment.py
pytest -q
```

On Linux/macOS use `source .venv/bin/activate` and `cp .env.example .env`. Development and the automated
tests ran on Linux; Windows is the intended target, but the automated suite has not been run there by me.

## Using it, in order

1. **Add documents** (PDF, TXT, DOCX) to `data/raw/`, then check them: `python scripts/ingest.py`
2. **Preview chunking**: `python scripts/chunk_preview.py`
3. **Build the first index** (it becomes the live one): `python scripts/build_index.py`
4. **Write your evaluation set** at `data/eval/eval.jsonl` (template: `data/eval/eval_template.jsonl`).
   One JSON object per line: `id`, `question`, `answerable`, `expected_answer`, `source`, `evidence`
   (short phrases copied from the document), `split` (`dev` or `test`). Aim for 30+ answerable and 5-10
   unanswerable questions, about 70% dev / 30% test. `python scripts/sample_chunks.py` helps you find evidence phrases.
5. **Measure retrieval and calibrate on dev**: `python scripts/evaluate.py --calibrate`
6. **Compare strategies and calibrate the reranker threshold**: `python scripts/compare_strategies.py --calibrate`
7. **Ask**: `python scripts/ask.py "..."` (plain baseline) or `python scripts/ask_healing.py "..."` (self-healing)
8. **Benchmark once, on the held-out test split**: `python scripts/benchmark.py --split test`
9. **Repair the index if needed**: `python scripts/optimize_index.py`, undo with `python scripts/manage_index.py rollback`
10. **Serve and watch**: `python scripts/serve_api.py`, `streamlit run dashboard/app.py`, `python scripts/monitor_report.py`

## Configuration (`.env`)

| Variable                           | Default                                 | Meaning                                                    |
| ---------------------------------- | --------------------------------------- | ---------------------------------------------------------- |
| `LLM_MODEL`                      | `qwen3.5:4b`                          | Ollama model used for answers, query expansion and judging |
| `OLLAMA_HOST`                    | `http://localhost:11434`              | Ollama server                                              |
| `EMBEDDING_MODEL`                | `BAAI/bge-small-en-v1.5`              | Query/chunk embeddings. Changing it needs a new index      |
| `RERANKER_MODEL`                 | `cross-encoder/ms-marco-MiniLM-L6-v2` | Cross-encoder reranker                                     |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `256` / `40`                        | In **words**, not tokens (keep under about 350)      |
| `TOP_K` / `RERANK_TOP_N`       | `20` / `5`                          | Candidates retrieved / chunks shown to the LLM             |
| `MAX_RECOVERY_ATTEMPTS`          | `2`                                   | Fix attempts per question                                  |
| `LOG_LEVEL`                      | `INFO`                                |                                                            |

## API

`python scripts/serve_api.py` serves `http://127.0.0.1:8000` (interactive docs at `/docs`).
`POST /ask` returns the answer, citations, outcome (`ok`, `healed` or `fallback`), index used and recovery attempts.
`GET /monitor/summary|questions|actions|events|indexes` expose monitoring. There is **no authentication**, so it listens
on localhost only; promote and rollback are command-line only on purpose.

## Project layout

```
src/shrag/
  ingestion/ preprocessing/ chunking/     documents -> clean text -> chunks
  embeddings/ retrieval/                  vectors, ChromaDB, BM25, fusion, query expansion, index registry
  reranking/ generation/                  cross-encoder, Ollama LLM, cited answers
  evaluation/ detection/                  labelled questions, metrics, failure detector, calibration
  recovery/                               recovery policy, self-healing controller, index optimizer
  monitoring/                             SQLite store, health checks, JSONL traces
  benchmark/                              baseline vs self-healing, failure injection, statistics, LLM judge
  api/                                    FastAPI service
dashboard/app.py                          Streamlit dashboard
scripts/                                  command-line entry points (one per step above)
tests/                                    pytest suite (fakes by default; real models are opt-in)
docs/                                     architecture, design decisions, limitations, results
```

## Testing

```powershell
pytest -q                          # fast suite, no downloads, no Ollama needed
$env:RUN_MODEL_TESTS = "1"; pytest -q   # also runs tests that load the real embedding/reranker models
```

At the last run in the development sandbox: 201 passed, 4 skipped (the opt-in real-model tests).
The automated tests use fake embedders, rerankers and LLMs, so they verify the **logic**, not model quality.
Model quality is measured by `scripts/evaluate.py` and `scripts/benchmark.py` on your own data.

## Results

Not published yet. After your run of `scripts/benchmark.py --split test`, paste the generated report into
[docs/RESULTS.md](docs/RESULTS.md). Report the confidence intervals along with the numbers: on a small test set most
differences will not be statistically distinguishable, and the report says so.

## Limitations

Read [docs/LIMITATIONS.md](docs/LIMITATIONS.md) before drawing conclusions. In short: small-model judge noise, word-based chunk
sizes, a proxy definition of "correct", synthetic failure injection, no authentication, and results that depend on your own documents.

## Privacy

Documents, indexes, logs and evaluation files stay on your machine. `.env`, `data/raw`, `data/index`, `logs/`,
`data/eval/eval.jsonl` and `data/eval/reports/` are git-ignored because they can contain your document text. Check
`git status` before every push.

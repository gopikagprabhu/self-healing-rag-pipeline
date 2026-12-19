# Architecture

Diagrams use Mermaid, which GitHub renders automatically (in VS Code install a Mermaid preview extension).

## 1. Components

```mermaid
flowchart LR
    subgraph Offline["Offline: build and measure"]
        D[data/raw documents] --> ING[Ingestion and cleaning]
        ING --> CH[Chunking]
        CH --> EMB[Embeddings]
        EMB --> VS[(ChromaDB index versions)]
        EV[eval.jsonl dev/test] --> EVAL[Evaluation and calibration]
        EVAL --> TH[thresholds.json]
    end
    subgraph Online["Online: answer a question"]
        Q[Question] --> CTRL[Self-healing controller]
        VS --> CTRL
        TH --> CTRL
        CTRL --> GEN[LLM answer with citations]
        CTRL --> FB[Fallback: not found plus closest passages]
    end
    CTRL --> MON[(SQLite monitoring store)]
    MON --> API[FastAPI]
    MON --> DASH[Streamlit dashboard]
    OPT[Index optimizer] --> VS
    OPT --> REG[Index registry]
    REG --> CTRL
```

## 2. What the controller does for one question

```mermaid
flowchart TD
    A[Dense search] --> B{Cosine top-1 looks healthy?}
    B -- yes --> G[Generate answer]
    B -- no --> P[Reranker probe: measure quality and find the cause]
    P --> H{Healthy after rerank?}
    H -- yes --> G
    H -- no --> L[Pick next fix from the ladder for this failure type]
    L --> R[Run the fix]
    R --> Q{Quality better than before by min_gain?}
    Q -- yes, accept --> G
    Q -- no, roll back --> M{Attempts left?}
    M -- yes --> L
    M -- no --> F[Fallback: not found plus closest passages]
    G --> N{LLM found an answer?}
    N -- yes --> O[Return answer with citations]
    N -- no --> W[Answer-level fixes: wider context, query expansion]
    W --> V{Grounded answer? cited, no invented citations}
    V -- yes --> O
    V -- no --> F
```

Retrieval fixes and answer-level fixes share one attempt budget (`MAX_RECOVERY_ATTEMPTS`).

## 3. Failure types and the fixes tried, in order

| Failure | Meaning | Ladder |
|---|---|---|
| `EMPTY_RETRIEVAL` | The index returned nothing | No fix possible: fallback |
| `LOW_RELEVANCE` | Top-1 cosine below the calibrated threshold | rerank, hybrid + rerank, expand + hybrid + rerank |
| `POOR_RANKING` | The reranker's best chunk was outside the LLM's context | rerank, hybrid + rerank, expand + hybrid + rerank |
| `IRRELEVANT_RESULTS` | Even the best rerank score is below threshold: right chunks probably not retrieved | hybrid + rerank, expand + hybrid + rerank |
| `MISSING_CONTEXT` | Retrieval looked fine but the LLM said "not found" | wider context (2x chunks), expand + hybrid + rerank |

"Quality" for comparing attempts is the best reranker score within the chunks the LLM would see, a common scale across strategies.

## 4. Index-level recovery

```mermaid
flowchart TD
    S[Start: active index] --> E[Evaluate on DEV questions]
    E --> Z{Any dev failures, or forced?}
    Z -- no --> X[Skip: nothing to fix]
    Z -- yes --> C[For each candidate size/overlap: build as a new named index]
    C --> E2[Evaluate candidate on DEV]
    E2 --> GT{hit@context gain large enough and MRR not worse?}
    GT -- no --> RJ[Reject and delete its data]
    GT -- yes --> AC[Accepted candidate]
    AC --> BEST[Best accepted wins]
    BEST --> PR[Promote: registry points to it]
    PR --> RB[Old version kept: manage_index.py rollback]
```

The test split is never used by the optimizer. The API picks up a promotion or rollback on the next question without a restart.

## 5. Data on disk

| Path | Content | In git? |
|---|---|---|
| `data/raw/` | Your documents | No |
| `data/index/chroma/` | One ChromaDB collection per index version | No |
| `data/index/registry.json` | Which version is live, history, dev metrics | No |
| `data/eval/eval.jsonl` | Labelled questions | No |
| `data/eval/thresholds.json` | Calibrated detector thresholds | No |
| `data/eval/reports/` | Evaluation and benchmark reports | No |
| `logs/monitoring.db` | Questions, recovery attempts, index events | No |
| `logs/healing_traces.jsonl` | Full per-question traces | No |

## 6. Key interfaces

- `Retriever.retrieve(query, k)`: dense, BM25 and strategy-wrapped retrievers all satisfy it, so strategies swap freely.
- `RetrievalStrategy(hybrid, expand_queries, rerank, top_k)` selects which pieces a search uses.
- `SelfHealingRAG.ask(question) -> HealedAnswer` (outcome `ok`, `healed` or `fallback`, with attempts and events).
- `IndexRegistry` (promote, rollback) and `HealingStore` (SQLite) hold the decisions and history.

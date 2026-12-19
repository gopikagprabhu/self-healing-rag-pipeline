# Design decisions and why

| Decision | Reason | Cost |
|---|---|---|
| Plain Python core, no LangChain or LlamaIndex | Every step is visible and testable; failure detection needs access to scores that frameworks hide | More code to maintain |
| Local models only (bge-small, MiniLM cross-encoder, Ollama) | Free, private, reproducible | A 4B LLM is weaker and a noisier judge than a hosted model |
| Chunk size counted in words | Simple, deterministic, no tokenizer dependency | Not the model's real limit; sizes above about 350 words can be truncated by bge-small (the indexer warns) |
| Evaluation labels are source file + evidence phrases, not chunk IDs | Labels survive re-chunking, which the optimizer relies on | Phrases must appear verbatim in the cleaned text |
| Dev/test split; thresholds and index choices use dev only | Prevents tuning on the data used to report results | Needs enough labelled questions for both halves |
| Thresholds calibrated from dev data (best-F1 cut-off) | Cosine and reranker scales differ per model and corpus | Only as good as the dev set |
| Reranker "probe" decides cause and quality | One cross-encoder pass tells both whether the right chunk exists in the candidates and how good the context is | Extra latency on questions that look unhealthy |
| Accept a fix only if quality rises, otherwise roll back | A "fix" can make things worse; the measured gate keeps the system from degrading itself | Needs a quality signal that works without labels (reranker score) |
| Fallback instead of guessing on bad context | A wrong confident answer is worse than "not found" | Some answerable questions are declined |
| Shared attempt budget | Bounds latency and LLM cost per question | Some failures need more attempts than allowed |
| Index versions in a registry, rollback by one write | A bad promotion must be cheap to undo | Old versions occupy disk until deleted |
| API read-only except /ask, no auth, localhost | Safe default for a local tool | Not deployable as-is on a network |
| Benchmark reports intervals and paired differences | With small n, point estimates mislead | Honest results look less impressive |
| Failure injection breaks only the dense stage | Creates failures the healing tools can plausibly fix, in a repeatable way | Gains there do not predict real-world gains |

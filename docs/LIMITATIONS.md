# Limitations

Know these before quoting any result from this project.

## Evidence
- **No published results.** The automated tests (fakes) prove the logic works. They do not prove that self-healing improves answers on real documents. Only `scripts/benchmark.py` on your held-out test split can show that.
- **Small samples.** A test set of 10-20 answerable questions gives confidence intervals wide enough that most differences are noise. Prefer more labelled questions over more tuning.
- **Single corpus, single run.** One set of documents, one model combination. Results may not transfer to other documents or models, and LLM output varies between runs even at temperature 0.

## Measurement
- **"Correct" is a proxy.** For answerable questions it means: answered, and a cited chunk contains the labelled evidence phrase. It does not read the answer. A correct answer that cites the wrong chunk is scored wrong (`citation_miss`); a wrong answer that cites the right chunk is scored right.
- **LLM judge is noisy.** The optional faithfulness, relevance and correctness judge is a 4B model, possibly judging its own output. It has a self-check on known pairs for relevance and correctness only (not faithfulness). Treat judged numbers as rough.
- **"Not found" detection is textual.** An answer counts as an abstention only if it contains the fixed not-found sentence.
- **Failure injection is synthetic.** Scrambled ranking, dropped results and typos are deliberate. They test that the recovery ladder works; they are not a model of your real failures.
- **Unfair-by-design comparison.** The baseline is dense-only; the self-healing system also has keyword search, a reranker and query expansion. Part of any gain is those tools, not the healing logic.

## Technical
- Chunk sizes are in words, not tokens. Very long chunks can be truncated by the embedding model (a warning is logged).
- The optimizer evaluates dense retrieval only and tries a fixed grid of sizes.
- Health thresholds (fallback above 25%, healed above 40%, at least 20 questions) are placeholders; tune them to your traffic. Questions your documents cannot answer always produce fallbacks.
- English-oriented models. Other languages need different embedding and reranker models.
- Tables, images and scanned PDFs are not understood. Scanned pages without a text layer yield nothing.
- The API serves one question at a time, has no authentication and a manual-refresh dashboard.
- Deleting index data on Windows can fail if another process holds the files open.
- Tested mainly on Linux with fakes; real models, Windows and large corpora are untested by the automated suite.

## Privacy and safety
- Everything stays local, but evaluation reports and traces can quote your documents. They are git-ignored; keep them out of public repositories.
- LLM answers can be wrong even with citations. Verify anything important against the source passage.

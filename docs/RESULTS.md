# Results

**Not yet measured.** Fill this in from your own run; do not copy numbers from anywhere else.

## How to produce it
```powershell
python scripts/evaluate.py --calibrate              # dev split
python scripts/compare_strategies.py --calibrate    # dev split
python scripts/benchmark.py --split test            # run once, for reporting
```
Do not change thresholds or settings after looking at the test report; if you must, treat it as dev data and collect fresh test questions.

## Setup (copy from the top of the generated report)
- Date:
- Index (chunk size / overlap):
- Models (LLM, embedder, reranker):
- Questions (answerable / unanswerable):
- Dataset fingerprint:

## Paste the benchmark report here


## What I conclude (write after reading the confidence intervals)
- Where self-healing helped, with the question-by-question counts and sign-test p-value:
- Where it did not help or made things worse:
- Most common error cause per system (from the error table):
- What I would change next:

import json
from pathlib import Path

import pytest

from shrag.evaluation.dataset import EvalCase
from shrag.evaluation.evaluator import evaluate_retrieval, save_report
from shrag.models import Chunk
from shrag.retrieval.indexer import build_index
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.vector_store import VectorStore

CORPUS = {
    "python.txt": "Python is a programming language used for data science.",
    "cats.txt": "Cats are small furry pets that purr and chase mice.",
    "rag.txt": "Retrieval augmented generation finds passages before answering.",
}


@pytest.fixture
def retriever(tmp_path: Path, embedder) -> DenseRetriever:
    store = VectorStore(tmp_path / "chroma", "eval-test", embedder.model_name)
    chunks = [Chunk(f"{n}-c0", n, n, text, 0) for n, text in CORPUS.items()]
    build_index(chunks, embedder, store)
    return DenseRetriever(embedder, store)


CASES = [
    EvalCase("good", "Which programming language is used for data science?", True, "Python",
             "python.txt", ("programming language",)),
    # Labelled evidence lives in python.txt, but the question is about cats: a retrieval miss at k=1.
    EvalCase("miss", "Tell me about furry cats that purr", True, "x", "python.txt", ("data science",)),
    EvalCase("nope", "What is the capital of Mars?", False),
]


def test_summary_metrics(retriever) -> None:
    evaluation = evaluate_retrieval(retriever, CASES, k_values=(1, 3), context_size=1)
    summary = evaluation.summary()
    assert (summary["n_answerable"], summary["n_unanswerable"]) == (2, 1)
    assert summary["hit@1"] == 0.5  # 'good' hits at rank 1, 'miss' does not
    assert summary["hit@3"] == 1.0  # all 3 chunks come back, so 'miss' is found by k=3
    assert summary["recall@3"] == 1.0
    assert summary["precision@1"] == 0.5
    assert 0.5 < summary["mrr"] < 1.0
    assert summary["context_failure_rate"] == 0.5


def test_failures_lists_questions_missing_from_context(retriever) -> None:
    evaluation = evaluate_retrieval(retriever, CASES, k_values=(1, 3), context_size=1)
    assert [r.case.case_id for r in evaluation.failures()] == ["miss"]


def test_unanswerable_cases_are_excluded_from_metrics_but_scored(retriever) -> None:
    evaluation = evaluate_retrieval(retriever, CASES, k_values=(3,), context_size=1)
    assert "unanswerable_mean_top1" in evaluation.summary()
    only_unanswerable = evaluate_retrieval(retriever, CASES[2:], k_values=(3,), context_size=1)
    with pytest.raises(ValueError, match="no answerable"):
        only_unanswerable.summary()


@pytest.mark.parametrize("ks, ctx", [((), 1), ((0, 3), 1), ((3,), 0), ((3,), 4)])
def test_invalid_settings(retriever, ks, ctx) -> None:
    with pytest.raises(ValueError):
        evaluate_retrieval(retriever, CASES, k_values=ks, context_size=ctx)


def test_save_report_writes_readable_json(retriever, tmp_path: Path) -> None:
    evaluation = evaluate_retrieval(retriever, CASES, k_values=(1, 3), context_size=1)
    path = tmp_path / "reports" / "r.json"
    save_report(evaluation, path, {"index": "eval-test"})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["meta"]["index"] == "eval-test" and len(data["cases"]) == 3
    row = {c["id"]: c for c in data["cases"]}
    assert row["good"]["first_relevant_rank"] == 1 and row["good"]["context_hit"] is True
    assert row["miss"]["context_hit"] is False and row["nope"]["context_hit"] is None

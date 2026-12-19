import random

import pytest

from shrag.benchmark import records as R
from shrag.benchmark.injection import CONDITIONS, QueryTypos, RankScrambler, TopDropper, add_typos
from shrag.benchmark.judge import LLMJudge, judge_controls, judge_record, parse_verdict
from shrag.benchmark.records import build_record
from shrag.benchmark.report import BASE, HEAL, render_markdown
from shrag.benchmark.runner import baseline_ask, healing_ask, run_system
from shrag.benchmark.summary import Rate, paired_comparison, sign_test_p, summarize, wilson_interval
from shrag.evaluation.dataset import EvalCase
from shrag.generation.answerer import Answer, BaselineRAG, Citation
from shrag.generation.prompts import NOT_FOUND
from tests.test_recovery import ScriptedLLM, Stub, build, dense_list, hit

ANS = EvalCase("a1", "q", True, "the answer", "a.txt", ("text of c4",), "test")  # evidence lives in chunk c4
UNANS = EvalCase("u1", "q", False, split="test")


def answer(retrieved_ids, context_ids, cited_ids=(), answerable=True) -> Answer:
    pick = lambda ids: [hit(i, 0.5) for i in ids]  # noqa: E731
    cites = [Citation(n, h.chunk) for n, h in enumerate(pick(cited_ids), 1)]
    return Answer("q", "txt" if answerable else NOT_FOUND, answerable, cites, pick(retrieved_ids), pick(context_ids))


# ---------------------------------------------------------------- injection

class Fixed:
    def __init__(self, n=10):
        self.hits, self.seen = dense_list(0.9) + [hit(f"c{i}", 0.1) for i in range(6, n)], []

    def retrieve(self, query, k):
        self.seen.append((query, k))
        return list(self.hits[:k])


def test_scrambler_keeps_the_same_chunks_in_a_repeatable_different_order() -> None:
    inner = Fixed()
    first = RankScrambler(inner).retrieve("q", 8)
    again = RankScrambler(inner).retrieve("q", 8)
    ids = lambda hs: [h.chunk.chunk_id for h in hs]  # noqa: E731
    assert ids(first) == ids(again) and sorted(ids(first)) == sorted(ids(inner.hits[:8]))
    assert ids(first) != ids(inner.hits[:8])


def test_dropper_hides_the_best_results_and_still_returns_k() -> None:
    inner = Fixed()
    hits = TopDropper(inner, 3).retrieve("q", 4)
    assert [h.chunk.chunk_id for h in hits] == ["c3", "c4", "c5", "c6"] and inner.seen == [("q", 7)]
    with pytest.raises(ValueError):
        TopDropper(inner, 0)


def test_typos_are_deterministic_and_leave_short_words_alone() -> None:
    text = "how long is the refund window"
    out = add_typos(text, 1.0, random.Random(1))
    assert out != text and [out.split()[0], out.split()[2]] == ["how", "is"]  # words under 4 letters untouched
    assert add_typos(text, 1.0, random.Random(1)) == out
    assert sorted(out.replace(" ", "")) == sorted(text.replace(" ", ""))  # letters moved, none lost
    assert add_typos("is it ok", 1.0, random.Random(0)) == "is it ok"
    inner = Fixed()
    QueryTypos(inner).retrieve(text, 3)
    QueryTypos(inner).retrieve(text, 3)
    assert inner.seen[0] == inner.seen[1] and inner.seen[0][0] != text
    with pytest.raises(ValueError):
        QueryTypos(inner, rate=0)


def test_clean_condition_changes_nothing() -> None:
    inner = Fixed()
    assert CONDITIONS["clean"](inner) is inner and set(CONDITIONS) == {"clean", "scrambled", "dropped_top3", "typos"}


# ------------------------------------------------------------ error labelling

@pytest.mark.parametrize("case, ans, correct, category", [
    (ANS, answer(["c4"], ["c4"], ["c4"]), True, R.OK),
    (ANS, answer(["c0", "c1"], ["c0"], ["c0"]), False, R.RETRIEVAL_MISS),
    (ANS, answer(["c0", "c4"], ["c0"], ["c0"]), False, R.RANKING_MISS),
    (ANS, answer(["c4"], ["c4"], [], answerable=False), False, R.GENERATION_MISS),
    (ANS, answer(["c4", "c0"], ["c4", "c0"], ["c0"]), False, R.CITATION_MISS),
    (UNANS, answer(["c0"], ["c0"], ["c0"]), False, R.FALSE_ANSWER),
    (UNANS, answer(["c0"], ["c0"], [], answerable=False), True, R.OK),
])
def test_every_wrong_answer_gets_one_root_cause(case, ans, correct, category) -> None:
    rec = build_record("s", "clean", case, ans, "x", 1.0)
    assert (rec.correct, rec.category) == (correct, category)


def test_a_right_answer_citing_the_wrong_source_is_not_correct() -> None:
    wrong_source = EvalCase("a2", "q", True, "x", "other.txt", ("text of c4",), "test")
    rec = build_record("s", "clean", wrong_source, answer(["c4"], ["c4"], ["c4"]), "x", 1.0)
    assert not rec.correct and rec.category == R.RETRIEVAL_MISS


# ---------------------------------------------------------------- statistics

def test_wilson_interval_is_wide_for_small_n_and_sane_at_the_edges() -> None:
    lo, hi = wilson_interval(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert wilson_interval(10, 10)[1] == 1.0 and wilson_interval(0, 10)[0] == 0.0
    assert Rate(0, 0).text() == "n/a" and "(5/10)" in Rate(5, 10).text()


def test_sign_test_uses_only_disagreements() -> None:
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 0) == 0.0625 and sign_test_p(3, 3) == 1.0
    assert sign_test_p(8, 1) < 0.05


def rec(case_id, correct, system="s", answerable=True, **kw):
    base = dict(system=system, condition="c", case_id=case_id, question="q", answerable=answerable,
                outcome="ok", answered=True, correct=correct, category=R.OK if correct else R.RANKING_MISS,
                evidence_in_candidates=True, evidence_in_context=correct, cited_evidence=correct, total_ms=10.0)
    return R.QuestionRecord(**{**base, **kw})


def test_paired_comparison_counts_each_kind_of_agreement() -> None:
    a = [rec("1", True), rec("2", False), rec("3", False), rec("4", True)]
    b = [rec("1", True), rec("2", True), rec("3", False), rec("4", False)]
    p = paired_comparison(a, b)
    assert (p.both_right, p.both_wrong, p.only_b_right, p.only_a_right) == (1, 1, 1, 1) and p.p_value == 1.0


def test_summarize_separates_answerable_from_unanswerable() -> None:
    rows = [rec("1", True), rec("2", False), rec("3", True, answerable=False, answered=False, evidence_in_context=False)]
    s = summarize(rows)
    assert (s["overall_correct"].k, s["overall_correct"].n) == (2, 3)
    assert (s["answerable_correct"].k, s["answerable_correct"].n) == (1, 2)
    assert (s["unanswerable_abstained"].k, s["unanswerable_abstained"].n) == (1, 1)
    assert s["errors"][R.RANKING_MISS] == 1 and s["p95_ms"] == 10.0


# --------------------------------------------------------------------- judge

def test_parse_verdict_accepts_only_yes_or_no() -> None:
    assert parse_verdict("YES") is True and parse_verdict("  no.") is False
    assert parse_verdict("Yes, because...") is True
    assert parse_verdict("maybe") is None and parse_verdict("") is None and parse_verdict("nothing") is None


def test_judge_record_fills_fields_and_skips_abstentions() -> None:
    judge = LLMJudge(ScriptedLLM(["YES", "NO", "YES", "YES"]))  # relevance x2, faithful, matches
    ans = answer(["c4", "c0"], ["c4", "c0"], ["c4"])
    record = build_record("s", "clean", ANS, ans, "ok", 1.0)
    judge_record(judge, ANS, ans, record)
    assert record.context_relevance == 0.5 and record.faithful is True and record.judged_correct is True
    none = build_record("s", "clean", ANS, answer([], [], answerable=False), "ok", 1.0)
    judge_record(judge, ANS, answer([], [], answerable=False), none)
    assert none.faithful is None and none.context_relevance is None


def test_unparsable_judge_replies_are_counted_not_guessed() -> None:
    judge = LLMJudge(ScriptedLLM(["hmm"]))
    assert judge.relevant("q", "p") is None and judge.unparsed == 1


class WordJudge:
    """Says YES when the passage shares a long word with the question, or the answers are equal."""

    model_name = "word-judge"

    def generate(self, system, user):
        if "PASSAGE:" in user:
            q = user.split("QUESTION:\n")[1].split("\n\nPASSAGE")[0].lower().split()
            p = user.split("PASSAGE:\n")[1].split("\n\nDoes")[0].lower().split()
            return "YES" if {w for w in q if len(w) > 4} & set(p) else "NO"
        e = user.split("EXPECTED ANSWER:\n")[1].split("\n\nGIVEN")[0]
        g = user.split("GIVEN ANSWER:\n")[1].split("\n\nDoes")[0]
        return "YES" if e == g else "NO"


def test_judge_controls_measure_the_judge_on_known_verdicts() -> None:
    cases = [EvalCase(f"c{i}", f"what about topic{w}", True, f"answer {w}", "a.txt", (f"fact on topic{w} here",), "dev")
             for i, w in enumerate(["alpha", "bravo", "charlie"])]
    out = judge_controls(LLMJudge(WordJudge()), cases)
    assert out["n"] == 3 and out["relevance"] == 1.0 and out["correctness"] == 1.0
    assert judge_controls(LLMJudge(WordJudge()), cases[:1])["n"] == 0


# -------------------------------------------------------------------- runner

def test_baseline_and_healing_are_scored_on_the_same_questions() -> None:
    cases = [ANS, UNANS]
    heal_rag, _, _ = build(dense_list(0.4), scores={"c4": 3.0}, replies=("Answer [1].",))
    base_rag = BaselineRAG(Stub(dense_list(0.4)), ScriptedLLM(["Answer [1]."]), 6, 2)
    seen = []
    base = run_system(BASE, "clean", baseline_ask(base_rag), cases)
    heal = run_system(HEAL, "clean", healing_ask(heal_rag), cases, on_record=seen.append)
    assert [r.case_id for r in base] == [r.case_id for r in heal] == ["a1", "u1"] and len(seen) == 2
    assert not base[0].correct and base[0].category == R.RANKING_MISS  # c4 never reaches the 2-chunk context
    assert heal[0].correct and heal[0].outcome == "healed" and heal[0].n_attempts == 1
    assert heal[0].initial_failure == "poor_ranking"
    assert base[1].category == R.FALSE_ANSWER  # the baseline answers an unanswerable question


def test_system_errors_stop_the_run_instead_of_counting_as_wrong_answers() -> None:
    def down(question):
        raise RuntimeError("Ollama is not running")

    with pytest.raises(RuntimeError):
        run_system(BASE, "clean", down, [ANS])


# -------------------------------------------------------------------- report

def test_report_shows_counts_intervals_pairs_causes_and_caveats() -> None:
    a = [rec("1", False), rec("2", False, answerable=False, answered=True, category=R.FALSE_ANSWER)]
    b = [rec("1", True), rec("2", True, answerable=False, answered=False)]
    text = render_markdown({"questions": 2}, {"typos": {BASE: a, HEAL: b}}, {"relevance": 0.95})
    for expected in ["Condition: typos", "(1/1) [", "healing fixed 2", "ranking_miss", "false_answer",
                     "Judge self-check", "Small test sets", "sign test"]:
        assert expected in text

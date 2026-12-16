from pathlib import Path

import pytest

from shrag.evaluation.dataset import (
    DatasetError,
    load_dataset,
    parse_cases,
    select_split,
    validate_against_corpus,
)
from shrag.models import Document

GOOD = (
    '{"id":"q1","question":"Return window?","expected_answer":"30 days","source":"a/policy.txt",'
    '"evidence":"within 30 days"}'
)


def test_valid_case_with_defaults() -> None:
    (case,), errors = parse_cases([GOOD])
    assert errors == [] and case.answerable and case.split == "dev"
    assert case.evidence == ("within 30 days",)


def test_comments_blank_lines_and_windows_paths() -> None:
    line = GOOD.replace("a/policy.txt", "a\\\\policy.txt")
    cases, errors = parse_cases(["# note", "", line])
    assert errors == [] and cases[0].source == "a/policy.txt"


def test_unanswerable_case() -> None:
    cases, errors = parse_cases(['{"id":"u1","question":"Capital of Mars?","answerable":false}'])
    assert errors == [] and not cases[0].answerable and cases[0].evidence == ()


@pytest.mark.parametrize(
    "line, message",
    [
        ("not json", "invalid JSON"),
        ('{"id":"x","question":"q","expected_answer":"a"}', "need 'source' and 'evidence'"),
        ('{"id":"x","question":"q","answerable":false,"source":"a.txt"}', "must not have"),
        (GOOD.replace('"evidence"', '"evidnce"'), "unknown field"),
        (GOOD[:-1] + ',"split":"train"}', "'split' must be one of"),
        ('{"id":"x","question":"q","expected_answer":"a","source":"a","evidence":[1]}', "evidence"),
    ],
)
def test_invalid_lines_report_line_number(line: str, message: str) -> None:
    cases, errors = parse_cases(["# header", line])
    assert cases == [] and errors[0].startswith("line 2:") and message in errors[0]


def test_duplicate_ids_are_rejected() -> None:
    cases, errors = parse_cases([GOOD, GOOD])
    assert len(cases) == 1 and "duplicate id" in errors[0]


def test_load_dataset_reads_bom_and_lists_all_errors(tmp_path: Path) -> None:
    good = tmp_path / "ok.jsonl"
    good.write_text(GOOD + "\n", encoding="utf-8-sig")
    assert load_dataset(good)[0].case_id == "q1"

    bad = tmp_path / "bad.jsonl"
    bad.write_text("nope\nalso nope\n", encoding="utf-8")
    with pytest.raises(DatasetError) as info:
        load_dataset(bad)
    assert "line 1" in str(info.value) and "line 2" in str(info.value)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="no questions"):
        load_dataset(empty)


def test_validate_against_corpus_finds_label_mistakes() -> None:
    docs = [Document("d", "a/policy.txt", "Items may be returned  WITHIN 30 days of delivery.")]
    (case,), _ = parse_cases([GOOD])
    assert validate_against_corpus([case], docs) == []  # case and spacing are ignored

    (typo,), _ = parse_cases([GOOD.replace("within 30 days", "within 3O days")])
    assert "not found in a/policy.txt" in validate_against_corpus([typo], docs)[0]

    (wrong,), _ = parse_cases([GOOD.replace("a/policy.txt", "missing.txt")])
    assert "source 'missing.txt' not found" in validate_against_corpus([wrong], docs)[0]


def test_select_split() -> None:
    test_line = GOOD.replace('"q1"', '"q2"')[:-1] + ',"split":"test"}'
    cases, errors = parse_cases([GOOD, test_line])
    assert errors == []
    assert [c.case_id for c in select_split(cases, "dev")] == ["q1"]
    assert [c.case_id for c in select_split(cases, "test")] == ["q2"]
    assert len(select_split(cases, "all")) == 2
    with pytest.raises(ValueError):
        select_split(cases, "train")

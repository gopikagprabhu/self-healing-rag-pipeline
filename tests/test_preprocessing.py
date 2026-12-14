from shrag.preprocessing.cleaner import clean_text


def test_joins_lines_and_keeps_paragraphs() -> None:
    assert clean_text("one\ntwo   three\n\n\nfour") == "one two three\n\nfour"


def test_repairs_hyphenation_and_ligatures() -> None:
    assert clean_text("retrie-\nval ﬁles") == "retrieval files"


def test_keeps_error_codes() -> None:
    assert clean_text("Error E-4012\x00") == "Error E-4012"

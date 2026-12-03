"""Sentence splitter: abbreviations, citations, decimals, initials, placeholders, blank lines."""
from rrlir.preprocess.sentences import prepare_document, split_sentences
from rrlir.types import Document


def test_abbreviations_and_honorifics_do_not_split() -> None:
    text = "Mr. Justice R. K. Sharma heard the appeal. The Hon'ble Court held Sec. 302 IPC applies."
    assert split_sentences(text) == [
        "Mr. Justice R. K. Sharma heard the appeal.",
        "The Hon'ble Court held Sec. 302 IPC applies.",
    ]


def test_case_name_v_does_not_split() -> None:
    text = "Sharma v. State of UP was decided earlier. Costs were awarded."
    assert split_sentences(text) == [
        "Sharma v. State of UP was decided earlier.",
        "Costs were awarded.",
    ]


def test_rs_abbreviation_and_decimal_do_not_split() -> None:
    text = "He paid Rs. 1.5 lakh. Then he left."
    assert split_sentences(text) == ["He paid Rs. 1.5 lakh.", "Then he left."]


def test_numbered_reference_without_space_does_not_split() -> None:
    text = "Section 302.1 applies. The court agreed."
    assert split_sentences(text) == ["Section 302.1 applies.", "The court agreed."]


def test_single_capital_initials_do_not_split() -> None:
    text = "K. S. Rao filed it. He lost."
    assert split_sentences(text) == ["K. S. Rao filed it.", "He lost."]


def test_dotted_acronyms_do_not_split() -> None:
    text = "The U.S. Supreme Court ruled on it. It was final."
    # U.S. is a dotted acronym: no split there; the split after "it." remains.
    assert split_sentences(text) == ["The U.S. Supreme Court ruled on it.", "It was final."]


def test_scc_citation_mid_sentence_does_not_split() -> None:
    assert split_sentences("The rule in (2004) 5 SCC 1. the court relied on it.") == [
        "The rule in (2004) 5 SCC 1. the court relied on it."
    ]


def test_ellipsis_does_not_split() -> None:
    text = "The case was long... It ended. Then rest."
    assert split_sentences(text) == ["The case was long... It ended.", "Then rest."]


def test_real_boundaries_with_question_and_exclamation() -> None:
    assert split_sentences("Was it proper? Yes it was! The end.") == [
        "Was it proper?", "Yes it was!", "The end."
    ]


def test_placeholders_do_not_cause_splits_without_punctuation() -> None:
    text = "The appeal <FRAGMENT_SUPPRESSED> is allowed. Costs follow <CITATION>. The end is near."
    assert split_sentences(text) == [
        "The appeal <FRAGMENT_SUPPRESSED> is allowed.",
        "Costs follow <CITATION>.",
        "The end is near.",
    ]


def test_blank_line_splits_paragraphs() -> None:
    assert split_sentences("First part here\n\nSecond part here.") == ["First part here", "Second part here."]


def test_min_chars_drops_short_pieces() -> None:
    assert split_sentences("Ok. Yes it is.", min_chars=5) == ["Yes it is."]


def test_naive_mode_splits_after_abbreviation() -> None:
    assert split_sentences("Sec. 302 applies.", mode="naive") == ["Sec.", "302 applies."]


def test_unknown_mode_raises() -> None:
    try:
        split_sentences("x", mode="bogus")  # type: ignore[arg-type]
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_prepare_document_fills_only_when_missing() -> None:
    doc = Document(doc_id="d", text="One sentence here. Another one.")
    prepare_document(doc)
    assert doc.sentences == ["One sentence here.", "Another one."]
    given = Document(doc_id="e", text="ignored text.", sentences=["Given."])
    prepare_document(given)
    assert given.sentences == ["Given."]


def test_sentence_final_citation_splits():
    text = "This view was taken in State v. Ram, (2004) 5 SCC 1. The court then held otherwise."
    assert split_sentences(text) == [
        "This view was taken in State v. Ram, (2004) 5 SCC 1.",
        "The court then held otherwise.",
    ]


def test_no_abbreviation_only_before_number():
    assert split_sentences("See Appeal No. 5 of 2001 here. The answer is no. The court agreed.") == [
        "See Appeal No. 5 of 2001 here.",
        "The answer is no.",
        "The court agreed.",
    ]

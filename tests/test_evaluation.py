"""Regression cases for evidence and abstention conventions."""

import json

import pytest

from research_rag.chunking import Chunk
from research_rag.citations import validate
from research_rag.data import load, references
from research_rag.evaluation import normalize, score


def annotation(answer, ev):
    return {
        "answer": dict(
            unanswerable=False,
            extractive_spans=[],
            free_form_answer="",
            yes_no=answer,
            evidence=ev,
        )
    }


def test_boolean_and_freeform():
    a = annotation(False, ["first"])
    b = annotation(True, ["second"])
    c = annotation(None, [])
    c["answer"]["free_form_answer"] = "explanation"
    refs = list(references({"answers": [a, b, c]}))
    assert refs == [
        ("boolean", "No", ["first"]),
        ("boolean", "Yes", ["second"]),
        ("abstractive", "explanation", []),
    ]
    assert normalize("The C.A.T!") == "cat"


def test_separate_references():
    q = {
        "answers": [
            annotation(True, ["missing", "FLOAT SELECTED table"]),
            annotation(False, ["second"]),
        ]
    }
    row = dict(
        method="C",
        answer="Yes",
        citations=["c"],
        requested=["c"],
        valid=["c"],
        included=["c"],
        ranked=["c"],
    )
    m = score(row, q, {"c": Chunk("c", "p", "s", "second", "second", "x", "t")})
    assert m["answer_f1"] == m["evidence_f1"] == m["unmatched"] == m["nontext"] == 1


def test_unanswerable():
    row = validate('{"abstain":true,"answer":"","citations":[]}', {}, [])
    assert row["error"] is None
    row.update(included=[], ranked=[], method="B")
    m = score(row, {"answers": [{"answer": {"unanswerable": True}}]}, {})
    assert m["answer_f1"] == 1 and m["evidence_f1"] == 1
    assert not m["answerable"] and m["recall"] is None and m["validity"] is None


def test_duplicate_question(tmp_path):
    q = dict(question="Q", question_id="id", answers=[annotation(True, [])])
    p = dict(title="Title", abstract="Some words", full_text=[], qas=[q, q])
    (tmp_path / "dev.json").write_text(json.dumps({"p": p}))
    with pytest.raises(ValueError):
        load("dev", tmp_path)


@pytest.mark.parametrize("predicted", ["Yes", "No", "Unanswerable", "new text"])
def test_mixed_group_is_independent_of_prediction_and_reference_order(predicted):
    boolean = annotation(True, [])
    free = annotation(None, [])
    free["answer"]["free_form_answer"] = "new text"
    none = {"answer": {"unanswerable": True}}
    row = dict(
        method="A", answer=predicted, citations=[], ranked=[], valid=[], requested=[]
    )
    for answers in (
        [boolean, free],
        [free, boolean],
        [boolean, none],
        [none, free, boolean],
    ):
        assert score(row, {"answers": answers}, {})["answer_type"] == "mixed"
    # Conflicting yes/no values are still the same annotation type.
    assert (
        score(row, {"answers": [boolean, annotation(False, [])]}, {})["answer_type"]
        == "boolean"
    )


def test_dataset_statistics(monkeypatch):
    from research_rag.data import Paper
    from scripts import analyze_results

    paper = Paper("p", "Title", (("Abstract", ("one two", "three")),))
    q = {
        "question_id": "q",
        "question": "Is it?",
        "answers": [
            annotation(True, ["one two"]),
            annotation(False, ["FLOAT SELECTED table", "unknown"]),
        ],
    }
    monkeypatch.setattr(analyze_results, "load", lambda split: {"p": (paper, [q])})
    stats = analyze_results.inspect_dataset("test")
    assert stats["papers"] == stats["questions"] == stats["multiple"] == 1
    assert stats["paragraphs"] == stats["boolean"] == stats["annotations"] == 2
    assert stats["document_words"] == 3
    assert stats["matched"] == stats["nontext"] == stats["unmatched"] == 1

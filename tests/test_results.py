"""Check released observations offline, without model or data downloads."""

import csv
import json
from pathlib import Path
from statistics import mean

import pytest


@pytest.mark.parametrize(
    "name,count,papers", [("benchmark", 100, 93)]
)
def test_release(name, count, papers):
    folder = Path(__file__).resolve().parents[1] / "results" / name
    rows = list(
        map(json.loads, (folder / "predictions.jsonl").read_text().splitlines())
    )
    assert (
        len(rows) == len({(r["question_id"], r["method"]) for r in rows}) == 5 * count
    )
    assert len({r["paper_id"] for r in rows}) == papers
    assert len({r["question_id"] for r in rows}) == count
    assert all(
        set(r["citations"]) <= set(r["included"]) <= set(r["ranked"]) for r in rows
    )
    with (folder / "metrics.csv").open() as f:
        summary = {r["method"]: r for r in csv.DictReader(f) if r["group"] == "all"}
    for method in "ABCDE":
        part = [r for r in rows if r["method"] == method]
        assert len(part) == count
        for key in ("answer_f1", "em", "recall", "validity", "evidence_f1", "total_s"):
            scores = [r[key] for r in part if r[key] is not None]
            cell = summary[method][key]
            if scores:
                assert float(cell) == pytest.approx(mean(scores))
            else:
                assert cell == ""


@pytest.mark.parametrize(
    "name,counts",
    [
        ("benchmark", [38, 12, 8, 5, 37]),
    ],
)
def test_fixed_cohorts(name, counts):
    from collections import Counter

    folder = Path("results") / name
    types = ["extractive", "abstractive", "boolean", "none", "mixed"]
    with (folder / "answer_types.csv").open() as stream:
        groups = {r["question_id"]: r["answer_type"] for r in csv.DictReader(stream)}
    assert Counter(groups.values()) == Counter(dict(zip(types, counts)))
    with (folder / "metrics.csv").open() as stream:
        metrics = {(r["method"], r["group"]): r for r in csv.DictReader(stream)}
    rows = list(
        map(json.loads, (folder / "predictions.jsonl").read_text().splitlines())
    )
    for method in "ABCDE":
        scores = {
            r["question_id"]: r["answer_f1"] for r in rows if r["method"] == method
        }
        assert scores.keys() == groups.keys()
        for kind, n in zip(types, counts):
            values = [scores[q] for q in groups if groups[q] == kind]
            summary = metrics[method, kind]
            assert len(values) == int(summary["n"]) == n
            if n:
                assert float(summary["answer_f1"]) == pytest.approx(mean(values))
            else:
                assert summary["answer_f1"] == ""


def test_archived_observations():
    """Catch changes to any original Kaggle outputs, including raw generations."""
    from hashlib import sha256

    for line in Path("results/SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert sha256(Path(name).read_bytes()).hexdigest() == digest

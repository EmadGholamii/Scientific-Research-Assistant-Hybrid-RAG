import json
import re

import pytest

from research_rag.chunking import chunks
from research_rag.citations import validate
from research_rag.config import Config
from research_rag.data import Paper
from research_rag.evaluation import evidence, f1, score
from research_rag.hybrid_retrieval import fuse
from research_rag.pipeline import Pipeline

paper = Paper("p", "Title", (("Body", ("blue whale", "red bird", "fish")),))
cid = "p/0/0/0"


class Tokenizer:
    def __call__(self, s, **kwargs):
        return dict(offset_mapping=[m.span() for m in re.finditer(r"\S+", s)])

    def encode(self, s, **kwargs):
        return s.split()


class Emb:
    tok = Tokenizer()

    def __call__(self, texts):
        return [[float("blue" in s), 1.0] for s in texts]


class Fake:
    window = 1000

    def rank(self, q, ids, source):
        return ids[::-1]

    def prompt(self, q, context, direct):
        return [direct] + context

    def generate(self, prompt, tokens):
        return json.dumps(
            dict(
                answer="whale",
                citations=[] if prompt[0] else [prompt[1]["id"]],
                abstain=False,
            )
        ), 7


def test_chunks():
    source = chunks(paper, Tokenizer(), 1)
    assert len(source) == 5 and source[cid].original == "blue whale"
    assert source["p/0/0/1"].text == "whale"


def test_fusion():
    assert fuse(["x", "z"], ["y", "z"], 60) == ["z", "x", "y"]
    with pytest.raises(ValueError):
        Config(k=50)


@pytest.mark.parametrize("method", "ABCDE")
def test_path(method):
    pipe = Pipeline(paper, Config(), Emb(), Fake(), Fake())
    row = pipe.ask("blue", method)
    assert not row["abstain"]
    if method in "BCD":
        assert row["ranked"][0] == cid
    if method == "E":
        assert row["ranked"][-1] == cid
    if method == "A":
        assert row["included"] == []
    q = {
        "answers": [
            {"answer": dict(unanswerable=True)},
            {
                "answer": dict(
                    unanswerable=False,
                    extractive_spans=["whale"],
                    evidence=["blue whale"],
                )
            },
        ]
    }
    metrics = score(row, q, pipe.source)
    assert metrics["answer_f1"] == metrics["em"] == 1
    if method == "B":
        assert metrics["evidence_f1"] == metrics["mrr"] == metrics["coverage"] == 1


@pytest.mark.parametrize(
    "raw", ["x", "{}", "[]", '{"answer":"ok","citations":[1],"abstain":false}']
)
def test_bad(raw):
    assert validate(raw, {}, [])["error"] == "schema"


def test_reject():
    raw = json.dumps(dict(answer="ok", citations=[cid], abstain=False))
    assert validate(raw, chunks(paper, Tokenizer()), [])["abstain"]
    assert validate(raw, {}, [cid])["error"]
    assert f1("The blue, whale", "whale whale") == 0.5
    assert evidence([], []) == (1, None, None)


def test_budget_drops_unseen_citation():
    pipe = Pipeline(paper, Config(budget=2), Emb(), Fake(), Fake())
    row = pipe.ask("blue", "B")
    assert len(row["ranked"]) == 3 and row["included"] == [cid]
    raw = json.dumps(dict(answer="red", citations=[row["ranked"][1]], abstain=False))
    assert validate(raw, pipe.source, row["included"])["error"] == "invalid citation"
    pipe.gen.window = pipe.cfg.tokens
    with pytest.raises(ValueError, match="budget"):
        pipe.ask("blue", "D")


def test_repeatable_sample_without_labels():
    from research_rag.data import sample

    data = {"p": (paper, [{"question_id": str(i)} for i in range(25)])}
    before = sample(data, Config())
    data["p"][1].reverse()
    assert before == sample(data, Config())
    assert len(before["p"]) == 12

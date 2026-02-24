"""Loopback-only QASPER browser with optional neural inference."""

import argparse
import json
import re
from dataclasses import asdict
from functools import lru_cache

from research_rag.config import Config
from research_rag.data import load
from research_rag.embeddings import Encoder
from research_rag.generation import Generator
from research_rag.pipeline import Pipeline
from research_rag.reranking import Reranker
from research_rag.sparse_retrieval import terms


class Preview:
    """Offline sentence selection for inspecting BM25 provenance."""

    window = 10000

    def __call__(self, s, **kwargs):
        return dict(offset_mapping=[m.span() for m in re.finditer(r"\S+", s)])

    def encode(self, s, **kwargs):
        return s.split()

    def prompt(self, q, context, direct):
        return (q, context)

    def generate(self, prompt, tokens):
        q, context = prompt
        words = {w for w in terms(q) if len(w) > 3}
        matches = [
            (len(set(terms(s)) & words), s, item["id"])
            for item in context
            for s in re.split(r"(?<=[.!?])\s+", item["text"])
        ]
        hits, s, cid = max(matches, default=(0, "", ""))
        return json.dumps(
            dict(
                answer=s if hits else "Unanswerable",
                citations=[cid] if hits else [],
                abstain=not hits,
            )
        ), 0


def interface(neural: bool = False):
    import gradio as gr

    data = load("dev")
    if neural:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        enc, rank, gen = Encoder(device), Reranker(device), Generator(device)
    else:
        enc = rank = None
        gen = Preview()

    @lru_cache(maxsize=1)
    def index(pid):
        return Pipeline(data[pid][0], Config(), enc, rank, gen)

    def answer(pid, q, method):
        pipe = index(pid)
        r = pipe.ask(q, method)
        return (
            r["answer"],
            [asdict(pipe.source[i]) for i in r["citations"]],
            [
                dict(id=i, text=pipe.source[i].text, in_prompt=i in r["included"])
                for i in r["ranked"]
            ],
            {
                key: r[key]
                for key in ("retrieval_s", "generation_s", "total_s", "error")
            },
        )

    papers = [(p.title, pid) for pid, (p, _) in data.items()]
    modes = [("BM25", "B")]
    if neural:
        modes.extend(
            [("Direct", "A"), ("Dense", "C"), ("Hybrid", "D"), ("Reranked", "E")]
        )
    return gr.Interface(
        answer,
        [
            gr.Dropdown(papers, value=papers[0][1], label="Paper"),
            gr.Textbox(label="Question", value=data[papers[0][1]][1][0]["question"]),
            gr.Dropdown(modes, value="B", label="Retrieval"),
        ],
        [
            gr.Textbox(label="Answer"),
            gr.JSON(label="Cited paragraphs"),
            gr.JSON(label="Retrieved chunks"),
            gr.JSON(label="Seconds after indexing and validation status"),
        ],
        title="QASPER | "
        + ("Qwen research assistant" if neural else "Offline BM25 sentence preview"),
        flagging_mode="never",
        analytics_enabled=False,
    )


def replay():
    """Browse paired GPU outputs against their local QASPER paragraphs."""
    from pathlib import Path

    import gradio as gr

    data = load("test")
    rows = {}
    questions = {}
    for line in Path("results/benchmark/predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        paper, qs = data[row["paper_id"]]
        qid = row["question_id"]
        questions[qid] = (
            paper.pid
            + " · "
            + next(q["question"] for q in qs if q["question_id"] == qid)
        )
        rows[qid, row["method"]] = row

    def inspect(qid: str, method: str):
        r = rows[qid, method]
        paper = data[r["paper_id"]][0]
        paragraphs = {pid: (section, text) for pid, section, text in paper.paragraphs()}

        def resolve(cid):
            pid = cid.rsplit("/", 1)[0]
            section, text = paragraphs[pid]
            return dict(
                id=cid,
                title=paper.title,
                section=section,
                paragraph=text,
                in_prompt=cid in r["included"],
            )

        return (
            r["answer"],
            [resolve(i) for i in r["citations"]],
            [resolve(i) for i in r["ranked"]],
            {
                k: r[k]
                for k in (
                    "answer_f1",
                    "evidence_f1",
                    "retrieval_s",
                    "generation_s",
                    "total_s",
                    "error",
                )
            },
        )

    first = next(
        k for k in questions if rows[k, "C"]["em"] and rows[k, "C"]["citations"]
    )
    return gr.Interface(
        inspect,
        [
            gr.Dropdown(
                [(v, k) for k, v in questions.items()],
                value=first,
                label="Paper and question",
            ),
            gr.Radio(
                [
                    ("Direct", "A"),
                    ("BM25", "B"),
                    ("Dense", "C"),
                    ("Hybrid", "D"),
                    ("Reranked", "E"),
                ],
                value="C",
                label="Method",
            ),
        ],
        [
            gr.Textbox(label="Recorded answer"),
            gr.JSON(label="Cited paragraphs"),
            gr.JSON(label="Retrieved parent paragraphs"),
            gr.JSON(label="Recorded scores and seconds"),
        ],
        title="QASPER | Kaggle benchmark replay",
        description="Saved predictions from 100 test questions. Timings are from the original T4 session.",
        flagging_mode="never",
        analytics_enabled=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--neural", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = p.parse_args()
    app = replay() if args.replay else interface(args.neural)
    app.launch(server_name="127.0.0.1", share=False)

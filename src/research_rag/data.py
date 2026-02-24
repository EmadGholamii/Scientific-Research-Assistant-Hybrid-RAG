"""Keep question annotations separate from the inference document."""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .config import Config


@dataclass(frozen=True)
class Paper:
    pid: str
    title: str
    sections: tuple[tuple[str, tuple[str, ...]], ...]

    def paragraphs(self):
        for s, (section, paras) in enumerate(self.sections):
            for i, text in enumerate(paras):
                if text.strip():
                    yield f"{self.pid}/{s}/{i}", section, text


def load(split: str, root: Path = Path("data/raw")) -> dict:
    raw = json.loads((root / f"{split}.json").read_text())
    seen = set()
    out = {}
    for pid, p in raw.items():
        sections = [("Abstract", (p["abstract"] or "",))]
        for part in p["full_text"]:
            if not isinstance(part["paragraphs"], list):
                raise ValueError(pid)
            sections.append(
                (part["section_name"] or "Untitled", tuple(part["paragraphs"]))
            )
        paper = Paper(pid, p["title"], tuple(sections))
        if not paper.title or not list(paper.paragraphs()):
            raise ValueError(pid)
        for q in p["qas"]:
            if (
                not q["answers"]
                or not q["question"].strip()
                or q["question_id"] in seen
            ):
                raise ValueError(q["question_id"])
            seen.add(q["question_id"])
        out[pid] = (paper, p["qas"])
    return out


def references(q: dict):
    for item in q["answers"]:
        a = item["answer"]
        if a["unanswerable"]:
            yield "none", "Unanswerable", []
            continue
        if a["extractive_spans"]:
            kind, answer = "extractive", ", ".join(a["extractive_spans"])
        elif a["free_form_answer"]:
            kind, answer = "abstractive", a["free_form_answer"]
        elif isinstance(a["yes_no"], bool):
            kind, answer = "boolean", "Yes" if a["yes_no"] else "No"
        else:
            raise ValueError(q["question_id"])
        yield kind, answer, a["evidence"]


def sample(data: dict, c: Config) -> dict[str, list[str]]:
    """Select IDs without inspecting labels and group by paper for index reuse."""
    rows = sorted((pid, q["question_id"]) for pid, (_, qs) in data.items() for q in qs)
    random.Random(c.seed).shuffle(rows)
    groups = defaultdict(list)
    for pid, qid in rows[: c.limit]:
        groups[pid].append(qid)
    return groups

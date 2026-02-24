"""Split by tokenizer offsets while preserving exact paragraph provenance."""

from dataclasses import dataclass

from .data import Paper


@dataclass(frozen=True)
class Chunk:
    id: str
    paragraph: str
    section: str
    text: str
    original: str
    paper_id: str
    title: str


def chunks(paper: Paper, tokenizer, limit: int = 510) -> dict[str, Chunk]:
    out = {}
    for pid, section, text in paper.paragraphs():
        offsets = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )["offset_mapping"]
        if not offsets:
            continue
        start = 0
        while start < len(offsets):
            end = min(len(offsets), start + limit)
            while end > start:
                piece = text[
                    offsets[start][0] if start else 0 : offsets[end][0]
                    if end < len(offsets)
                    else None
                ]
                if (
                    len(
                        tokenizer.encode(piece, add_special_tokens=False, verbose=False)
                    )
                    <= limit
                ):
                    break
                end -= 1
            if end <= start:
                raise ValueError("unable to split")
            cid = f"{pid}/{start}"
            out[cid] = Chunk(cid, pid, section, piece, text, paper.pid, paper.title)
            start = end
    if not out:
        raise ValueError("empty document")
    return out

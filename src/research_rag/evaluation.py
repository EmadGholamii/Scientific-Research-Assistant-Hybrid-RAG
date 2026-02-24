"""QASPER-compatible answer and evidence overlap plus retrieval diagnostics."""

import re
import string
from collections import Counter

from .data import references


def normalize(s: str) -> str:
    clean = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", clean).split())


def f1(a: str, b: str) -> float:
    x, y = normalize(a).split(), normalize(b).split()
    overlap = sum((Counter(x) & Counter(y)).values())
    return 2 * overlap / (len(x) + len(y)) if overlap else 0.0


def evidence(pred: list, gold: list):
    hits = len(set(pred) & set(gold))
    return (
        2 * hits / (len(pred) + len(gold)) if pred or gold else 1.0,
        hits / len(pred) if pred else None,
        hits / len(gold) if gold else None,
    )


def score(row: dict, q: dict, source: dict) -> dict:
    refs = list(references(q))
    ans = row["answer"]
    # Type membership depends only on the annotations, including abstentions.
    kinds = {kind for kind, _, _ in refs}
    kind = next(iter(kinds)) if len(kinds) == 1 else "mixed"
    af = max(f1(ans, a) for _, a, _ in refs)
    direct = row["method"] == "A"

    def texts(key):
        return list(dict.fromkeys(source[i].original for i in row[key]))

    ef, ep, er = max(
        (evidence(texts("citations"), ev) for _, _, ev in refs), key=lambda x: x[0]
    )
    all_ev = [s for _, _, ev in refs for s in ev]
    nontext = sum("FLOAT SELECTED" in s for s in all_ev)
    textual = [s for s in all_ev if "FLOAT SELECTED" not in s]
    available = {c.original for c in source.values()}
    gold = set(textual) & available
    ranks = [
        i for i, cid in enumerate(row["ranked"], 1) if source[cid].original in gold
    ]
    hits = len(set(texts("ranked")) & gold)
    eligible = gold and not direct
    return dict(
        answer_f1=af,
        answer_type=kind,
        em=int(any(normalize(ans) == normalize(a) for _, a, _ in refs)),
        answerable=any(k != "none" for k, _, _ in refs),
        nontext=nontext,
        unmatched=sum(t not in available for t in textual),
        recall=hits / len(gold) if eligible else None,
        precision=hits / len(row["ranked"]) if eligible and row["ranked"] else None,
        mrr=(1 / ranks[0] if ranks else 0) if eligible else None,
        coverage=int(gold <= set(texts("included"))) if eligible else None,
        validity=len(row["valid"]) / len(row["requested"])
        if row["requested"] and not direct
        else None,
        evidence_f1=None if direct else ef,
        evidence_precision=None if direct else ep,
        evidence_recall=None if direct else er,
    )

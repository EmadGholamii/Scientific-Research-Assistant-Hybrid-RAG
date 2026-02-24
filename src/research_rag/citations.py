"""Fail closed on malformed or untraceable responses."""

import json


def validate(raw: str, source: dict, included: list[str], direct: bool = False) -> dict:
    result = dict(
        answer="Unanswerable",
        abstain=True,
        citations=[],
        requested=[],
        valid=[],
        error=None,
    )
    try:
        d = json.loads(raw)
        if (
            type(d) is not dict
            or set(d) != {"answer", "abstain", "citations"}
            or type(d["abstain"]) is not bool
            or not isinstance(d["answer"], str)
            or not isinstance(d["citations"], list)
            or not all(isinstance(i, str) for i in d["citations"])
        ):
            raise ValueError
    except (ValueError, RecursionError):
        return dict(result, error="schema")
    ids = d["citations"]
    good = [
        i
        for i in ids
        if i in included
        and i in source
        and source[i].id == i
        and source[i].text in source[i].original
        and i.startswith(source[i].paragraph + "/")
    ]
    result.update(requested=ids, valid=good)
    if ids != good or (direct and ids):
        return dict(result, error="invalid citation")
    if d["abstain"]:
        return dict(result, error="cited abstention" if ids else None)
    if (not direct and not ids) or d["answer"].strip().lower() in ("", "unanswerable"):
        return dict(result, error="inconsistent response")
    return dict(
        result,
        answer=d["answer"].strip(),
        abstain=False,
        citations=list(dict.fromkeys(ids)),
    )

import re

from rank_bm25 import BM25Okapi


def terms(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold()) or [""]


class Sparse:
    def __init__(self, source: dict):
        self.ids = list(source)
        self.index = BM25Okapi([terms(c.text) for c in source.values()])

    def search(self, q: str, n: int) -> list[str]:
        scores = self.index.get_scores(terms(q))
        return [self.ids[i] for i in (-scores).argsort(kind="stable")[:n]]

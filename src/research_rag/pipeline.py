"""Shared online path for evaluation and the interface."""

from time import perf_counter

from .chunking import chunks
from .citations import validate
from .dense_retrieval import Dense
from .hybrid_retrieval import fuse
from .sparse_retrieval import Sparse


class Pipeline:
    def __init__(self, paper, config, encoder, reranker, generator):
        self.cfg = config
        self.source = chunks(paper, encoder.tok if encoder else generator)
        self.sparse = Sparse(self.source)
        self.dense = Dense(self.source, encoder) if encoder else None
        self.reranker = reranker
        self.gen = generator

    def retrieve(self, q: str, method: str) -> list[str]:
        c = self.cfg
        if method not in list("ABCDE"):
            raise ValueError(method)
        if method == "A":
            return []
        if method in "BDE":
            ids = self.sparse.search(q, c.pool)
        if method in "CDE":
            dense = self.dense.search(q, c.pool)
            ids = dense if method == "C" else fuse(ids, dense, c.rrf)
        if method == "E":
            ids = self.reranker.rank(q, ids[: c.rerank], self.source)
        return ids[: c.k]

    def ask(self, q: str, method: str) -> dict:
        if not q.strip():
            raise ValueError("empty question")
        start = perf_counter()
        ranked = self.retrieve(q, method)
        retrieval = perf_counter() - start
        context = []
        prompt = self.gen.prompt(q, context, method == "A")
        budget = min(self.cfg.budget, self.gen.window - self.cfg.tokens)
        if len(prompt) > budget:
            raise ValueError("question exceeds budget")
        for cid in ranked:
            candidate = context + [dict(id=cid, text=self.source[cid].text)]
            packed = self.gen.prompt(q, candidate, False)
            if len(packed) <= budget:
                context, prompt = candidate, packed
        included = [x["id"] for x in context]
        before = perf_counter()
        raw, count = self.gen.generate(prompt, self.cfg.tokens)
        generation = perf_counter() - before
        response = validate(raw, self.source, included, method == "A")
        return dict(
            response,
            raw=raw,
            method=method,
            ranked=ranked,
            included=included,
            prompt_tokens=len(prompt),
            tokens=count,
            retrieval_s=retrieval if method != "A" else None,
            generation_s=generation,
            total_s=perf_counter() - start,
        )

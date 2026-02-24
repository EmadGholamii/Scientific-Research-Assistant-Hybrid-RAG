from .embeddings import RANK, Encoder


class Reranker(Encoder):
    def __init__(self, device: str):
        super().__init__(device, RANK)

    def rank(self, q: str, ids: list[str], source: dict) -> list[str]:
        pairs = [(q, source[i].text) for i in ids]
        scores = []
        for i in range(0, len(pairs), 8):
            scores.extend(self.forward(pairs[i : i + 8]).logits.flatten().tolist())
        return sorted(ids, key=dict(zip(ids, scores)).get, reverse=True)

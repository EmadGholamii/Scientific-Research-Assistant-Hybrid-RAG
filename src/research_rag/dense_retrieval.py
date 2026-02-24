import faiss
import numpy as np


class Dense:
    """Cache normalized vectors inside a per-paper exact cosine index."""

    def __init__(self, source: dict, encode):
        self.ids = list(source)
        self.encode = encode
        vectors = self.unit([c.text for c in source.values()])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def unit(self, texts: list[str]):
        x = np.array(self.encode(texts), dtype="float32", order="C", copy=True)
        faiss.normalize_L2(x)
        return x

    def search(self, q: str, n: int) -> list[str]:
        x = self.unit(["Represent this sentence for searching relevant passages: " + q])
        return [self.ids[i] for i in self.index.search(x, n)[1][0] if i >= 0]

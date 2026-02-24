from collections import Counter


def fuse(a: list[str], b: list[str], constant: int) -> list[str]:
    scores = Counter()
    for ranking in (a, b):
        for i, cid in enumerate(ranking, 1):
            scores[cid] += 1 / (constant + i)
    return sorted(scores, key=scores.get, reverse=True)

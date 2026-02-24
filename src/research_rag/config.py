from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    split: str = "dev"
    limit: int | None = 12
    seed: int = 16
    k: int = 5
    pool: int = 30
    rrf: int = 60
    rerank: int = 15
    budget: int = 2304
    tokens: int = 128

    def __post_init__(self):
        if self.split not in ("dev", "test") or (
            self.limit is not None and (type(self.limit) is not int or self.limit < 1)
        ):
            raise ValueError("split or sample size")
        if (
            any(
                type(n) is not int or n < 1
                for n in (
                    self.k,
                    self.pool,
                    self.rrf,
                    self.rerank,
                    self.budget,
                    self.tokens,
                )
            )
            or not self.k <= self.rerank <= self.pool
            or type(self.seed) is not int
        ):
            raise ValueError("invalid retrieval or generation settings")

    @classmethod
    def read(cls, name: str):
        """Profiles share retrieval and decoding settings."""
        if name == "smoke":
            return cls()
        if name in ("benchmark", "full"):
            return cls(split="test", limit=100 if name == "benchmark" else None)
        raise ValueError(f"Unknown profile: {name}")

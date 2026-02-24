"""Pinned BGE encoders. Use the same device throughout the session."""

EMBED = "BAAI/bge-small-en-v1.5"
RANK = "BAAI/bge-reranker-base"
GEN = "Qwen/Qwen3-4B-Instruct-2507"
REVISIONS = {
    EMBED: "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    RANK: "2cfc18c9415c912f9d8155881c133215df768a70",
    GEN: "cdbee75f17c01a7cc42f958dc650907174af0554",
}


class Encoder:
    def __init__(self, device: str, name: str = EMBED):
        from transformers import (
            AutoModel,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.tok = AutoTokenizer.from_pretrained(name, revision=REVISIONS[name])
        cls = AutoModel if name == EMBED else AutoModelForSequenceClassification
        self.model = (
            cls.from_pretrained(name, revision=REVISIONS[name], use_safetensors=True)
            .to(device)
            .eval()
        )
        self.device = device

    def forward(self, texts: list):
        import torch

        with torch.inference_mode():
            batch = self.tok(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            return self.model(**batch)

    def __call__(self, texts: list[str]):
        import numpy as np

        return np.concatenate(
            [
                self.forward(texts[i : i + 16]).last_hidden_state[:, 0].cpu().numpy()
                for i in range(0, len(texts), 16)
            ]
        )

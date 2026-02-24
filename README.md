# Scientific Research Assistant with Hybrid RAG

Given a paper and a question, can a language model find the right paragraphs, answer accurately and cite evidence a reader can inspect? This project compares five approaches on [QASPER](docs/evaluation.md#dataset-and-attribution) using the same open-weight generator. The local Gradio app shows answers, cited paragraphs, retrieved passages and latency side by side.

**Key result.** Dense retrieval found the most gold evidence. Hybrid retrieval had the highest observed answer F1, but its 0.004 lead over dense was inconclusive. Reranking increased mean retrieval time from 9 to 286 ms without improving answer F1.

## How it works

```mermaid
flowchart LR
  P[Paper] --> I[Paragraphs and stable IDs]
  I --> B[BM25]
  I --> D[BGE + FAISS]
  B --> H[Rank fusion]
  D --> H
  H --> R[Cross-encoder]
  B & D & H & R --> C[Budgeted context]
  C --> G[Qwen3]
  Q[Question alone] --> G
  G --> V[JSON and citation checks]
  V --> A[Answer with sources or abstention]
```

- **Retrieval.** Each paper has reusable BM25 and FAISS indexes. [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) encodes passages and queries. Hybrid search combines two rankings with reciprocal rank fusion. The optional [BGE reranker](https://huggingface.co/BAAI/bge-reranker-base) rescores the leading 15 candidates.
- **Generation.** [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) receives up to five chunks in a 2,304-token prompt. The direct baseline receives the question alone. Gold annotations stay outside inference.
- **Verification.** Each cited ID must occur in the prompt and resolve to its original paragraph. Malformed responses and failed checks trigger abstention. A valid ID can still point to irrelevant evidence.

## Results

The benchmark uses a seeded subset of **100 official test questions across 93 papers**, with 500 responses on a Tesla T4. QASPER v0.3 contains 5,049 questions across 1,585 papers. Retrieval metrics cover the 92 sampled questions with resolvable textual evidence.

| Method | Recall@5 | Answer F1 | Exact match | Valid IDs | Evidence F1 | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|
| Direct | N/A | 0.130 | 0.13 | N/A | N/A | 1.42 |
| BM25 | 0.408 | 0.347 | 0.18 | 0.966 | 0.427 | 4.84 |
| Dense | 0.521 | 0.362 | 0.17 | 0.994 | 0.485 | 4.64 |
| Hybrid | 0.484 | 0.366 | 0.20 | 0.971 | 0.443 | 4.82 |
| Reranked | 0.479 | 0.362 | 0.16 | 0.968 | 0.448 | 5.29 |

Mean time excludes model loading and indexing. Validity averages over responses that requested citations. The evaluation includes 16 responses rejected for invalid citations. Direct generation abstained on 97 questions.

![Answer F1 across the five fixed annotation groups](results/benchmark/types.png)

Each row contains the same questions for all methods. Mixed means the annotators used more than one answer type. Only five questions were unanimously unanswerable.

![Paired differences in retrieval recall, answer F1 and evidence F1](results/benchmark/intervals.png)

Each point subtracts the second method from the first. The intervals resample papers to keep related questions together. The hybrid minus dense answer F1 interval spans −5.5 to +6.4 percentage points.

[Evaluation protocol and examples](docs/evaluation.md) · [Scores and denominators](results/benchmark/metrics.csv) · [Original predictions](results/benchmark/predictions.jsonl)

## Run locally

Use Python 3.12 and uv from the repository root. The default installation supports analysis and replay without model weights.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python scripts/download_data.py
pytest -q
python demo/app.py --replay
```

Open the loopback address that Gradio prints. Select paper **1811.00051**, “Which ontologies did they use?” and **Dense**. The saved answer names the Wine, Consumer Electronics and Disease ontologies, with source `1811.00051/11/0/0`. Change the method to compare evidence for the same question.

For new questions, start `python demo/app.py` for a lightweight BM25 sentence preview. Live generation requires a compatible PyTorch installation and model downloads. On a CUDA machine with compatible PyTorch already installed, run `uv pip install -e ".[gpu]"` and then `python demo/app.py --neural`. The optional GPU dependencies are declared in [pyproject.toml](pyproject.toml). CPU generation loads FP32 weights and requires substantial RAM.

## Reproduce the analysis

```bash
sha256sum -c results/SHA256SUMS
python scripts/analyze_results.py
```

This checks the released test benchmark against the original data, downloads the pinned BGE tokenizer if needed, and rebuilds metrics, fixed type assignments, intervals and figures. The development smoke run remains in the private historical archive; its provenance is documented in the evaluation guide. For the historical JSONL files, join [answer_types.csv](results/benchmark/answer_types.csv) by question ID. The embedded `answer_type` field records the original scoring convention.

To reproduce the dataset statistics, use `python scripts/analyze_results.py --dataset-stats`.

The [benchmark notebook](notebooks/benchmark.ipynb) opens in review mode. It bundles the source for optional Kaggle execution. See [run versions, checksums and reproduction details](docs/evaluation.md#reproduction).

## Scope and limitations

The paper is supplied. The system does not search an entire corpus or interpret tables and figures. Token overlap can miss equivalent answers, and paragraph overlap cannot establish factual entailment. The small test subset and single inference run limit generalization.

## References

[Dasigi et al., QASPER](https://aclanthology.org/2021.naacl-main.365/) · [Lewis et al., RAG](https://arxiv.org/abs/2005.11401) · [Robertson and Zaragoza, BM25](https://doi.org/10.1561/1500000019) · [Cormack et al., reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114) · [FAISS](https://github.com/facebookresearch/faiss)

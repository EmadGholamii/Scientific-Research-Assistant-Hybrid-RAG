# Evaluation and reproducibility

## Protocol

Sort paper and question IDs, shuffle with Python seed 16, take the profile limit and group by paper for index reuse. Each question runs through methods A–E in order. The source identifier `paper/section/paragraph/token-start` uses zero-based coordinates, with the abstract in section zero. Only paragraphs exceeding 510 BGE content tokens split. Original text remains available for citation display and scoring.

BM25 uses case-folded word tokens. FAISS IndexFlatIP ranks normalized CLS vectors by cosine similarity. Fusion sums 1/(60 + rank) over up to 30 candidates from each ranker, starting at rank one. Ties follow insertion order, sparse first. The cross-encoder processes the top 15 fused pairs in batches of eight with a 512-token pair limit. Long pairs may be truncated.

The generator uses greedy decoding and at most 128 new tokens. The packer checks the rendered chat template after each proposed chunk and skips chunks that exceed the budget. The direct baseline may use model knowledge. Retrieval methods require citations for every accepted answer.

## Fixed answer groups

For each question, collect the distinct types of **all** reference annotations. A singleton set gives extractive, abstractive, boolean or unanswerable (`none`). More than one type yields `mixed`, including disagreements about answerability. Yes and No belong to the same type. The independent answerability split calls a question answerable if any reference gives an answer.

| Sample | Extractive | Abstractive | Boolean | Unanswerable | Mixed |
|---|---:|---:|---:|---:|---:|
| Development smoke | 6 | 4 | 0 | 0 | 2 |
| Test benchmark | 38 | 12 | 8 | 5 | 37 |

The historical scorer assigned the type of the best-matching answer, so 22 benchmark questions changed groups across methods. The analysis now recomputes types from QASPER and checks identical question membership across all methods. Use the corrected [test mapping](../results/benchmark/answer_types.csv) with the immutable benchmark JSONL. The development mapping and its predictions remain in the private historical archive. The correction preserves aggregate scores and all original generated text. New inference writes fixed types directly.

## Metrics

Each CSV row reports arithmetic means across questions with defined values. Columns ending in `_n` give denominators. Blank cells mean unavailable.

- **Answer.** Follow the QASPER v0.3 evaluator for answer construction and normalization. Join extractive spans with comma and space, use free text or Yes/No, and map abstention to Unanswerable. Lowercase, remove ASCII punctuation and English articles, then collapse whitespace. Token F1 uses multiset overlap and scores zero without overlap. Retain the maximum across annotations. Exact match accepts any normalized reference.
- **Retrieval.** Gold is the union of exactly matched textual evidence strings. Count distinct hits by parent paragraph. Recall divides by gold size and precision by returned chunk count. MRR uses the reciprocal of the first matching rank through five, zero on a miss. Coverage requires every resolvable gold paragraph in the packed prompt. Exclude direct generation and empty gold unions. The test sample contained 35 unmatched text entries and 28 non-text entries across annotations.
- **Citations.** Validity is the per-response fraction of requested ID occurrences that resolve in context, averaged over responses with parseable citations. Invalid IDs reject the entire response. Errors remain in scores and abstention counts. Compare deduplicated accepted parent paragraphs to each original evidence list, including unmatched and non-text evidence. Evidence F1 is twice the set intersection size divided by the combined list lengths. Two empty lists score one. Use the highest F1 independently of answer scoring and report precision and recall on that reference. Zero denominators are undefined. Direct generation has no citation metrics.
- **Efficiency.** Retrieval includes query encoding and reranking where applicable. Generation includes tensor creation through decoding. Total time also includes packing and validation. Index time repeats per paper and should be counted once. Peak allocated CUDA memory includes resident models. Fixed method order, shared models and warmup effects limit comparisons.
- **Uncertainty.** The [paired analysis](../results/benchmark/paired_intervals.csv) draws 93 papers with replacement 10,000 times using NumPy seed 16. Each replicate averages eligible paired question differences, keeping each selected paper's questions together. The 2.5th and 97.5th percentiles give exploratory intervals without multiple-comparison adjustment or model-seed variation.

## Reading individual predictions

Search the [test JSONL](../results/benchmark/predictions.jsonl) by question ID prefix. Each method has one row per question.

- **3588988f22.** Dense and hybrid identified all three ontologies. Both received exact match and full evidence credit for paragraph `1811.00051/11/0/0`.
- **b857f3e3f1.** Dense answered “3” and scored evidence F1 of one but answer F1 of zero. One reference spells out “three” and the others disagree. Normalization does not convert numerals.
- **4379a3ece3.** Reranking produced two valid citations but neither matched gold evidence. The model answered “No” about English-only datasets. One reference says “Yes” and two mark the question unanswerable.

Dense and hybrid both abstained on four of five unanimously unanswerable questions, and on 12 and 14 of 95 answerable questions respectively. This small sample gives a weak estimate of abstention performance. Twelve of the direct baseline's 13 exact matches came from abstentions that matched at least one reference.

## Reproduction

Both historical private Kaggle versions reached COMPLETE. Their prediction, environment and timing files matched the downloaded outputs. The public release contains the complete test benchmark; [SHA256SUMS](../results/SHA256SUMS) covers its three immutable source artifacts. The preliminary development smoke files remain in the private historical archive, not in this repository. Historical smoke hashes are listed below. The [dataset and attribution guide](#dataset-and-attribution) lists the official archives.

| Run | Split and scope | Responses | Compute | Cell time | Peak allocated |
|---|---|---:|---|---:|---:|
| Smoke v1 (archived) | Dev, 12 questions, 12 papers | 60 | BF16 with emulation allowed | 558.20 s | 5,236 MiB |
| [Benchmark v2](../results/benchmark/manifest.json) | Test, 100 questions, 93 papers | 500 | FP16 | 2,320.18 s | 5,192 MiB |

Both runs used a Tesla T4, 4-bit NF4 weights, Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 4.57.6, bitsandbytes 0.51.0, FAISS CPU 1.16.1 and NumPy 2.1.3. Cell times include setup and downloads, excluding scheduling and teardown. Five smoke responses hit the token cap and failed JSON validation. Version 2 checked native BF16 support and requested at most 20 answer words and two citations across methods. Those preferences were prompt instructions. Both profiles now use the v2 prompt.

| Model | Revision |
|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| BAAI/bge-small-en-v1.5 | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| BAAI/bge-reranker-base | `2cfc18c9415c912f9d8155881c133215df768a70` |

### Notebook provenance

| Notebook | SHA-256 |
|---|---|
| Archived smoke v1 | `7f1659747ae83a8c98b8b2f166106f51fde99944464bd83606becf50fab6c049` |
| Archived benchmark v2 | `21a5fbed0335ecde1ed0d10f2a1920b3d058ff9849709703d980b5d3f025ecca` |
| Public review and benchmark notebook | `7c22bd338d973aee428efebc43e4ce495362eb4fa8f3343e5548ca467d270e7f` |

The submitted snapshots remain private. The [public notebook](../notebooks/benchmark.ipynb) bundles the v2 inference path with the corrected scorer, current profiles and a local review mode. Run `python scripts/build_kaggle_notebook.py` from the repository root to regenerate it. The bundled package metadata installs the optional `gpu` extra without forcing a PyTorch or CUDA reinstall. The revised dependency bootstrap has not been rerun on a GPU; the historical execution evidence remains unchanged. For a fresh inference experiment, use a private Kaggle GPU session with internet access, select a [profile](../src/research_rag/config.py) and enable `run_inference`. The output folder contains predictions, a manifest and cell time. Pass that folder as an argument to `scripts/analyze_results.py` locally. Keep fresh runs separate from the archived observations. Model execution and timings can vary with hardware and library versions.

### Archived smoke artifact checksums

| File | SHA-256 |
|---|---|
| `predictions.jsonl` | `1624f0f5b430841b84a09fe076bc0f96e74bd8b56a2e70bf935899c9618c7725` |
| `manifest.json` | `e5d9cc53ed1d2e3fa9fcc5ca4bfd449cee35a209a85ef4b2249d0d20b7829cb8` |
| `session_seconds.txt` | `a4435d8d2d81257b400eb34e4d99c952c0302f23883385e1990c311b50fcd1ad` |
| `answer_types.csv` (derived) | `67f8f9e01c534b731ab6f675df809c0ead1a6abf740ebd0640e343f9f905b81b` |
| `metrics.csv` (derived) | `5391b679415c9e28804dab159d81a28b0276c64205d518b65738e44f02d5550e` |

## Dataset and attribution
Use the [AllenAI dataset card](https://huggingface.co/datasets/allenai/qasper) and cite [Dasigi et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.365/). The card specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Consult the original publications for rights to individual papers. Paper text comes from [S2ORC](https://aclanthology.org/2020.acl-main.447/).

Run `python scripts/download_data.py` from the repository root. The downloader checks the SHA-256 digests of the official [train/dev](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz) and [test/evaluator](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz) archives. Only the exact regular JSON members are copied to fixed paths under ignored data/raw. The bundled evaluator is never executed. Use `python scripts/analyze_results.py --dataset-stats` to reproduce the aggregate statistics below.

| Split | Papers | Questions | Sections | Paragraphs | Mean words per paper | Mean words per question | Multiple references |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train |888|2593|13338|47770|3855.5|8.38|82|
| Dev |281|1005|4077|13547|3588.1|7.96|744|
| Test |416|1451|6079|20233|3496.1|7.83|1427|

Sections include the abstract. Paragraphs exclude blank strings. Words use whitespace splitting. Counts below are per annotation except for the last three columns, which count evidence entries including repetitions.

| Split | Extractive | Free form | Boolean | Unanswerable | Without evidence | Exact paragraph | Unmatched text | Figure/table |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train |1363|622|409|281|367|3534|289|386|
| Dev |962|431|208|163|212|2349|206|253|
| Test |1817|878|493|366|444|4855|430|459|

Derived files contain diagnostic counts, IDs, model predictions and scores. The original paper collection and annotations stay local.

### Official archive checksums

| Official archive | Digest |
|---|---|
| qasper-train-dev-v0.3.tgz | `a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a` |
| qasper-test-and-evaluator-v0.3.tgz | `72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72` |

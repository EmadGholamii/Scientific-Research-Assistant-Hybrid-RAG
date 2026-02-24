"""Validate the paired sample, recompute scores and build tables and figures."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from research_rag.chunking import chunks
from research_rag.citations import validate
from research_rag.config import Config
from research_rag.data import load, references, sample
from research_rag.embeddings import EMBED, REVISIONS
from research_rag.evaluation import score

METRICS = [
    "recall",
    "precision",
    "mrr",
    "coverage",
    "answer_f1",
    "em",
    "validity",
    "evidence_precision",
    "evidence_recall",
    "evidence_f1",
    "retrieval_s",
    "generation_s",
    "total_s",
    "tokens",
    "peak_mib",
    "abstain",
]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(root: Path):
    from transformers import AutoTokenizer

    info = json.loads((root / "manifest.json").read_text())
    c = Config.read(info["profile"])
    check(
        info["config"] == asdict(c) and info["models"] == REVISIONS,
        "wrong profile or models",
    )
    data = load(c.split)
    groups = sample(data, c)
    expected = {
        (pid, qid, m) for pid, ids in groups.items() for qid in ids for m in "ABCDE"
    }
    check(
        len(expected) == 5 * info["questions"] and len(groups) == info["papers"],
        "sample count",
    )
    tokenizer = AutoTokenizer.from_pretrained(EMBED, revision=REVISIONS[EMBED])
    prev = None
    rows = []
    for line in (root / "predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        pid, qid, m = r["paper_id"], r["question_id"], r["method"]
        expected.remove((pid, qid, m))
        if pid != prev:
            paper, qs = data[pid]
            source = chunks(paper, tokenizer)
            labels = {q["question_id"]: q for q in qs}
            prev = pid
        check(set(r["included"]) <= set(r["ranked"]) <= source.keys(), "provenance")
        check(
            len(r["ranked"]) == (0 if m == "A" else min(c.k, len(source))),
            "ranking length",
        )
        check(
            0 < r["tokens"] <= c.tokens and 0 < r["prompt_tokens"] <= c.budget, "budget"
        )
        check(
            r["total_s"] >= r["generation_s"] > 0
            and (m == "A" or r["retrieval_s"] >= 0),
            "timings",
        )
        if info["device"] == "cuda":
            check(0 < r["peak_mib"] <= info["memory_bytes"] / 2**20, "gpu")
        for k, v in (
            validate(r["raw"], source, r["included"], m == "A")
            | score(r, labels[qid], source)
        ).items():
            if k == "answer_type":
                # Historical JSONL used the best-scoring reference. Keep it immutable.
                r[k] = v
            else:
                check(v == r[k], f"{qid} {k} mismatch")
        rows.append(r)
    check(not expected, "missing predictions")
    groups_by_method = [
        {r["question_id"]: r["answer_type"] for r in rows if r["method"] == method}
        for method in "ABCDE"
    ]
    check(all(g == groups_by_method[0] for g in groups_by_method), "type drift")
    return rows, info


def summarize(rows):
    out = []
    for method in "ABCDE":
        part = [r for r in rows if r["method"] == method]
        for group in [
            "all",
            "answerable",
            "unanswerable",
            "extractive",
            "abstractive",
            "boolean",
            "none",
            "mixed",
        ]:
            subset = [
                r
                for r in part
                if group
                in (
                    "all",
                    r["answer_type"],
                    "answerable" if r["answerable"] else "unanswerable",
                )
            ]
            d = dict(
                method=method,
                group=group,
                n=len(subset),
                errors=sum(bool(r["error"]) for r in subset),
            )
            for metric in METRICS:
                values = [r[metric] for r in subset if r[metric] is not None]
                d[metric] = mean(values) if values else None
                d[metric + "_n"] = len(values)
            out.append(d)
    return out


def differences(rows: list[dict], seed: int = 16):
    papers = sorted({r["paper_id"] for r in rows})
    groups = {p: i for i, p in enumerate(papers)}
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(papers), size=(10000, len(papers)))
    paired = {(r["question_id"], r["method"]): r for r in rows}
    for left, right in ("CB", "DC", "ED", "EC"):
        for metric in ("answer_f1", "recall", "evidence_f1"):
            sums = np.zeros(len(papers))
            counts = np.zeros(len(papers))
            for r in rows:
                if r["method"] != left or r[metric] is None:
                    continue
                idx = groups[r["paper_id"]]
                sums[idx] += r[metric] - paired[r["question_id"], right][metric]
                counts[idx] += 1
            sampled = counts[draws].sum(1)
            mask = sampled > 0
            low, high = np.quantile(
                sums[draws].sum(1)[mask] / sampled[mask], [0.025, 0.975]
            )
            yield (
                left + " minus " + right,
                metric,
                int(counts.sum()),
                sums.sum() / counts.sum(),
                low,
                high,
            )


def plots(root: Path, table: list[dict], intervals: list, info: dict):
    """Show comparable answer groups and uncertainty in paired differences."""
    import matplotlib.pyplot as plt

    names = ["Direct", "BM25", "Dense", "Hybrid", "Reranked"]
    types = {
        "extractive": "Extractive",
        "abstractive": "Abstractive",
        "boolean": "Boolean",
        "none": "Unanswerable",
        "mixed": "Mixed",
    }
    grid = {g: [r for r in table if r["group"] == g] for g in types}
    values = np.array([[r["answer_f1"] for r in grid[g]] for g in types], dtype=float)
    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    ax.imshow(values, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(5), names)
    ax.set_yticks(
        range(5), [f"{label}  (n={grid[g][0]['n']})" for g, label in types.items()]
    )
    for (i, j), v in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f"{v:.3f}" if np.isfinite(v) else "N/A",
            ha="center",
            va="center",
            color="white" if v > 0.56 else "#0a2540",
        )
    ax.set_title(
        f"Answer F1 by annotation type  ·  QASPER {info['config']['split']}  ·  {info['questions']} questions",
        pad=16,
        loc="left",
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    fig.savefig(root / "types.png", dpi=250)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True, layout="constrained")
    labels = dict(zip("ABCDE", names))
    for ax, metric, title in zip(
        axes,
        ("recall", "answer_f1", "evidence_f1"),
        (f"Recall@{info['config']['k']}", "Answer F1", "Evidence F1"),
    ):
        subset = [r for r in intervals if r[1] == metric]
        ax.axvline(0, color="#536779", ls="--", lw=1)
        for i, (_, _, _, delta, low, high) in enumerate(subset):
            ax.hlines(i, low * 100, high * 100, color="#007c83", lw=2)
            ax.scatter(delta * 100, i, color="#113355", s=36, zorder=3)
        ax.set_yticks(
            range(len(subset)),
            [labels[r[0][0]] + " − " + labels[r[0][-1]] for r in subset],
        )
        ax.set_title(title)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", alpha=0.17)
        ax.set_xlim(-22, 22)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.tick_params(length=0, pad=7)
    axes[0].invert_yaxis()
    axes[0].set_ylim(3.6, -0.6)
    fig.supxlabel(
        "Paired difference in percentage points with 95% paper bootstrap intervals",
        fontsize=11,
    )
    fig.savefig(root / "intervals.png", dpi=250)
    plt.close(fig)


def analyze(root: Path):
    rows, info = verify(root)
    table = summarize(rows)
    with (root / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    groups = {r["question_id"]: r["answer_type"] for r in rows}
    with (root / "answer_types.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question_id", "answer_type"])
        writer.writerows(sorted(groups.items()))
    if info["profile"] != "smoke":
        intervals = list(differences(rows))
        with (root / "paired_intervals.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["comparison", "metric", "questions", "delta", "low", "high"]
            )
            writer.writerows(intervals)
        plots(root, table, intervals, info)
    print(f"Verified {len(rows)} responses over {len(groups)} questions in {root}")


def inspect_dataset(split: str):
    """Aggregate structural dataset properties without releasing raw text."""
    papers = load(split)
    c = Counter(papers=len(papers), unmatched=0, nontext=0)
    for paper, qs in papers.values():
        ps = [t for _, _, t in paper.paragraphs()]
        c.update(
            sections=len(paper.sections),
            paragraphs=len(ps),
            document_words=sum(len(t.split()) for t in ps),
            questions=len(qs),
        )
        for q in qs:
            c.update(
                question_words=len(q["question"].split()),
                multiple=int(len(q["answers"]) > 1),
            )
            for kind, _, ev in references(q):
                c[kind] += 1
                c["annotations"] += 1
                c["with_evidence" if ev else "without_evidence"] += 1
                for e in ev:
                    c[
                        "nontext"
                        if "FLOAT SELECTED" in e
                        else "matched"
                        if e in ps
                        else "unmatched"
                    ] += 1
    return c


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", type=Path)
    parser.add_argument(
        "--dataset-stats", action="store_true", help="Print aggregate dataset counts."
    )
    args = parser.parse_args()
    if args.dataset_stats:
        if args.directories:
            parser.error("--dataset-stats cannot be combined with run directories")
        print(
            json.dumps(
                {s: inspect_dataset(s) for s in ("train", "dev", "test")}, indent=2
            )
        )
    else:
        for directory in args.directories or [Path("results/benchmark")]:
            analyze(directory)

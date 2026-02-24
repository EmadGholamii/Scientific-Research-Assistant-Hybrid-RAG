"""Run one frozen profile in a new directory, recording per-call diagnostics."""

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import asdict
from importlib.metadata import distributions
from pathlib import Path
from time import perf_counter

from research_rag.config import Config
from research_rag.data import load, sample
from research_rag.embeddings import REVISIONS, Encoder
from research_rag.evaluation import score
from research_rag.generation import Generator
from research_rag.pipeline import Pipeline
from research_rag.reranking import Reranker


def run(profile: str, out: Path, gpu: bool):
    start = perf_counter()
    import numpy as np
    import torch
    import transformers

    c = Config.read(profile)
    data = load(c.split)
    groups = sample(data, c)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if gpu and device != "cuda":
        raise RuntimeError("Kaggle GPU unavailable")
    cuda = device == "cuda"
    transformers.set_seed(c.seed)
    np.random.seed(c.seed)
    out.mkdir(parents=True, exist_ok=False)
    info = dict(
        profile=profile,
        config=asdict(c),
        models=REVISIONS,
        python=sys.version,
        device=device,
        papers=len(groups),
        questions=sum(map(len, groups.values())),
    )
    if cuda:
        info.update(
            gpu=torch.cuda.get_device_name(),
            capability=torch.cuda.get_device_capability(),
            bf16=torch.cuda.is_bf16_supported(including_emulation=False),
            memory_bytes=torch.cuda.mem_get_info()[1],
        )
    logging.info("%s", info)
    info["packages"] = (
        subprocess.check_output(
            [sys.executable, "-m", "pip", "list", "--format=json"], text=True
        )
        if gpu
        else [f"{d.name}=={d.version}" for d in distributions()]
    )
    enc = Encoder(device)
    rank = Reranker(device)
    gen = Generator(device)
    info.update(
        dtype=str(gen.dtype), quantization=gen.quant, startup_s=perf_counter() - start
    )
    with (out / "predictions.jsonl").open("x") as f:
        for i, (pid, qids) in enumerate(groups.items(), 1):
            paper, qs = data[pid]
            by_id = {q["question_id"]: q for q in qs}
            then = perf_counter()
            pipe = Pipeline(paper, c, enc, rank, gen)
            indexing = perf_counter() - then
            for qid in qids:
                q = by_id[qid]
                for method in "ABCDE":
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    row = pipe.ask(q["question"], method)
                    row.update(
                        question_id=qid,
                        paper_id=pid,
                        index_s=indexing,
                        peak_mib=torch.cuda.max_memory_allocated() / 2**20
                        if cuda
                        else None,
                    )
                    row.update(score(row, q, pipe.source))
                    print(json.dumps(row), file=f, flush=True)
            logging.info(
                "paper %d/%d elapsed %.1fs", i, len(groups), perf_counter() - start
            )
    info["runtime_s"] = perf_counter() - start
    (out / "manifest.json").write_text(json.dumps(info, indent=2))
    logging.info("Completed in %.1fs", info["runtime_s"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("profile", choices=["smoke", "benchmark", "full"])
    p.add_argument("out", type=Path)
    p.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    run(a.profile, a.out, a.gpu)

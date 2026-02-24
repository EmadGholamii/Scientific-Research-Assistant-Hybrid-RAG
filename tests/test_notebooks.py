"""Validate the public snapshot and the embedded sources without a GPU."""

import ast
import tomllib
from pathlib import Path

import nbformat

from scripts.build_kaggle_notebook import build


def test_notebook():
    book = nbformat.read("notebooks/benchmark.ipynb", as_version=4)
    nbformat.validate(book)
    assert book == build()
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
            assert cell.outputs == []
        if cell.id == "settings":
            assert "run_inference = False" in cell.source
        if cell.id == "bundle":
            files = ast.literal_eval(cell.source.removeprefix("files = "))
            for name, text in files.items():
                assert text == Path(name).read_text(encoding="utf-8")
                if name.endswith(".py"):
                    compile(text, name, "exec")


def test_gpu_extra():
    metadata = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    gpu = set(project["optional-dependencies"]["gpu"])
    assert gpu == {
        "transformers==4.57.6",
        "accelerate==1.15.0",
        "bitsandbytes==0.51.0",
        "faiss-cpu==1.16.1",
        "sentencepiece==0.2.2",
    }
    assert "rank-bm25==0.2.2" in project["dependencies"]
    assert Path("requirements.txt").read_text(encoding="utf-8").startswith("-e .")
    notebook = build()
    bundle = next(c for c in notebook.cells if c.id == "bundle")
    files = ast.literal_eval(bundle.source.removeprefix("files = "))
    assert files["pyproject.toml"] == Path("pyproject.toml").read_text(encoding="utf-8")
    run = next(c for c in notebook.cells if c.id == "run")
    assert 'call("-m", "pip", "install", "-q", ".[gpu]")' in run.source

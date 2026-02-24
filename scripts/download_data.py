"""Extract only named, checksum-verified JSON streams."""

import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
FILES = {
    "train-dev": "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a",
    "test-and-evaluator": "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72",
}


def download(root: Path, split: str):
    root.mkdir(exist_ok=True, parents=True)
    key = "test-and-evaluator" if split == "test" else "train-dev"
    path = root / f"qasper-{key}-v0.3.tgz"
    if not path.exists():
        with urllib.request.urlopen(BASE + path.name, timeout=90) as r:
            payload = r.read(30_000_000)
        if hashlib.sha256(payload).hexdigest() != FILES[key]:
            raise ValueError("Unexpected archive")
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[key]:
        raise ValueError(f"Checksum failed {path}")
    with tarfile.open(path) as archive:
        member = archive.getmember(f"qasper-{split}-v0.3.json")
        if not member.isfile() or member.size > 200_000_000:
            raise ValueError(member.name)
        (root / f"{split}.json").write_bytes(archive.extractfile(member).read())


if __name__ == "__main__":
    for split in sys.argv[1:] or ("train", "dev", "test"):
        if split not in ("train", "dev", "test"):
            raise ValueError(split)
        download(Path("data/raw"), split)

#!/usr/bin/env python3
"""Verify every packaged checkpoint and benchmark image by SHA-256."""

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


with (ROOT / "config/models_manifest.csv").open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
for row in rows:
    path = ROOT / row["relative_path"]
    assert path.is_file(), f"Missing: {path}"
    assert sha256(path) == row["sha256"], f"Hash mismatch: {path}"
print(f"Verified {len(rows)} model checkpoints.")

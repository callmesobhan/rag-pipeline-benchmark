"""Frozen JSONL dataset loading (with SHA-256 verification) and synthetic multi-hop QA generation."""

from rageval.datasets.generator import generate_synthetic_multihop_dataset
from rageval.datasets.loader import (
    compute_file_sha256,
    load_dataset,
    save_frozen_dataset,
    verify_dataset_hash,
)

__all__ = [
    "compute_file_sha256",
    "generate_synthetic_multihop_dataset",
    "load_dataset",
    "save_frozen_dataset",
    "verify_dataset_hash",
]

"""Versioned JSONL dataset loader with SHA-256 integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rageval.schemas import EvalCase


def compute_file_sha256(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dataset_hash(dataset_path: Path | str, expected_sha256: str | None = None) -> tuple[bool, str, bool]:
    """Verify dataset SHA-256 against `expected_sha256` or sibling `<name>.sha256` file.

    Returns `(matches, actual_digest, has_reference_hash)`.
    """
    p = Path(dataset_path)
    actual = compute_file_sha256(p)
    target = expected_sha256
    if target is None:
        sidecar = p.with_suffix(".sha256")
        if sidecar.exists():
            target = sidecar.read_text(encoding="utf-8").strip().split()[0]
    if target is None:
        return False, actual, False
    return actual.lower() == target.strip().lower(), actual, True


def load_dataset(
    dataset_path: Path | str,
    *,
    expected_sha256: str | None = None,
    strict_hash: bool = True,
) -> tuple[list[EvalCase], str]:
    """Load frozen JSONL evaluation cases and verify SHA-256 integrity.

    Under `strict_hash=True`, a missing sidecar / `expected_sha256` is an error (P1-4).
    """
    p = Path(dataset_path)
    ok, digest, has_ref = verify_dataset_hash(p, expected_sha256=expected_sha256)
    if strict_hash and not has_ref:
        raise ValueError(
            f"Missing SHA-256 hash for frozen dataset {p.name}: provide expected_sha256, "
            f"a sibling {p.with_suffix('.sha256').name}, or pass strict_hash=False."
        )
    if strict_hash and not ok:
        raise ValueError(
            f"SHA-256 mismatch for frozen dataset {p.name}: actual={digest}, expected={expected_sha256 or 'sidecar'}"
        )

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    with open(p, encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {p}: {exc}") from exc
            case = EvalCase.from_dict(obj)
            if case.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id {case.case_id!r} on line {line_no} of {p}")
            seen_ids.add(case.case_id)
            cases.append(case)
    return cases, digest


def save_frozen_dataset(cases: list[EvalCase], output_path: Path | str) -> tuple[Path, str]:
    """Write evaluation cases as canonical JSONL and emit a sibling `.sha256` hash file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(case.to_dict(), ensure_ascii=False, sort_keys=True) + "\n" for case in cases)
    digest = compute_file_sha256(out)
    sidecar = out.with_suffix(".sha256")
    sidecar.write_bytes(f"{digest}  {out.name}\n".encode())
    return out, digest

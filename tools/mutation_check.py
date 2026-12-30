"""Plant known bugs one at a time. `tests/test_release_acceptance.py` must catch every one."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUGS = [
    ("stats.py", "(1.0 + n_calib / n_unlab)", "1.0"),
    ("stats.py", "p * (m - rank)", "p * m"),
    ("stats.py", "return (extreme + 1) / (n_resamples + 1)", "return extreme / n_resamples"),
    ("stats.py", "if clusters and cid in clusters", "if False"),
    ("runner.py", "apply_holm(pairwise)", "pass"),
    ("runner.py", "0.0 if spec.higher_is_better else 1.0", "0.0"),
    ("metrics/ir.py", "math.log2(position + 1)", "math.log2(position + 2)"),
    ("metrics/ir.py", "if position <= 5:", "if position <= 10:"),
    ("metrics/ir.py", "max(rank, position + 1)", "rank"),
    ("metrics/ir.py", "first_hit_rank <= 5", "first_hit_rank <= 10"),
    ("metrics/entailment.py", "overlap_threshold: float = 0.45", "overlap_threshold: float = 0.30"),
    ("metrics/entailment.py", "if claim_neg != clause_neg:", "if False:"),
    ("metrics/citations.py", "if any(_check_entails(sent, oc.text) is True for oc in other_chunks)", "if other_chunks"),
    ("metrics/citations.py", "(uncited_factual if is_answerable else 0)", "0"),
    ("metrics/rgb.py", "len(words) >= 4", "len(words) >= 40"),
    ("metrics/numeric.py", "2 * shared >= len(q.statement_words)", "4 * shared >= len(q.statement_words)"),
    ("metrics/ragchecker.py", "if in_noise and not in_rel:", "if in_noise:"),
    ("metrics/ingestion.py", "low_density_threshold: int = 80", "low_density_threshold: int = 8"),
    ("judges/base.py", "return score if 0.0 <= score <= 1.0 else None", "return max(0.0, min(1.0, score))"),
    ("judges/base.py", "if isinstance(value, bool):", "if False:"),
    ("judges/consensus.py", "(val_a + val_b) / 2.0", "max(val_a, val_b)"),
    ("judges/consensus.py", "pass_threshold: float = 0.7", "pass_threshold: float = 0.2"),
    ("datasets/loader.py", "if case.case_id in seen_ids:", "if False:"),
    ("bench/score.py", "_NUMBER_RE.fullmatch(", "_NUMBER_RE.match("),
    ("bench/score.py", "if not m or (m[4] and not is_percent):", "if not m:"),
    ("bench/build.py", "cases.sort(key=lambda c: (c.metadata[\"split\"], c.case_id))", "pass"),
    ("bench/build.py", "\"case_id\": c.case_id, \"question\": c.question}", "\"case_id\": c.case_id, \"question\": c.question, \"track\": c.track}"),
    ("bench/score.py", "0.01 * abs(gold)", "0.1 * abs(gold)"),
    ("bench/score.py", "not pred.answerable and pred.error is None)\n        return", "not pred.answerable)\n        return"),
    ("bench/score.py", "if pred.error is not None or not pred.answerable:", "if pred.error is not None:"),
    ("bench/score.py", "(self._table(values).sum(0) / self.counts.sum(0)).mean()", "self._table(values).sum() / self.counts.sum()"),
    ("bench/score.py", "clusters[c.metadata[\"cluster_id\"]] for c in cases]", "i for i, c in enumerate(cases)]"),
    ("bench/score.py", "if counts != Counter(ids):", "if set(counts) != set(ids):"),
    ("bench/score.py", "if not set(p.cited) <= set(p.retrieved):", "if False:"),
    ("bench/baselines.py", "retriever == \"closed_book\")", "not shown)"),
    ("bench/speed.py", " or len(names) != 1:", ":"),
    ("bench/score.py", "if not held or not pred.retrieved or", "if not held or"),
    ("bench/score.py", "if c.case_id not in suspect:", "if True:"),
    ("bench/build.py", "withheld.update(remove)", "withheld.update()"),
    ("bench/build.py", "<= printed[1]\n", "<= 1e9\n"),
    ("bench/build.py", "elif gold & withheld:", "elif False:"),
    ("bench/validate.py", "balanced_accuracy(y[dev], score[dev] > t)", "balanced_accuracy(y, score > t) if (y[~dev] == y[dev]).all() else balanced_accuracy(y[~dev], score[~dev] > t)"),
    ("bench/validate.py", "int(c[\"support\"] != \"Complete\")", "int(c[\"support\"] == \"Incomplete\")"),
    ("bench/validate.py", "int(not r[key])", "int(r[key])"),
    ("bench/validate.py", 'r[f"answer_{system}"] or ""', 'r[f"answer_{system}"]'),
    ("runner.py", "            \"dataset_sha256\",\n            \"corpus_sha256\",", "            \"dataset_sha256\","),
    ("metrics/ingestion.py", "}  {name}\\n", "}\\n"),
    ("bench/speed.py", "hashlib.sha256(d.encode()).hexdigest()", "d"),
    ("runner.py", "if current_is_mock or force_resume or not any(r.is_mock for r in left):", "if False:"),
    ("runner.py", "{**prev, **new_inputs,", "{**prev,"),
    ("runner.py", "\"run\" if ingest_corpus else \"skipped\"", "\"run\""),
    ("runner.py", "if new_response_keys:", "if mixed_provenance:"),
    ("cli.py", "ingest_corpus=not args.skip_ingest", "ingest_corpus=True"),
]


def caught(bug: tuple[str, str, str]) -> bool:
    rel, old, new = bug
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("rageval", "tests", "tools"):
            shutil.copytree(ROOT / name, Path(tmp) / name, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "pyproject.toml", tmp)
        path = Path(tmp) / "rageval" / rel
        text = path.read_text(encoding="utf-8")
        if old not in text:
            raise SystemExit(f"Cannot plant bug: {old!r} is not in {rel}. Keep the reference code or report this.")
        path.write_text(text.replace(old, new), encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": tmp, "PYTHONDONTWRITEBYTECODE": "1"}
        cmd = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_release_acceptance.py"]
        run = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True)
        if run.returncode not in (0, 1) or "errors during collection" in run.stdout:
            raise SystemExit(f"Bug in {rel} broke the test run itself:\n{run.stdout[-800:]}")
        return run.returncode == 1


def main() -> int:
    if caught(("__init__.py", "__version__", "__version__")):  # control: no change
        print("The acceptance tests fail on the unchanged code, so nothing can be concluded about planted bugs")
        return 1
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(caught, BUGS))
    for (rel, old, _), ok in zip(BUGS, results, strict=True):
        if not ok:
            print(f"MISSED {rel}: {old}")
    print(f"{sum(results)} of {len(BUGS)} planted bugs caught")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())

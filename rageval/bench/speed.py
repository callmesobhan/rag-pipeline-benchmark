"""Speed and memory of the reference systems. Reported beside the scores, never part of them."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rageval.bench.baselines import TOP_K, Index, build_prompt
from rageval.schemas import EvalCase
from rageval.stats import percentile

FRACTIONS = (0.25, 0.5, 1.0)  # share of the corpus, to show scaling
WORKERS = (1, 4, 16)  # parallel requests
N_QUERIES = 48  # the same dev questions at every level
GPUS = ("L4", "A100", "H100", "RTX PRO 6000")  # the first is the default, the others only if it is too small
SEARCHERS = ("bm25", "dense", "hybrid", "hybrid_rerank")


def _peak_memory_mb() -> float | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3), 1)


def _nvidia_smi(field: str) -> list[str]:
    out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def gpu_type(names: object) -> str | None:
    """The allowed GPU type, or None if there is not exactly one allowed GPU."""
    if not isinstance(names, list) or len(names) != 1:
        return None
    return next((g for g in GPUS if re.search(rf"\b{g}\b", str(names[0]))), None)


def reference_gpu() -> list[str]:
    """Names of the GPUs found by the driver. Stops before any answer is made on the wrong one."""
    names = _nvidia_smi("name") if shutil.which("nvidia-smi") else []
    if gpu_type(names) is None:
        raise SystemExit(f"The reference systems need exactly one of these GPUs on this machine: {', '.join(GPUS)}. nvidia-smi shows {names or 'none'}")
    return names


def _gpu_memory_mb() -> int | None:
    if not shutil.which("nvidia-smi"):
        return None
    return sum(int(x) for x in _nvidia_smi("memory.used") if x.isdigit())


def _timed(fn: Callable[[], Any]) -> float:
    t = time.perf_counter()
    fn()
    return (time.perf_counter() - t) * 1000


def measure_retrieval(cases: list[EvalCase], corpus: dict[str, str], searchers: tuple[str, ...] = SEARCHERS) -> list[dict[str, Any]]:
    rows = []
    # IDs start with the source name, so they are hashed: a prefix is then a random sample of all sources
    ids = sorted(corpus, key=lambda d: hashlib.sha256(d.encode()).hexdigest())
    for fraction in FRACTIONS:
        sub = {d: corpus[d] for d in ids[: max(1, round(len(ids) * fraction))]}
        index = Index(sub)
        for name in searchers:
            search = getattr(index, name)
            setup = _timed(lambda s=search: s("warm up"))  # builds the index or loads the model
            ms = [_timed(lambda s=search, c=case: s(c.question)) for case in cases[:N_QUERIES]]
            rows.append({"retriever": name, "documents": len(sub), "setup_s": round(setup / 1000, 2), "p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95), "peak_memory_mb": _peak_memory_mb()})
    return rows


def measure_generation(cases: list[EvalCase], corpus: dict[str, str], generate: Callable[[str], str]) -> list[dict[str, Any]]:
    index = Index(corpus)
    generate(build_prompt("Warm up?", ["Warm up."]))
    rows = []
    base = [build_prompt(c.question, [index.corpus[d] for d in index.bm25(c.question)[:TOP_K]]) for c in cases[:N_QUERIES]]
    for workers in WORKERS:
        # A different first line per level: equal work, but the server's prompt cache cannot help later levels
        prompts = [f"Speed test {workers:02}.\n{p}" for p in base]
        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            ms = list(pool.map(lambda p: _timed(lambda: generate(p)), prompts))
        wall = time.perf_counter() - start
        rows.append({"parallel_requests": workers, "answers": len(ms), "answers_per_minute": round(60 * len(ms) / wall, 1), "p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95), "gpu_memory_mb": _gpu_memory_mb()})
    return rows


V1_0_0_SAMPLES = (
    "Exploratory: do not read these rows as the effect of corpus size. They were measured with v1.0.0, where the 25% and 50% samples "
    "held every FinQA page, part of MuSiQue and no PubMedQA abstract. "
)
HASH_SAMPLES = (
    "Exploratory: the 25% and 50% samples are random parts of the corpus, without a fixed share for each source, and all rows were "
    "measured once in one process. "
)
RETRIEVAL_NOTE = (
    "`setup_s` is the first search, which builds the index or loads the model; "
    "`hybrid` reuses what `bm25` and `dense` built. `peak_memory_mb` is the highest value of the process so far, so it includes the rows above."
)


def render(folder: Path) -> str:
    """Tables for every `*.json` in `folder`."""
    out = ["Times depend on the hardware. Compare them only within one table.", ""]
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        head = list(data["rows"][0])
        out += [f"## {path.stem}", "", f"Hardware: {data['hardware']}. Server: {data['server']}.", ""]
        if path.stem == "retrieval":
            out += [(HASH_SAMPLES if data.get("sampling") == "id_hash" else V1_0_0_SAMPLES) + RETRIEVAL_NOTE, ""]
        out += ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
        out += ["| " + " | ".join("not measured" if r[h] is None else str(r[h]) for h in head) + " |" for r in data["rows"]] + [""]
    return "\n".join(out)

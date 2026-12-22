"""Layer A deterministic Information Retrieval baselines: Recall@k, MRR@5, nDCG@5.

Implements deduplicated target-level relevance (each gold target contributes gain at most once,
at its first retrieved rank) and supports TREC-style graded `qrels` and page-level `gold_pages`.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from rageval.schemas import EvalCase, RetrievedChunk


def term_pattern(term: str) -> str:
    """Regex source that matches `term` only as a whole word or number."""
    return rf"(?<!\w)(?<!\d[.,]){re.escape(term.strip())}(?!\w)(?![.,]\d)"


def contains_term(text: str, term: str) -> bool:
    """Case-insensitive whole-term match: "45 Gy" is not in "145 Gy", "BED" is not in "embedding" (K4)."""
    return bool(term.strip()) and bool(re.search(term_pattern(term), text, re.IGNORECASE))


def has_gold_relevance(case: EvalCase) -> bool:
    return bool(_ideal_relevance_grades(case))


def is_relevant_chunk(chunk: RetrievedChunk, case: EvalCase) -> bool:
    return bool(_chunk_matching_targets(chunk, case))


def _chunk_matching_targets(chunk: RetrievedChunk, case: EvalCase) -> list[tuple[str, float]]:
    """Return all `(target_id, relevance_grade)` pairs matched by `chunk`."""
    matches: list[tuple[str, float]] = []

    if case.qrels:
        # Check chunk_id, source:page, and source filename in qrels
        src_name = Path(chunk.source).name.lower()
        candidates = [chunk.chunk_id]
        if chunk.page is not None:
            candidates.append(f"{src_name}:{chunk.page}")
        candidates.append(src_name)
        # An exact key wins. File names then compare case-insensitively, like `gold_pages`; chunk IDs do not
        raw_name = Path(chunk.source).name
        exact = [chunk.chunk_id, raw_name] if chunk.page is None else [chunk.chunk_id, f"{raw_name}:{chunk.page}", raw_name]
        by_lower = {k.lower(): k for k in sorted(case.qrels)}
        for key in [*(k for k in exact if k in case.qrels), *(by_lower[c] for c in candidates[1:] if c in by_lower and not {k.lower() for k in exact[1:] if k in case.qrels} & {c})]:
            if case.qrels[key] > 0:
                matches.append((f"qrel:{key}", float(case.qrels[key])))
                return matches
        return matches
        return matches

    if case.gold_chunk_ids:
        if chunk.chunk_id in case.gold_chunk_ids:
            matches.append((f"id:{chunk.chunk_id}", 1.0))
        return matches

    if case.gold_pages:
        chunk_src = Path(chunk.source).name.lower()
        for gp in case.gold_pages:
            g_src = Path(str(gp.get("source", ""))).name.lower()
            g_page = gp.get("page")
            if chunk_src == g_src and (g_page is None or chunk.page == int(g_page)):
                matches.append((f"page:{g_src}:{g_page}", 1.0))
        return matches

    if case.gold_substrings:
        for sub in case.gold_substrings:
            sub_l = sub.lower()
            if contains_term(chunk.text, sub_l):
                matches.append((f"sub:{sub_l}", 1.0))
        return matches

    if case.gold_sources:
        chunk_src = Path(chunk.source).name.lower()
        for src in case.gold_sources:
            src_l = Path(src).name.lower()
            if chunk_src == src_l:
                matches.append((f"src:{src_l}", 1.0))
        return matches

    return matches


def _ideal_relevance_grades(case: EvalCase) -> list[float]:
    """Return sorted descending relevance grades for all gold targets."""
    if case.qrels:
        return sorted((float(g) for g in case.qrels.values() if g > 0), reverse=True)
    if case.gold_chunk_ids:
        return [1.0] * len(set(case.gold_chunk_ids))
    if case.gold_pages:
        unique_pages = {
            (Path(str(gp.get("source", ""))).name.lower(), gp.get("page"))
            for gp in case.gold_pages
        }
        return [1.0] * len(unique_pages)
    if case.gold_substrings:
        return [1.0] * len({s.lower() for s in case.gold_substrings})
    if case.gold_sources:
        return [1.0] * len({Path(s).name.lower() for s in case.gold_sources})
    return []


def compute_ir_metrics(
    retrieved_chunks: list[RetrievedChunk],
    case: EvalCase,
) -> dict[str, float | None]:
    """Compute Recall@1, Recall@3, Recall@5, MRR@5, and deduplicated nDCG@5.

    Each gold target counts at most once (at the rank of its first hit), so duplicate chunks
    from the same gold document cannot inflate nDCG above 1.0.
    Returns `None` for each metric if the case has no gold retrieval targets.
    """
    ideal_grades = _ideal_relevance_grades(case)
    total_targets = len(ideal_grades)
    if total_targets == 0:
        return {
            "recall_at_1": None,
            "recall_at_3": None,
            "recall_at_5": None,
            "mrr_at_5": None,
            "ndcg_at_5": None,
        }

    ordered = sorted(retrieved_chunks, key=lambda c: c.rank)

    # Track first-hit targets across ranks so every target contributes gain at most once
    seen_targets: set[str] = set()
    cumulative_hits: list[int] = []
    first_hit_rank: int | None = None
    dcg = 0.0
    position = 0

    for rank, chunk in enumerate(ordered, start=1):
        new_matches = [
            (tid, grade)
            for tid, grade in _chunk_matching_targets(chunk, case)
            if tid not in seen_targets
        ]
        if new_matches:
            # Each target takes the next free position at or after its rank: one chunk holding every
            # target reaches the ideal DCG, and no two targets share a position, so nDCG <= 1.
            first_hit_rank = first_hit_rank or rank
            for tid, grade in sorted(dict(new_matches).items(), key=lambda m: -m[1]):
                seen_targets.add(tid)
                position = max(rank, position + 1)
                if position <= 5:
                    dcg += ((2.0**grade) - 1.0) / math.log2(position + 1)
        cumulative_hits.append(len(seen_targets))

    def recall_at(k: int) -> float:
        if not cumulative_hits:
            return 0.0
        idx = min(k, len(cumulative_hits)) - 1
        return round(min(1.0, cumulative_hits[idx] / total_targets), 4)

    mrr_at_5 = round(1.0 / first_hit_rank, 4) if first_hit_rank and first_hit_rank <= 5 else 0.0
    idcg = sum(
        ((2.0**gain) - 1.0) / math.log2(idx + 1)
        for idx, gain in enumerate(ideal_grades[:5], start=1)
    )
    ndcg_raw = (dcg / idcg) if idcg > 0 else 0.0
    assert 0.0 <= ndcg_raw <= 1.0 + 1e-9, f"nDCG out of [0, 1] bounds: {ndcg_raw}"
    ndcg_at_5 = round(ndcg_raw, 4)

    return {
        "recall_at_1": recall_at(1),
        "recall_at_3": recall_at(3),
        "recall_at_5": recall_at(5),
        "mrr_at_5": mrr_at_5,
        "ndcg_at_5": ndcg_at_5,
    }

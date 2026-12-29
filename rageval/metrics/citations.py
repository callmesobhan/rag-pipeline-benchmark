"""Layer D — Per-Sentence Citation Attribution Auditor (with Pluggable EntailmentBackend & ALCE Necessity Test).

Supports:
- Bracketed numeric citations (`[1]`, `[1, 2]`, `[1-3]`), file/page citations (`[file.pdf, p. 3]`),
  and author-year citations (`(Smith 2020, p. 3)`, `(Smith et al., 2020)`).
- Post-period trailing citation normalization (`"Sentence A. [1] Sentence B."`).
- ALCE-aligned citation recall (concatenated cited chunks entail claim) and necessity-based
  citation precision (a citation `[k]` is relevant iff it supports alone OR removing it breaks support).
- Explicit reporting of the entailment backend (`lexical_overlap_proxy`, `nli:...`, `llm_judge:...`).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rageval.metrics.entailment import (
    EntailmentBackend,
    LexicalOverlapProxyBackend,
    content_tokens,
)
from rageval.metrics.numeric import extract_quantities
from rageval.metrics.rgb import is_abstention_clause
from rageval.schemas import RetrievedChunk

BRACKET_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
AUTHOR_YEAR_RE = re.compile(
    r"\(([A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,?\s*\d{4}(?:,\s*p\.?\s*(\d+))?)\)"
)
INDEX_LIST_RE = re.compile(r"^\s*\d+(?:\s*[-,]\s*\d+)*\s*$")
FILE_PAGE_RE = re.compile(
    r"^\s*(?P<source>[^,\]]+\.(?:pdf|md|txt|xml|docx))\s*(?:,\s*p\.?\s*(?P<page>\d+))?\s*$",
    re.IGNORECASE,
)

# Normalize post-period trailing citations like "Sentence A. [1] Sentence B." -> "Sentence A [1]. Sentence B."
_TRAILING_NUMERIC_CIT_RE = re.compile(
    r"([.!?])\s*(\[\d+(?:\s*[-,]\s*\d+)*\](?:\s*\[\d+(?:\s*[-,]\s*\d+)*\])*)"
)
_TRAILING_FILE_CIT_RE = re.compile(
    r"([.!?])\s*(\[[^\[\]]+\.(?:pdf|md|txt|xml|docx)(?:\s*,\s*p\.?\s*\d+)?\])",
    re.IGNORECASE,
)

_ABBREV_RE = re.compile(r"\b(p|pp|fig|eq|dr|vs|al|eg|ie|no|ref)\.", re.IGNORECASE)
_SENTENCE_BREAK_RE = re.compile(r"(?<!\d)\.(?:\s+|$)|(?<=[!?])\s+|\n+")

_NON_FACTUAL_PREFIXES = (
    "in summary",
    "overall",
    "note:",
    "caveat:",
    "however,",
    "abstained:",
    "no relevant evidence",
    "i cannot",
    "the provided context does not",
)


@dataclass
class ClaimAudit:
    sentence: str
    cited_refs: list[str]
    resolved_chunk_ranks: list[int]
    invalid_refs: list[str]
    entailed_by_cited: bool | None
    entailed_by_other_chunk: bool
    is_factual: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CitationAuditResult:
    citation_validity_rate: float | None
    targeted_entailment_rate: float | None  # ALCE Citation Recall
    citation_precision: float | None        # ALCE Necessity-Based Citation Precision
    citation_f1: float | None               # Harmonic mean of Precision & Recall
    uncited_factual_claim_rate: float | None
    citation_laundering_count: int
    total_citations: int
    valid_citations: int
    total_factual_claims: int
    uncited_factual_claims: int
    entailment_backend: str = "lexical_overlap_proxy"
    entailment_unverified_count: int = 0
    claims: list[ClaimAudit] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_validity_rate": self.citation_validity_rate,
            "targeted_entailment_rate": self.targeted_entailment_rate,
            "citation_precision": self.citation_precision,
            "citation_f1": self.citation_f1,
            "uncited_factual_claim_rate": self.uncited_factual_claim_rate,
            "citation_laundering_count": self.citation_laundering_count,
            "total_citations": self.total_citations,
            "valid_citations": self.valid_citations,
            "total_factual_claims": self.total_factual_claims,
            "uncited_factual_claims": self.uncited_factual_claims,
            "entailment_backend": self.entailment_backend,
            "entailment_unverified_count": self.entailment_unverified_count,
            "claims": [c.to_dict() for c in self.claims],
        }


def normalize_trailing_citations(text: str) -> str:
    """Attach post-period citations (`Sentence A. [1] Sentence B.`) to the sentence they follow."""
    out = _TRAILING_NUMERIC_CIT_RE.sub(r" \2\1", text)
    out = _TRAILING_FILE_CIT_RE.sub(r" \2\1", out)
    return out


def split_sentences(text: str) -> list[str]:
    """Split an answer into clean non-empty sentences while preserving citations and abbreviations."""
    if not text or not text.strip():
        return []
    normalized = normalize_trailing_citations(text.strip())
    protected = BRACKET_CITATION_RE.sub(lambda m: m.group(0).replace(".", "\u0000"), normalized)
    protected = AUTHOR_YEAR_RE.sub(lambda m: m.group(0).replace(".", "\u0000"), protected)
    protected = _ABBREV_RE.sub(lambda m: m.group(1) + "\u0000", protected)
    parts = _SENTENCE_BREAK_RE.split(protected)
    sentences: list[str] = []
    for part in parts:
        cleaned = part.replace("\u0000", ".").strip(" \t\r\n-*•")
        if len(cleaned) >= 8:
            sentences.append(cleaned)
    return sentences


def _is_factual_sentence(sentence: str) -> bool:
    low = sentence.strip().lower()
    if any(low.startswith(pref) for pref in _NON_FACTUAL_PREFIXES):
        return False
    if is_abstention_clause(sentence):
        return False
    if extract_quantities(sentence):
        return True
    if re.search(r"\d", sentence):
        return True
    return len(content_tokens(sentence)) >= 4


def _deterministic_entails(claim: str, chunk_text: str) -> bool:
    """Backward-compatible wrapper around `LexicalOverlapProxyBackend`."""
    return LexicalOverlapProxyBackend().entails(claim, chunk_text)


def _expand_index_spec(inner: str) -> list[int]:
    indices: list[int] = []
    for part in inner.split(","):
        p = part.strip()
        if "-" in p:
            lo_s, hi_s = p.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo <= hi and (hi - lo) <= 50:
                indices.extend(range(lo, hi + 1))
        elif p.isdigit():
            indices.append(int(p))
    return indices


def _resolve_citations(
    sentence: str,
    chunks: list[RetrievedChunk],
) -> tuple[list[str], list[int], list[str]]:
    """Parse bracketed (`[1]`, `[file.pdf, p. 3]`) and author-year (`(Smith 2020, p. 3)`) citations."""
    by_rank = {c.rank: c for c in chunks}
    raw_refs: list[str] = []
    resolved: list[int] = []
    invalid: list[str] = []

    for match in BRACKET_CITATION_RE.finditer(sentence):
        inner = match.group(1).strip()
        if INDEX_LIST_RE.match(inner):
            for idx in _expand_index_spec(inner):
                raw_refs.append(f"[{idx}]")
                if idx in by_rank:
                    if idx not in resolved:
                        resolved.append(idx)
                else:
                    invalid.append(f"[{idx}]")
            continue

        fp = FILE_PAGE_RE.match(inner)
        if fp:
            raw_refs.append(f"[{inner}]")
            target_src = Path(fp.group("source").strip()).name.lower()
            target_page = int(fp.group("page")) if fp.group("page") else None
            matched_ranks = [
                c.rank
                for c in chunks
                if Path(c.source).name.lower() == target_src
                and (target_page is None or c.page is None or c.page == target_page)
            ]
            if matched_ranks:
                for r in matched_ranks:
                    if r not in resolved:
                        resolved.append(r)
            else:
                invalid.append(f"[{inner}]")

    # Author-year citations like "(Smith 2020, p. 3)"
    for match in AUTHOR_YEAR_RE.finditer(sentence):
        raw = f"({match.group(1)})"
        raw_refs.append(raw)
        author = match.group(1).split()[0].rstrip(",").lower()
        target_page = int(match.group(2)) if match.group(2) else None
        matched_ranks = [
            c.rank
            for c in chunks
            if (author in c.source.lower() or author in c.text.lower())
            and (target_page is None or c.page is None or c.page == target_page)
        ]
        if matched_ranks:
            for r in matched_ranks:
                if r not in resolved:
                    resolved.append(r)
        else:
            invalid.append(raw)

    return raw_refs, resolved, invalid


def audit_citations(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    *,
    entailment_fn: Callable[[str, str], bool] | None = None,
    backend: EntailmentBackend | None = None,
    is_answerable: bool = True,
) -> CitationAuditResult:
    """Audit per-sentence citation validity, ALCE recall & necessity precision, and laundering."""
    active_backend = backend or LexicalOverlapProxyBackend()
    entails = entailment_fn or active_backend.entails
    backend_name = "custom_callable" if entailment_fn is not None else active_backend.name

    sentences = split_sentences(answer)
    if not sentences:
        # P0-6: Empty answer on an answerable case scores 0.0 instead of None
        zero_if_ans = 0.0 if is_answerable and retrieved_chunks else None
        return CitationAuditResult(
            citation_validity_rate=zero_if_ans,
            targeted_entailment_rate=zero_if_ans,
            citation_precision=zero_if_ans,
            citation_f1=zero_if_ans,
            uncited_factual_claim_rate=None,
            citation_laundering_count=0,
            total_citations=0,
            valid_citations=0,
            total_factual_claims=0,
            uncited_factual_claims=0,
            entailment_backend=backend_name,
        )

    def _check_entails(claim: str, premise: str) -> bool | None:
        return entails(claim, premise)

    by_rank = {c.rank: c for c in retrieved_chunks}

    total_citations = 0
    valid_citations = 0
    evaluated_citations = 0
    relevant_individual_citations = 0
    cited_claims_evaluated = 0
    cited_claims_entailed = 0
    laundering_count = 0
    entailment_unverified_count = 0
    total_factual = 0
    uncited_factual = 0
    claim_audits: list[ClaimAudit] = []

    for sent in sentences:
        is_factual = _is_factual_sentence(sent)
        raw_refs, resolved_ranks, invalid_refs = _resolve_citations(sent, retrieved_chunks)
        total_citations += len(raw_refs)
        valid_citations += len(raw_refs) - len(invalid_refs)

        if is_factual:
            total_factual += 1
            if not raw_refs:
                uncited_factual += 1

        entailed_by_cited: bool | None = None
        entailed_by_other = False

        if raw_refs:
            if resolved_ranks:
                concat_cited = "\n".join(by_rank[r].text for r in resolved_ranks if r in by_rank)
                concat_verdict = _check_entails(sent, concat_cited)
                per_rank_verdicts = {
                    r: _check_entails(sent, by_rank[r].text) for r in resolved_ranks if r in by_rank
                }
                if concat_verdict is None and all(v is None for v in per_rank_verdicts.values()):
                    # C3.1 + D4.1: Exclude unverified claims AND all their citation tokens (valid & invalid)
                    entailed_by_cited = None
                    entailment_unverified_count += 1
                else:
                    cited_claims_evaluated += 1
                    evaluated_citations += len(invalid_refs)
                    full_entails = bool(concat_verdict is True or any(v is True for v in per_rank_verdicts.values()))
                    entailed_by_cited = full_entails

                    # ALCE necessity test for Citation Precision (C3.3: exclude tokens whose verdict is None)
                    for r, alone_verdict in per_rank_verdicts.items():
                        if alone_verdict is True:
                            evaluated_citations += 1
                            relevant_individual_citations += 1
                        elif alone_verdict is False:
                            if full_entails and len(resolved_ranks) > 1:
                                without_r = "\n".join(
                                    by_rank[other].text for other in resolved_ranks if other != r and other in by_rank
                                )
                                without_verdict = _check_entails(sent, without_r)
                                if without_verdict is None:
                                    continue  # C3.3: unverified necessity -> exclude token
                                evaluated_citations += 1
                                if without_verdict is False:
                                    relevant_individual_citations += 1
                            else:
                                evaluated_citations += 1
                        else:
                            # alone_verdict is None: only check necessity if full_entails and multi-citation
                            if full_entails and len(resolved_ranks) > 1:
                                without_r = "\n".join(
                                    by_rank[other].text for other in resolved_ranks if other != r and other in by_rank
                                )
                                without_verdict = _check_entails(sent, without_r)
                                if without_verdict is not None:
                                    evaluated_citations += 1
                                    if without_verdict is False:
                                        relevant_individual_citations += 1
            else:
                cited_claims_evaluated += 1
                evaluated_citations += len(invalid_refs)
                entailed_by_cited = False

            if entailed_by_cited is True:
                cited_claims_entailed += 1
            elif entailed_by_cited is False and resolved_ranks:
                other_chunks = [c for c in retrieved_chunks if c.rank not in resolved_ranks]
                if any(_check_entails(sent, oc.text) is True for oc in other_chunks):
                    entailed_by_other = True
                    laundering_count += 1

        claim_audits.append(
            ClaimAudit(
                sentence=sent,
                cited_refs=raw_refs,
                resolved_chunk_ranks=resolved_ranks,
                invalid_refs=invalid_refs,
                entailed_by_cited=entailed_by_cited,
                entailed_by_other_chunk=entailed_by_other,
                is_factual=is_factual,
            )
        )

    if total_citations == 0 and total_factual > 0 and is_answerable:
        # P0-6 & C3.5: Factual answer with zero citations scores 0.0 (uncited, not unverified)
        validity_rate = 0.0
        entailment_rate = 0.0
        cit_precision = 0.0
        cit_f1 = 0.0
    else:
        validity_rate = round(valid_citations / total_citations, 4) if total_citations > 0 else None
        # ALCE section 3.3: a statement without a citation counts as 0, so it stays in the denominator
        recall_denominator = cited_claims_evaluated + (uncited_factual if is_answerable else 0)
        entailment_rate = (
            round(cited_claims_entailed / recall_denominator, 4) if recall_denominator > 0 else None
        )
        cit_precision = (
            round(relevant_individual_citations / evaluated_citations, 4)
            if evaluated_citations > 0
            else None
        )
        cit_f1 = None
        if cit_precision is not None and entailment_rate is not None:
            cit_f1 = (
                round(2 * cit_precision * entailment_rate / (cit_precision + entailment_rate), 4)
                if (cit_precision + entailment_rate) > 0
                else 0.0
            )

    uncited_rate = round(uncited_factual / total_factual, 4) if total_factual > 0 else None

    return CitationAuditResult(
        citation_validity_rate=validity_rate,
        targeted_entailment_rate=entailment_rate,
        citation_precision=cit_precision,
        citation_f1=cit_f1,
        uncited_factual_claim_rate=uncited_rate,
        citation_laundering_count=laundering_count,
        total_citations=total_citations,
        valid_citations=valid_citations,
        total_factual_claims=total_factual,
        uncited_factual_claims=uncited_factual,
        entailment_backend=backend_name,
        entailment_unverified_count=entailment_unverified_count,
        claims=claim_audits,
    )

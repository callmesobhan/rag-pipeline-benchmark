"""Pluggable EntailmentBackend protocol for citation, claim, and counterfactual verification.

Backends:
- `LexicalOverlapProxyBackend` (`lexical_overlap_proxy`): fast offline deterministic proxy with
  aligned-clause negation-polarity guard and entity-bound numeric verification.
- `NLIEntailmentBackend` (`nli_cross_encoder`): optional local NLI model (e.g., DeBERTa-v3 MNLI),
  reading the entailment label index dynamically from `model.config.id2label`.
- `JudgeEntailmentBackend` (`llm_judge`): LLM-judge structured entailment check returning `None`
  on parse failure so callers treat parse errors as unverified rather than unsupported.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Protocol, runtime_checkable

from rageval.judges.base import JudgeClient
from rageval.metrics.numeric import _exact_dose_value_match, _quantities_match, extract_quantities

_BRACKET_RE = re.compile(r"\[[^\[\]]+\]")
_PAREN_CIT_RE = re.compile(r"\([A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,?\s*\d{4}(?:,\s*p\.?\s*\d+)?\)")

_CLAUSE_SPLIT_RE = re.compile(
    r"[.;\n]+|,\s+but\b|\b(?:whereas|while|however)\b",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|neither|nor|without|didn't|doesn't|don't|cannot|can't|won't|"
    r"did\s+not|does\s+not|do\s+not|failed\s+to|unable\s+to|contradicts?)\b",
    re.IGNORECASE,
)

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "that", "this", "these", "those", "it", "its", "they", "their", "we", "our",
    "not", "but", "if", "then", "than", "can", "may", "might", "should", "must",
    "also", "such", "into", "about", "between", "through", "during", "after",
    "before", "above", "below", "under", "over", "based", "according", "shows",
}


def strip_citations(text: str) -> str:
    cleaned = _BRACKET_RE.sub(" ", text)
    cleaned = _PAREN_CIT_RE.sub(" ", cleaned)
    return cleaned.strip()


def content_tokens(text: str) -> set[str]:
    clean = strip_citations(text).lower()
    tokens = re.findall(r"[a-z0-9][a-z0-9_-]{2,}", clean)
    return {t for t in tokens if t not in _STOPWORDS}


def split_premise_clauses(premise: str) -> list[str]:
    """Split a premise into clauses on `[.;\\n]`, `, but`, `whereas`, `while`, and `however`."""
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(premise) if p.strip()]
    return parts or [premise.strip()]


def select_aligned_clause(claim: str, premise: str) -> str:
    """Return the premise clause with highest content-token overlap with `claim` (ties -> first)."""
    clauses = split_premise_clauses(premise)
    c_toks = content_tokens(claim)
    if not c_toks:
        return clauses[0]
    best_clause = clauses[0]
    best_overlap = -1
    for clause in clauses:
        overlap = len(c_toks & content_tokens(clause))
        if overlap > best_overlap:
            best_overlap = overlap
            best_clause = clause
    return best_clause


def _canonical_sha256(obj: Any) -> str | None:
    if obj is None:
        return None

    def _norm(x: Any) -> Any:
        if isinstance(x, dict):
            return {str(k): _norm(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
        if isinstance(x, (set, frozenset)):
            return sorted(_norm(v) for v in x)
        if isinstance(x, (list, tuple)):
            return [_norm(v) for v in x]
        return x

    payload = json.dumps(_norm(obj), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@runtime_checkable
class EntailmentBackend(Protocol):
    name: str

    def entails(self, claim: str, premise: str) -> bool | None:
        ...

    def config(self) -> dict[str, Any]:
        ...


def _matched_span(claim: str, aligned_clause: str) -> str:
    """C4: Return prefix of `aligned_clause` up to the last FIRST-occurrence of every shared content token."""
    shared = content_tokens(claim) & content_tokens(aligned_clause)
    if not shared:
        return aligned_clause
    end_pos = 0
    for tok in shared:
        m = re.search(rf"\b{re.escape(tok)}\b", aligned_clause, re.IGNORECASE)
        if m and m.end() > end_pos:
            end_pos = m.end()
    return aligned_clause[:end_pos] if end_pos > 0 else aligned_clause


class LexicalOverlapProxyBackend:
    """Fast offline deterministic proxy: matched-span negation guard, numbers, and lexical overlap.

    Explicitly named `lexical_overlap_proxy` so reports never misrepresent it as full NLI.
    """

    name = "lexical_overlap_proxy"

    def __init__(
        self,
        overlap_threshold: float = 0.45,
        *,
        unit_lexicon: dict[str, Any] | None = None,
    ) -> None:
        self.overlap_threshold = overlap_threshold
        self.unit_lexicon = unit_lexicon

    def config(self) -> dict[str, Any]:
        return {
            "overlap_threshold": self.overlap_threshold,
            "unit_lexicon_sha256": _canonical_sha256(self.unit_lexicon),
        }

    def entails(self, claim: str, premise: str) -> bool | None:
        claim_clean = strip_citations(claim)
        premise_clean = strip_citations(premise)
        if not claim_clean or not premise_clean:
            return False

        # B1 + C4: Compare negation polarity between claim and the matched span of the aligned clause only
        aligned_clause = select_aligned_clause(claim_clean, premise_clean)
        span = _matched_span(claim_clean, aligned_clause)
        claim_neg = bool(_NEGATION_RE.search(claim_clean))
        clause_neg = bool(_NEGATION_RE.search(span))
        if claim_neg != clause_neg:
            return False

        claim_quantities = extract_quantities(claim_clean, unit_lexicon=self.unit_lexicon)
        if claim_quantities:
            premise_quantities = extract_quantities(premise_clean, unit_lexicon=self.unit_lexicon)
            for q in claim_quantities:
                if not any(
                    _quantities_match(q, pq, require_entity_compat=False)
                    or _exact_dose_value_match(q, pq, require_entity_compat=False)
                    for pq in premise_quantities
                ):
                    return False

        c_toks = content_tokens(claim_clean)
        if not c_toks:
            return True
        p_toks = content_tokens(premise_clean)
        overlap = len(c_toks & p_toks) / len(c_toks)
        return overlap >= self.overlap_threshold


class NLIEntailmentBackend:
    """Optional offline local NLI Cross-Encoder backend (e.g., DeBERTa-v3 MNLI)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-base",
        *,
        threshold: float = 0.5,
    ) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self.name = f"nli:{model_name}"
        self._model: Any = None
        self._entailment_index: int | None = None

    def _load(self) -> tuple[Any, int]:
        if self._model is None:
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

            self._model = CrossEncoder(self.model_name)
            id2label = getattr(getattr(self._model, "config", None), "id2label", None) or {}
            entail_idx: int | None = None
            for idx, label in id2label.items():
                if "entail" in str(label).lower():
                    entail_idx = int(idx)
                    break
            if entail_idx is None:
                raise ValueError(
                    f"NLI model {self.model_name!r} has no entailment label in config.id2label={id2label!r}"
                )
            self._entailment_index = entail_idx
        assert self._entailment_index is not None
        return self._model, self._entailment_index

    def config(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "threshold": self.threshold,
        }

    def entails(self, claim: str, premise: str) -> bool | None:
        model, entail_idx = self._load()
        scores = model.predict([(strip_citations(premise), strip_citations(claim))])[0]
        if hasattr(scores, "__len__") and len(scores) > entail_idx:
            exps = [math.exp(float(s)) for s in scores]
            probs = [e / sum(exps) for e in exps]
            return probs[entail_idx] >= self.threshold
        return float(scores) >= self.threshold


class JudgeEntailmentBackend:
    """Structured LLM-judge entailment backend (returns `None` on parse failure)."""

    SCHEMA: dict[str, Any] = {
        "type": "object",
        "properties": {"entails": {"type": "boolean"}},
        "required": ["entails"],
    }

    def __init__(self, judge: JudgeClient) -> None:
        self.judge = judge
        self.name = f"llm_judge:{judge.model}"
        self.parse_failures: int = 0

    def config(self) -> dict[str, Any]:
        return {
            "judge_model": self.judge.model,
        }

    def entails(self, claim: str, premise: str) -> bool | None:
        prompt = (
            "Determine whether the Premise strictly entails the Claim (true only if every "
            "factual and numeric detail in Claim is supported by Premise without contradiction).\n"
            'Respond with JSON {"entails": true | false}.\n\n'
            f"Premise:\n{strip_citations(premise)}\n\nClaim:\n{strip_citations(claim)}\n"
        )
        resp = self.judge.judge_json(prompt, json_schema=self.SCHEMA)
        if resp.ok and resp.data and isinstance(resp.data.get("entails"), bool):
            return bool(resp.data["entails"])
        self.parse_failures += 1
        return None

"""Dual-judge consensus runner and inter-judge agreement statistics (Cohen's kappa, Spearman rho)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from rageval.judges.base import JudgeClient, JudgeResponse


def _rank_values(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda p: p[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    """Compute Spearman rank correlation coefficient between two equal-length score lists."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx = _rank_values(xs)
    ry = _rank_values(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=False))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    denom = math.sqrt(vx * vy)
    if denom == 0.0:
        return 1.0 if xs == ys else 0.0
    return round(cov / denom, 4)


def cohens_kappa(labels_a: list[int], labels_b: list[int]) -> float | None:
    """Compute Cohen's kappa for two sequences of discrete judge verdicts."""
    if len(labels_a) != len(labels_b) or not labels_a:
        return None
    n = len(labels_a)
    categories = sorted(set(labels_a) | set(labels_b))
    po = sum(1 for a, b in zip(labels_a, labels_b, strict=False) if a == b) / n
    pe = sum(
        (labels_a.count(cat) / n) * (labels_b.count(cat) / n)
        for cat in categories
    )
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else 0.0
    return round((po - pe) / (1.0 - pe), 4)


@dataclass
class ConsensusReport:
    judge_a_model: str
    judge_b_model: str
    paired_count: int
    single_judge_dropped_count: int
    cohens_kappa: float | None
    spearman_rho: float | None
    judge_a_parse_success_rate: float | None
    judge_b_parse_success_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DualJudgeConsensus:
    """Runs two independent cross-family judges and aggregates scores + agreement telemetry.

    P1-3: Never silently mixes single-judge fallback scores into dual-judge means; if either
    judge fails to parse, returns `None` and increments `single_judge_dropped_count`.
    """

    def __init__(
        self,
        judge_a: JudgeClient,
        judge_b: JudgeClient,
        *,
        pass_threshold: float = 0.7,
    ) -> None:
        self.judge_a = judge_a
        self.judge_b = judge_b
        self.pass_threshold = pass_threshold
        self._scores_a: list[float] = []
        self._scores_b: list[float] = []
        self._single_dropped: int = 0

    @property
    def models(self) -> list[str]:
        return [self.judge_a.model, self.judge_b.model]

    def judge_score(
        self,
        prompt: str,
        *,
        score_key: str = "score",
        json_schema: dict[str, Any] | None = None,
        system_prompt: str | None = None,
    ) -> tuple[float | None, JudgeResponse, JudgeResponse]:
        resp_a = self.judge_a.judge_json(prompt, json_schema=json_schema, system_prompt=system_prompt)
        resp_b = self.judge_b.judge_json(prompt, json_schema=json_schema, system_prompt=system_prompt)

        val_a = _extract_float(resp_a, score_key)
        val_b = _extract_float(resp_b, score_key)

        if val_a is not None and val_b is not None:
            self._scores_a.append(val_a)
            self._scores_b.append(val_b)
            return round((val_a + val_b) / 2.0, 4), resp_a, resp_b
        if val_a is not None or val_b is not None:
            self._single_dropped += 1
        return None, resp_a, resp_b

    def agreement_report(self) -> ConsensusReport:
        labels_a = [1 if s >= self.pass_threshold else 0 for s in self._scores_a]
        labels_b = [1 if s >= self.pass_threshold else 0 for s in self._scores_b]
        return ConsensusReport(
            judge_a_model=self.judge_a.model,
            judge_b_model=self.judge_b.model,
            paired_count=len(self._scores_a),
            single_judge_dropped_count=self._single_dropped,
            cohens_kappa=cohens_kappa(labels_a, labels_b),
            spearman_rho=spearman_rho(self._scores_a, self._scores_b),
            judge_a_parse_success_rate=self.judge_a.telemetry.judge_parse_success_rate,
            judge_b_parse_success_rate=self.judge_b.telemetry.judge_parse_success_rate,
        )


def _extract_float(resp: JudgeResponse, key: str) -> float | None:
    if not resp.ok or not resp.data or key not in resp.data:
        return None
    try:
        val = float(resp.data[key])
        return max(0.0, min(1.0, val))
    except (TypeError, ValueError):
        return None


@dataclass
class PositionBiasReport:
    """Pairwise swap-order position bias audit (Zheng et al., NeurIPS 2023)."""

    total_pairs: int
    consistent_pairs: int
    position_consistency_rate: float | None
    position_bias_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PositionBiasAuditor:
    """Evaluates whether an LLM judge flips its winner when Candidate A and Candidate B are swapped."""

    PAIRWISE_SCHEMA: dict[str, Any] = {
        "type": "object",
        "properties": {"winner": {"type": "string", "enum": ["A", "B", "tie"]}},
        "required": ["winner"],
    }

    def __init__(self, judge: JudgeClient) -> None:
        self.judge = judge
        self._consistent = 0
        self._total = 0

    def compare_pair(self, question: str, answer_a: str, answer_b: str) -> dict[str, Any]:
        """Run both (A, B) and swapped (B, A) orderings and detect position-induced flips."""
        prompt_ab = (
            f"Question: {question}\n\nCandidate A:\n{answer_a}\n\nCandidate B:\n{answer_b}\n\n"
            'Return JSON {"winner": "A" | "B" | "tie"}.'
        )
        prompt_ba = (
            f"Question: {question}\n\nCandidate A:\n{answer_b}\n\nCandidate B:\n{answer_a}\n\n"
            'Return JSON {"winner": "A" | "B" | "tie"}.'
        )
        r1 = self.judge.judge_json(prompt_ab, json_schema=self.PAIRWISE_SCHEMA)
        r2 = self.judge.judge_json(prompt_ba, json_schema=self.PAIRWISE_SCHEMA)

        w1 = str((r1.data or {}).get("winner", "")).strip()
        w2_raw = str((r2.data or {}).get("winner", "")).strip()
        # Map swapped winner back to original A/B coordinates
        w2_mapped = {"A": "B", "B": "A", "tie": "tie"}.get(w2_raw, "")

        consistent = bool(w1 and w2_mapped and w1 == w2_mapped)
        self._total += 1
        if consistent:
            self._consistent += 1

        return {
            "order_ab_winner": w1 or None,
            "order_ba_mapped_winner": w2_mapped or None,
            "consistent": consistent,
            "consensus_winner": w1 if consistent else "inconsistent",
        }

    def report(self) -> PositionBiasReport:
        if self._total == 0:
            return PositionBiasReport(0, 0, None, None)
        cons = round(self._consistent / self._total, 4)
        return PositionBiasReport(
            total_pairs=self._total,
            consistent_pairs=self._consistent,
            position_consistency_rate=cons,
            position_bias_rate=round(1.0 - cons, 4),
        )

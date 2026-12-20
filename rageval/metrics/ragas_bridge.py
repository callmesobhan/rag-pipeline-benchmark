"""Layer A/B — Holistic LLM-Judge Evaluation Metrics (Reference-Based & Reference-Free).

Honesty disclosure (P1-2):
This module computes single-prompt holistic LLM-judge scores (`holistic_faithfulness`,
`holistic_answer_relevancy`, `holistic_context_precision`, `holistic_context_recall`,
`holistic_answer_correctness`). It does NOT import the external `ragas` package; metric names
explicitly carry the `holistic_` prefix so reports never conflate holistic judge prompts
with claim-decomposed RAGAS scores.
"""

from __future__ import annotations

from typing import Any

from rageval.judges.base import JudgeClient
from rageval.judges.consensus import DualJudgeConsensus
from rageval.schemas import EvalCase, RAGResponse

SCORE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "rationale": {"type": "string"},
    },
    "required": ["score"],
}

SYSTEM_PROMPT = (
    "You are an impartial scientific RAG auditor. Score strictly on the 0.0–1.0 anchored rubric "
    "(0.0 = completely unsupported/wrong, 0.5 = partially supported/incomplete, 1.0 = fully supported/accurate). "
    'Respond ONLY with a valid JSON object: {"score": <float 0.0..1.0>, "rationale": "<concise reason>"}.'
)


def _format_contexts(
    response: RAGResponse,
    max_chars_per_chunk: int = 4000,
) -> tuple[str, bool]:
    if not response.retrieved_chunks:
        return "(no chunks retrieved)", False
    lines = []
    truncated = False
    for c in response.retrieved_chunks:
        if len(c.text) > max_chars_per_chunk:
            truncated = True
        text = c.text[:max_chars_per_chunk]
        lines.append(f"[{c.rank}] ({c.source}, p.{c.page or '?'}) {text}")
    return "\n".join(lines), truncated


def _score_with_judge(
    judge: JudgeClient | DualJudgeConsensus,
    prompt: str,
) -> float | None:
    if isinstance(judge, DualJudgeConsensus):
        score, _, _ = judge.judge_score(
            prompt,
            score_key="score",
            json_schema=SCORE_SCHEMA,
            system_prompt=SYSTEM_PROMPT,
        )
        return score
    resp = judge.judge_json(prompt, json_schema=SCORE_SCHEMA, system_prompt=SYSTEM_PROMPT)
    if not resp.ok or not resp.data or "score" not in resp.data:
        return None
    try:
        return round(max(0.0, min(1.0, float(resp.data["score"]))), 4)
    except (TypeError, ValueError):
        return None


def compute_ragas_metrics(
    case: EvalCase,
    response: RAGResponse,
    judge: JudgeClient | DualJudgeConsensus | None,
    *,
    reference_free: bool = False,
    max_chars_per_chunk: int = 4000,
) -> dict[str, float | None]:
    """Compute holistic LLM-judge metrics (or all `None` when `judge is None`)."""
    if judge is None:
        return {
            "holistic_context_precision": None,
            "holistic_context_recall": None,
            "holistic_faithfulness": None,
            "holistic_answer_relevancy": None,
            "holistic_answer_correctness": None,
        }

    ctx_block, _truncated = _format_contexts(response, max_chars_per_chunk=max_chars_per_chunk)
    has_ref = bool(case.reference_answer) and not reference_free

    faithfulness_prompt = (
        "Evaluate HOLISTIC FAITHFULNESS (0.0 to 1.0): fraction of factual and numeric claims in "
        "the Answer strictly supported by the Retrieved Contexts.\n\n"
        f"Question: {case.question}\n\n"
        f"Retrieved Contexts:\n{ctx_block}\n\n"
        f"Answer:\n{response.answer}\n"
    )
    relevancy_prompt = (
        "Evaluate HOLISTIC ANSWER RELEVANCY (0.0 to 1.0): how directly and completely the Answer "
        "addresses the Question without off-topic filler.\n\n"
        f"Question: {case.question}\n\n"
        f"Answer:\n{response.answer}\n"
    )
    precision_prompt = (
        "Evaluate HOLISTIC CONTEXT PRECISION (0.0 to 1.0): whether the most relevant chunks for "
        "answering the Question are ranked at the top of Retrieved Contexts.\n\n"
        f"Question: {case.question}\n\n"
        f"Retrieved Contexts:\n{ctx_block}\n"
    )

    metrics: dict[str, float | None] = {
        "holistic_context_precision": _score_with_judge(judge, precision_prompt),
        "holistic_context_recall": None,
        "holistic_faithfulness": _score_with_judge(judge, faithfulness_prompt),
        "holistic_answer_relevancy": _score_with_judge(judge, relevancy_prompt),
        "holistic_answer_correctness": None,
    }

    if has_ref and case.reference_answer:
        recall_prompt = (
            "Evaluate HOLISTIC CONTEXT RECALL (0.0 to 1.0): fraction of key facts in the Reference "
            "Answer that are attributable to the Retrieved Contexts.\n\n"
            f"Question: {case.question}\n\n"
            f"Reference Answer:\n{case.reference_answer}\n\n"
            f"Retrieved Contexts:\n{ctx_block}\n"
        )
        correctness_prompt = (
            "Evaluate HOLISTIC ANSWER CORRECTNESS (0.0 to 1.0): factual and numerical agreement "
            "between the Answer and the Reference Answer.\n\n"
            f"Question: {case.question}\n\n"
            f"Reference Answer:\n{case.reference_answer}\n\n"
            f"Answer:\n{response.answer}\n"
        )
        metrics["holistic_context_recall"] = _score_with_judge(judge, recall_prompt)
        metrics["holistic_answer_correctness"] = _score_with_judge(judge, correctness_prompt)

    return metrics

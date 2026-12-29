"""Layer B base abstractions: family detection, anti-self-preference guard, and JSON hardening."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

_FAMILY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("qwen", re.compile(r"\bqwen", re.IGNORECASE)),
    ("gemma", re.compile(r"\b(?:med)?gemma", re.IGNORECASE)),
    ("llama", re.compile(r"\bllama", re.IGNORECASE)),
    ("mistral", re.compile(r"\b(?:mistral|mixtral|ministral)", re.IGNORECASE)),
    ("deepseek", re.compile(r"\bdeepseek", re.IGNORECASE)),
    ("phi", re.compile(r"\bphi[-_]?\d", re.IGNORECASE)),
    ("gpt", re.compile(r"\b(?:gpt|o1|o3|o4)", re.IGNORECASE)),
    ("claude", re.compile(r"\bclaude", re.IGNORECASE)),
    ("gemini", re.compile(r"\bgemini", re.IGNORECASE)),
    ("command", re.compile(r"\bcommand[-_]?r", re.IGNORECASE)),
]


def detect_model_family(model_name: str | None) -> str:
    """Infer the base model family (e.g., `qwen`, `gemma`, `llama`) from a model tag."""
    if not model_name:
        return "unknown"
    text = model_name.strip().lower()
    for family, pattern in _FAMILY_PATTERNS:
        if pattern.search(text):
            return family
    # Fallback: take leading alphabetic token before : / - _
    head = re.split(r"[:/\-_ ]+", text)[0]
    return head or "unknown"


def check_self_preference(generator_model: str | None, judge_models: list[str]) -> list[str]:
    """Mandatory Anti-Self-Preference Guard: flag any judge sharing the generator's model family.

    Also emits a warning when the generator model is undeclared (`unknown`) so self-preference
    cannot be silently bypassed.
    """
    if not judge_models:
        return []
    gen_family = detect_model_family(generator_model)
    if gen_family in {"mock", "evidencetrace"}:
        return []
    if gen_family == "unknown":
        return [
            "ANTI_SELF_PREFERENCE_WARNING: Generator model family is 'unknown'; cannot verify "
            "cross-family separation against judge(s) " + ", ".join(judge_models) + "."
        ]
    warnings: list[str] = []
    for judge in judge_models:
        j_family = detect_model_family(judge)
        if j_family == gen_family:
            warnings.append(
                f"ANTI_SELF_PREFERENCE_WARNING: Judge '{judge}' (family={j_family}) shares the "
                f"same model family as evaluated RAG generator '{generator_model}'. "
                f"Use a cross-family judge or dual-judge consensus to avoid self-preference bias."
            )
    return warnings


def parse_unit_score(value: Any) -> float | None:
    """Return a judge score in [0, 1], or `None` when it breaks the contract. Never clamps."""
    if isinstance(value, bool):
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if 0.0 <= score <= 1.0 else None  # also rejects NaN


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from judge output, stripping optional markdown fences."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty judge response")
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object found in judge response: {cleaned[:120]!r}") from None
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from judge, got {type(parsed).__name__}")
    return parsed


@dataclass
class JudgeTelemetry:
    total_calls: int = 0
    parse_successes: int = 0
    parse_failures: int = 0
    retries: int = 0

    @property
    def judge_parse_success_rate(self) -> float | None:
        if self.total_calls == 0:
            return None
        return round(self.parse_successes / self.total_calls, 4)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["judge_parse_success_rate"] = self.judge_parse_success_rate
        return d


@dataclass
class JudgeResponse:
    model: str
    data: dict[str, Any] | None
    ok: bool
    raw_text: str = ""
    error: str | None = None
    attempts: int = 1


@runtime_checkable
class JudgeClient(Protocol):
    model: str
    telemetry: JudgeTelemetry

    def judge_json(
        self,
        prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        system_prompt: str | None = None,
    ) -> JudgeResponse:
        ...

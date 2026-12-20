"""Deterministic mock judge client for fast offline tests without GPUs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rageval.judges.base import JudgeResponse, JudgeTelemetry, extract_json_object


class MockJudgeClient:
    """Deterministic judge returning scripted or heuristic JSON scores with full telemetry."""

    def __init__(
        self,
        model: str = "qwen3:32b",
        *,
        default_score: float = 0.85,
        handler: Callable[[str], str | dict[str, Any]] | None = None,
        max_retries: int = 1,
    ) -> None:
        self.model = model
        self.default_score = default_score
        self._handler = handler
        self.max_retries = max_retries
        self.telemetry = JudgeTelemetry()

    def judge_json(
        self,
        prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        system_prompt: str | None = None,
    ) -> JudgeResponse:
        del system_prompt
        self.telemetry.total_calls += 1
        last_err: str | None = None
        last_raw = ""
        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                self.telemetry.retries += 1
            try:
                if self._handler is not None:
                    out = self._handler(prompt)
                    if isinstance(out, dict):
                        parsed = out
                        last_raw = str(out)
                    else:
                        last_raw = str(out)
                        parsed = extract_json_object(last_raw)
                else:
                    parsed = {"score": self.default_score, "rationale": "mock-deterministic"}
                    last_raw = str(parsed)
                if json_schema and "required" in json_schema:
                    missing = [k for k in json_schema["required"] if k not in parsed]
                    if missing:
                        raise ValueError(f"Missing required keys: {missing}")
                self.telemetry.parse_successes += 1
                return JudgeResponse(
                    model=self.model,
                    data=parsed,
                    ok=True,
                    raw_text=last_raw,
                    attempts=attempt + 1,
                )
            except Exception as exc:
                last_err = str(exc)

        self.telemetry.parse_failures += 1
        return JudgeResponse(
            model=self.model,
            data=None,
            ok=False,
            raw_text=last_raw,
            error=last_err,
            attempts=self.max_retries + 1,
        )

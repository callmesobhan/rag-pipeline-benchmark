"""OpenAI-compatible / Ollama / vLLM large-LLM judge client with constrained JSON decoding."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from typing import Any

from rageval.judges.base import JudgeResponse, JudgeTelemetry, extract_json_object


class OpenAICompatJudgeClient:
    """Connects to Ollama or vLLM OpenAI-compatible endpoints for 27B–35B+ open-weight judges.

    - Supports `backend="ollama"` (`format: "json"` via `/api/chat` or `/v1/chat/completions`)
      and `backend="vllm"` (`response_format: json_schema`).
    - Reads credentials strictly from environment variables (`api_key_env`), never hardcoded.
    - Tracks `judge_parse_success_rate` across retries so malformed outputs never silently corrupt scores.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:11434/v1",
        backend: str = "openai_compat",  # "openai_compat" | "vllm" | "ollama_native"
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_retries: int = 2,
        timeout: float = 180.0,
        num_ctx: int | None = None,
        http_client: Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.backend = backend
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout = timeout
        self.num_ctx = num_ctx
        self._http_client = http_client
        self.telemetry = JudgeTelemetry()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        token = os.environ.get(self.api_key_env)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _build_request(
        self,
        prompt: str,
        *,
        json_schema: dict[str, Any] | None,
        system_prompt: str | None,
    ) -> tuple[str, dict[str, Any]]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if self.backend == "ollama_native":
            url = f"{self.base_url}/api/chat"
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": json_schema if json_schema else "json",
                "options": {"temperature": self.temperature},
            }
            if self.num_ctx is not None:
                payload["options"]["num_ctx"] = self.num_ctx
            return url, payload

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.backend == "vllm" and json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "judge", "schema": json_schema},
            }
        else:
            payload["response_format"] = {"type": "json_object"}
        return url, payload

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = self._headers()
        if self._http_client is not None:
            return self._http_client(url, payload, headers)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _extract_content(raw_resp: dict[str, Any]) -> str:
        if raw_resp.get("choices"):
            msg = raw_resp["choices"][0].get("message") or {}
            return str(msg.get("content", ""))
        if "message" in raw_resp and isinstance(raw_resp["message"], dict):
            return str(raw_resp["message"].get("content", ""))
        return str(raw_resp.get("response", ""))

    def judge_json(
        self,
        prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        system_prompt: str | None = None,
    ) -> JudgeResponse:
        self.telemetry.total_calls += 1
        url, payload = self._build_request(
            prompt, json_schema=json_schema, system_prompt=system_prompt
        )
        last_error: str | None = None
        last_raw = ""
        attempts = 0
        for attempt in range(self.max_retries + 1):
            attempts = attempt + 1
            if attempt > 0:
                self.telemetry.retries += 1
            try:
                raw_resp = self._post(url, payload)
                last_raw = self._extract_content(raw_resp)
                parsed = extract_json_object(last_raw)
                if json_schema and "required" in json_schema:
                    missing = [k for k in json_schema["required"] if k not in parsed]
                    if missing:
                        raise ValueError(f"Missing required schema keys: {missing}")
                self.telemetry.parse_successes += 1
                return JudgeResponse(
                    model=self.model,
                    data=parsed,
                    ok=True,
                    raw_text=last_raw,
                    attempts=attempts,
                )
            except Exception as exc:
                last_error = str(exc)

        self.telemetry.parse_failures += 1
        return JudgeResponse(
            model=self.model,
            data=None,
            ok=False,
            raw_text=last_raw,
            error=last_error,
            attempts=attempts,
        )

"""Tests for Layer B — Cross-Family Judge Harness, Anti-Self-Preference Guard & Dual-Judge Consensus."""

from __future__ import annotations

from rageval.judges import (
    DualJudgeConsensus,
    MockJudgeClient,
    OpenAICompatJudgeClient,
    check_self_preference,
    cohens_kappa,
    detect_model_family,
    spearman_rho,
)


def test_model_family_and_anti_self_preference_guard():
    assert detect_model_family("medgemma-e4b") == "gemma"
    assert detect_model_family("gemma3:27b") == "gemma"
    assert detect_model_family("qwen4:35b") == "qwen"
    assert detect_model_family("qwen3.8:27b") == "qwen"

    # Same family triggers mandatory warning
    warns = check_self_preference("medgemma-e4b", ["gemma3:27b"])
    assert len(warns) == 1
    assert "ANTI_SELF_PREFERENCE_WARNING" in warns[0]

    # Cross-family passes cleanly
    assert check_self_preference("medgemma-e4b", ["qwen3:32b"]) == []


def test_structured_output_hardening_and_parse_telemetry():
    attempts = {"n": 0}

    def flaky_handler(_prompt: str):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return "NOT VALID JSON"
        return '{"score": 0.92, "rationale": "valid on retry"}'

    judge = MockJudgeClient(model="qwen3:32b", handler=flaky_handler, max_retries=2)
    resp = judge.judge_json("rate this", json_schema={"required": ["score"]})
    assert resp.ok is True
    assert resp.attempts == 2
    assert judge.telemetry.retries == 1
    assert judge.telemetry.judge_parse_success_rate == 1.0

    broken = MockJudgeClient(model="qwen3:32b", handler=lambda _: "still broken", max_retries=1)
    bad = broken.judge_json("rate this", json_schema={"required": ["score"]})
    assert bad.ok is False
    assert broken.telemetry.parse_failures == 1
    assert broken.telemetry.judge_parse_success_rate == 0.0


def test_dual_judge_consensus_kappa_and_spearman():
    scores_a = iter([0.9, 0.8, 0.4, 0.2, 0.85])
    scores_b = iter([0.88, 0.75, 0.45, 0.25, 0.80])
    ja = MockJudgeClient("qwen3:32b", handler=lambda _: {"score": next(scores_a)})
    jb = MockJudgeClient("gemma3:27b", handler=lambda _: {"score": next(scores_b)})

    consensus = DualJudgeConsensus(ja, jb, pass_threshold=0.7)
    for i in range(5):
        avg, _, _ = consensus.judge_score(f"prompt {i}")
        assert avg is not None

    rep = consensus.agreement_report()
    assert rep.paired_count == 5
    assert rep.cohens_kappa == 1.0
    assert rep.spearman_rho == 1.0
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert spearman_rho([0.1, 0.2, 0.3], [0.2, 0.4, 0.6]) == 1.0


def test_openai_compat_judge_client_payloads_for_ollama_and_vllm():
    captured: list[tuple[str, dict]] = []

    def fake_http(url, payload, headers):
        captured.append((url, payload))
        return {"choices": [{"message": {"content": '{"score": 0.9}'}}]}

    vllm_client = OpenAICompatJudgeClient(
        model="qwen4:35b",
        base_url="http://127.0.0.1:8000/v1",
        backend="vllm",
        http_client=fake_http,
    )
    schema = {"type": "object", "required": ["score"]}
    resp = vllm_client.judge_json("test", json_schema=schema)
    assert resp.ok is True
    assert captured[0][0].endswith("/chat/completions")
    assert captured[0][1]["response_format"]["json_schema"]["schema"] == schema

    ollama_client = OpenAICompatJudgeClient(
        model="qwen3.8:27b",
        base_url="http://127.0.0.1:11434",
        backend="ollama_native",
        num_ctx=4096,
        http_client=lambda url, payload, headers: (
            captured.append((url, payload)) or {"message": {"content": '{"score": 0.85}'}}
        ),
    )
    resp2 = ollama_client.judge_json("test", json_schema=schema)
    assert resp2.ok is True
    assert captured[1][0].endswith("/api/chat")
    assert captured[1][1]["options"]["num_ctx"] == 4096

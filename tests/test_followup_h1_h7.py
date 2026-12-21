from __future__ import annotations

import json
from pathlib import Path

import pytest

from rageval.adapters import GenericCallableAdapter
from rageval.adapters.generic import OpenAICompatRAGAdapter
from rageval.metrics.entailment import LexicalOverlapProxyBackend
from rageval.metrics.numeric import (
    audit_numeric_fidelity,
    evaluate_gold_facts,
    extract_quantities,
    load_unit_lexicon,
)
from rageval.runner import BenchmarkRunner
from rageval.schemas import EvalCase, GoldFact
from rageval.schemas import RetrievedChunk as C

FIN_UNITS_PATH = Path(__file__).resolve().parents[1] / "configs" / "unit_lexicon_finance.yaml"
FIN_ENTITIES = {"revenue": {"revenue", "sales"}, "operating_margin": {"operating", "margin"}}
REV_FACT = [GoldFact(entity="revenue", attribute="total", value=4.2e9, unit="USD")]


def _units():
    return load_unit_lexicon(FIN_UNITS_PATH)


def _usd(text, units):
    return [(q.canonical_value, q.canonical_unit) for q in extract_quantities(text, unit_lexicon=units)
            if q.canonical_unit == "USD"]


# H1: a compact magnitude suffix is parsed, and a decimal is never truncated
def test_h1_compact_suffix_with_currency_prefix():
    assert _usd("Revenue was $4.2B.", _units()) == [(pytest.approx(4.2e9), "USD")]


def test_h1_unknown_suffix_extracts_nothing_never_a_truncated_number():
    units = {"units": {"USD": {"aliases": ["$"], "dimension": "currency_usd", "prefix_ok": True}}, "magnitudes": {}}
    assert _usd("Revenue was $4.2X.", units) == []


def test_h1_correct_compact_answer_is_supported_not_contradicted():
    r = audit_numeric_fidelity("Total revenue was $4.2B in fiscal 2025.",
                               [C(1, "k", "a.pdf", 1, "Total revenue was 4.2 billion USD in fiscal 2025.")],
                               entity_lexicon=FIN_ENTITIES, unit_lexicon=_units())
    assert (r.supported_quantities, r.hard_numeric_contradiction_count) == (1, 0)


# H2: attached magnitudes and plural currency words (shipped finance lexicon)
def test_h2_attached_magnitude_before_alias():
    assert _usd("Revenue was 4.2bn USD.", _units()) == [(pytest.approx(4.2e9), "USD")]


def test_h2_currency_words_in_shipped_lexicon():
    assert _usd("Revenue was 4.2 billion dollars.", _units()) == [(pytest.approx(4.2e9), "USD")]


def test_h2_currency_words_are_suffix_only():
    assert _usd("Revenue was dollars 4.2 billion.", _units()) == []


def test_h2_guard_plain_prefixed_amount_unchanged():
    assert _usd("Revenue was $4.20.", _units()) == [(pytest.approx(4.2), "USD")]


# H3: a gold fact is unverifiable (not missed) when its clause has a number nothing could parse
NO_WORD_UNITS = {"units": {"USD": {"aliases": ["usd", "$"], "dimension": "currency_usd", "prefix_ok": True}},
                 "magnitudes": {"billion": 1e9}}


def test_h3_unparsed_number_makes_fact_unverifiable():
    recall, _, _ = evaluate_gold_facts("Total revenue was 4.2 billion dollars.", REV_FACT,
                                       entity_lexicon=FIN_ENTITIES, unit_lexicon=NO_WORD_UNITS)
    assert recall is None
    r = audit_numeric_fidelity("Total revenue was 4.2 billion dollars.", [], gold_facts=REV_FACT,
                               entity_lexicon=FIN_ENTITIES, unit_lexicon=NO_WORD_UNITS)
    assert r.gold_fact_unparsed_count == 1


def test_h3_parsed_wrong_value_stays_a_critical_error_despite_other_numbers():
    recall, _, crit = evaluate_gold_facts("Total revenue was 3 billion USD across 17 regions.", REV_FACT,
                                          entity_lexicon=FIN_ENTITIES, unit_lexicon=_units())
    assert recall == 0.0 and crit == 1.0


def test_h3_guard_no_number_is_still_a_miss():
    recall, _, _ = evaluate_gold_facts("Revenue grew strongly.", REV_FACT,
                                       entity_lexicon=FIN_ENTITIES, unit_lexicon=NO_WORD_UNITS)
    assert recall == 0.0


def test_h3_guard_year_and_citation_numbers_do_not_count():
    recall, _, _ = evaluate_gold_facts("Revenue grew strongly in fiscal 2025 [1].", REV_FACT,
                                       entity_lexicon=FIN_ENTITIES, unit_lexicon=NO_WORD_UNITS)
    assert recall == 0.0


# H4: a null chunk field is absent, not a zero-hit result
def test_h4_null_chunk_field_is_a_contract_error(tmp_path: Path):
    body = {"choices": [{"message": {"content": "x"}}], "retrieved_chunks": None}
    ad = OpenAICompatRAGAdapter("h", endpoint_url="http://x", http_client=lambda m, u, p, h: body)
    rec = BenchmarkRunner(output_root=tmp_path).run([ad], [EvalCase("q1", "Q?")]).records_by_pipeline["h"][0]
    assert rec.status == "error"


def test_h4_guard_empty_list_still_zero_hit(tmp_path: Path):
    body = {"choices": [{"message": {"content": "x"}}], "retrieved_chunks": []}
    ad = OpenAICompatRAGAdapter("h", endpoint_url="http://x", http_client=lambda m, u, p, h: body)
    rec = BenchmarkRunner(output_root=tmp_path).run([ad], [EvalCase("q1", "Q?")]).records_by_pipeline["h"][0]
    assert rec.status == "ok"


# H5: mixed provenance and manifest history survive every later resume
def test_h5_mixed_provenance_is_sticky(tmp_path: Path):
    a = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "x", "retrieved_chunks": []})
    BenchmarkRunner(output_root=tmp_path).run([a], [EvalCase("q1", "Q?")], run_id="r")
    two = [EvalCase("q1", "Q?"), EvalCase("q2", "Q2?")]
    BenchmarkRunner(output_root=tmp_path).run([a], two, run_id="r", force_resume=True)
    BenchmarkRunner(output_root=tmp_path).run([a], two, run_id="r")  # normal resume, nothing changed
    m = json.loads((tmp_path / "r" / "run_manifest.json").read_text())
    assert m["mixed_provenance"] is True
    assert "cases_fingerprint" in m["mixed_keys"]
    assert len(m["manifest_history"]) >= 1


# H6: a changed pipeline behind the same adapter name is detected on resume
def test_h6_model_info_change_refuses_resume(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    v1 = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "x", "retrieved_chunks": []},
                                model_info={"adapter": "callable", "generator": "model-a"})
    v2 = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "y", "retrieved_chunks": []},
                                model_info={"adapter": "callable", "generator": "model-b"})
    BenchmarkRunner(output_root=tmp_path).run([v1], cases, run_id="r")
    with pytest.raises(ValueError):
        BenchmarkRunner(output_root=tmp_path).run([v2], cases, run_id="r")


def test_h6_legacy_manifest_resumes_with_identical_settings(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    a = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "x", "retrieved_chunks": []})
    BenchmarkRunner(output_root=tmp_path).run([a], cases, run_id="r")
    mp = tmp_path / "r" / "run_manifest.json"
    m = json.loads(mp.read_text())
    for spec in m.get("adapter_specs") or []:  # simulate a manifest written before H6/H7
        if isinstance(spec, dict):
            spec.pop("model_info_sha256", None)
            spec.pop("pipeline_version", None)
            spec.pop("callable_code_sha256", None)
    if isinstance(m.get("entailment_backend"), dict):
        m["entailment_backend"] = m["entailment_backend"]["name"]
    mp.write_text(json.dumps(m))
    BenchmarkRunner(output_root=tmp_path).run([a], cases, run_id="r")  # must not raise
    m2 = json.loads(mp.read_text())
    assert m2.get("legacy_fields_upgraded")


# H7: the entailment backend's configuration is part of provenance
def test_h7_backend_config_change_refuses_resume(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    a = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "x", "retrieved_chunks": []})
    BenchmarkRunner(output_root=tmp_path).run([a], cases, run_id="r")
    with pytest.raises(ValueError):
        BenchmarkRunner(output_root=tmp_path,
                        entailment_backend=LexicalOverlapProxyBackend(unit_lexicon=_units())).run([a], cases, run_id="r")


def test_h7_guard_identical_backend_config_resumes(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    a = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "x", "retrieved_chunks": []})
    BenchmarkRunner(output_root=tmp_path, entailment_backend=LexicalOverlapProxyBackend(unit_lexicon=_units())).run(
        [a], cases, run_id="r")
    BenchmarkRunner(output_root=tmp_path, entailment_backend=LexicalOverlapProxyBackend(unit_lexicon=_units())).run(
        [a], cases, run_id="r")

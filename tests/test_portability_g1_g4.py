from __future__ import annotations

from pathlib import Path

import pytest

from rageval.adapters.generic import OpenAICompatRAGAdapter
from rageval.metrics.citations import audit_citations
from rageval.metrics.entailment import LexicalOverlapProxyBackend
from rageval.metrics.numeric import audit_numeric_fidelity, evaluate_gold_facts, extract_quantities
from rageval.runner import BenchmarkRunner
from rageval.schemas import EvalCase, GoldFact
from rageval.schemas import RetrievedChunk as C

FIN_ENTITIES = {"revenue": {"revenue", "sales"}, "operating_margin": {"operating", "margin"}}
FIN_UNITS = {
    "units": {
        "USD": {"aliases": ["usd", "us$", "$"], "dimension": "currency_usd", "prefix_ok": True},
        "EUR": {"aliases": ["eur", "€"], "dimension": "currency_eur", "prefix_ok": True},
    },
    "magnitudes": {"thousand": 1e3, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12},
}
SRC = "Total revenue was 4.2 billion USD in fiscal 2025, up 8% from 2024. Operating margin was 21%."


def _ch():
    return [C(1, "k1", "10k_2025.pdf", 12, SRC)]


# G1: gold facts whose entity is not in the lexicon are unverifiable, not missed
def test_g1_uncovered_gold_fact_is_not_scored_zero():
    f = [GoldFact(entity="revenue", attribute="growth", value=8, unit="%")]
    recall, _, _ = evaluate_gold_facts("Revenue rose 8% in fiscal 2025.", f)  # default (medical) lexicon
    assert recall is None


def test_g1_recall_uses_only_covered_facts():
    f = [GoldFact(entity="revenue", attribute="growth", value=8, unit="%"),
         GoldFact(entity="rectum", attribute="V70", value=4, unit="%")]
    recall, _, _ = evaluate_gold_facts("Rectal V70 was 4%. Revenue rose 8%.", f)
    assert recall == 1.0


def test_g1_coverage_check_lists_uncovered_entities():
    from rageval.metrics.numeric import (
        gold_fact_coverage,  # new API; imported here so the other tests still run
    )

    f = [GoldFact(entity="revenue", attribute="growth", value=8, unit="%"),
         GoldFact(entity="rectum", attribute="V70", value=4, unit="%")]
    assert gold_fact_coverage(f) == ["revenue"]
    assert gold_fact_coverage(f, entity_lexicon=FIN_ENTITIES) == ["rectum"]


def test_g1_audit_reports_uncovered_count():
    f = [GoldFact(entity="revenue", attribute="growth", value=8, unit="%")]
    r = audit_numeric_fidelity("Revenue rose 8%.", _ch(), gold_facts=f)
    assert r.gold_fact_uncovered_count == 1


# G2: an extensible unit registry (currency and magnitude words)
def test_g2_wrong_money_value_is_a_contradiction():
    r = audit_numeric_fidelity("Total revenue was 9.9 billion USD in fiscal 2025.", _ch(),
                               entity_lexicon=FIN_ENTITIES, unit_lexicon=FIN_UNITS)
    assert r.hard_numeric_contradiction_count == 1


def test_g2_magnitude_conversion_supports_equal_amounts():
    r = audit_numeric_fidelity("Total revenue was 4,200 million USD in fiscal 2025.", _ch(),
                               entity_lexicon=FIN_ENTITIES, unit_lexicon=FIN_UNITS)
    assert r.supported_quantities == 1 and r.hard_numeric_contradiction_count == 0


def test_g2_currency_prefix_form_is_extracted():
    q = [x for x in extract_quantities("Revenue was $4.2 billion.", unit_lexicon=FIN_UNITS) if x.canonical_unit == "USD"]
    assert len(q) == 1 and abs(q[0].canonical_value - 4.2e9) < 1


def test_g2_citation_check_sees_wrong_money_value():
    backend = LexicalOverlapProxyBackend(unit_lexicon=FIN_UNITS)
    wrong = audit_citations("Total revenue was 9.9 billion USD in fiscal 2025 [1].", _ch(), backend=backend)
    right = audit_citations("Total revenue was 4.2 billion USD in fiscal 2025 [1].", _ch(), backend=backend)
    assert wrong.targeted_entailment_rate == 0.0
    assert right.targeted_entailment_rate == 1.0


def test_g2_guard_default_units_unchanged():
    assert [q.raw_text for q in extract_quantities("Spinal cord Dmax was 45 Gy.")] == ["45 Gy"]
    assert all(q.canonical_unit != "USD" for q in extract_quantities("Revenue was 4.2 billion USD."))


# G3: the entity and unit lexicons are part of resume provenance
def _adapter():
    from rageval.adapters import GenericCallableAdapter
    return GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "x", "retrieved_chunks": []})


def test_g3_resume_refuses_changed_entity_lexicon(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path, entity_lexicon=FIN_ENTITIES).run([_adapter()], cases, run_id="r")
    with pytest.raises(ValueError):
        BenchmarkRunner(output_root=tmp_path, entity_lexicon={"revenue": {"revenue"}}).run([_adapter()], cases, run_id="r")


def test_g3_resume_refuses_changed_unit_lexicon(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path, unit_lexicon=FIN_UNITS).run([_adapter()], cases, run_id="r")
    with pytest.raises(ValueError):
        BenchmarkRunner(output_root=tmp_path, unit_lexicon=None).run([_adapter()], cases, run_id="r")


def test_g3_forced_resume_rescores_reused_records(tmp_path: Path):
    from rageval.adapters import GenericCallableAdapter

    ad = GenericCallableAdapter("p", query_fn=lambda q, **k: {
        "answer": "Revenue rose 8% in fiscal 2025 [1].",
        "retrieved_chunks": [{"rank": 1, "chunk_id": "k1", "source": "10k.pdf", "page": 12, "text": SRC}]})
    cases = [EvalCase("q1", "Q?", gold_facts=[GoldFact(entity="revenue", attribute="growth", value=8, unit="%")])]
    first = BenchmarkRunner(output_root=tmp_path).run([ad], cases, run_id="r")
    assert first.records_by_pipeline["p"][0].metrics.get("gold_fact_recall") is None  # uncovered under default lexicon
    again = BenchmarkRunner(output_root=tmp_path, entity_lexicon=FIN_ENTITIES).run([ad], cases, run_id="r", force_resume=True)
    rec = again.records_by_pipeline["p"][0]
    assert rec.metrics.get("gold_fact_recall") == 1.0  # re-scored under the new lexicon, not reused stale
    assert rec.metrics.get("gold_fact_uncovered_count") == 0


def test_g3_guard_same_lexicons_resume_fine(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path, entity_lexicon=FIN_ENTITIES, unit_lexicon=FIN_UNITS).run([_adapter()], cases, run_id="r")
    BenchmarkRunner(output_root=tmp_path, entity_lexicon=FIN_ENTITIES, unit_lexicon=FIN_UNITS).run([_adapter()], cases, run_id="r")


# G4: an HTTP endpoint that returns no retrieved chunks is a visible contract failure
def _plain_chat(url, payload, headers):
    return {"choices": [{"message": {"content": "Revenue was 4.2 billion USD [1]."}}], "model": "x"}


def test_g4_no_chunks_is_an_error_record_by_default(tmp_path: Path):
    ad = OpenAICompatRAGAdapter("http-rag", endpoint_url="http://x/v1/chat/completions",
                                http_client=lambda m, u, p, h: _plain_chat(u, p, h))
    rec = BenchmarkRunner(output_root=tmp_path).run([ad], [EvalCase("q1", "Q?")]).records_by_pipeline["http-rag"][0]
    assert rec.status == "error" and "retrieved_chunks" in (rec.error or "")


def test_g4_explicit_empty_chunk_list_is_a_valid_zero_hit_result(tmp_path: Path):
    def empty_hits(m, u, p, h):
        return {"choices": [{"message": {"content": "No relevant documents found."}}], "retrieved_chunks": []}

    ad = OpenAICompatRAGAdapter("http-rag", endpoint_url="http://x/v1/chat/completions", http_client=empty_hits)
    rec = BenchmarkRunner(output_root=tmp_path).run([ad], [EvalCase("q1", "Q?")]).records_by_pipeline["http-rag"][0]
    assert rec.status == "ok"
    assert not any("NO_RETRIEVED_CHUNKS_RETURNED" in w for w in rec.warnings)


def test_g4_opt_out_keeps_answer_and_warns(tmp_path: Path):
    ad = OpenAICompatRAGAdapter("http-rag", endpoint_url="http://x/v1/chat/completions", require_chunks=False,
                                http_client=lambda m, u, p, h: _plain_chat(u, p, h))
    rec = BenchmarkRunner(output_root=tmp_path).run([ad], [EvalCase("q1", "Q?")]).records_by_pipeline["http-rag"][0]
    assert rec.status == "ok"
    assert any("NO_RETRIEVED_CHUNKS_RETURNED" in w for w in rec.warnings)

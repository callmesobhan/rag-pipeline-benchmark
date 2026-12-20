from __future__ import annotations

import json
from pathlib import Path

from rageval.adapters import GenericCallableAdapter
from rageval.adapters.mock import MockRAGAdapter
from rageval.metrics.citations import audit_citations
from rageval.metrics.numeric import audit_numeric_fidelity
from rageval.runner import BenchmarkRunner
from rageval.schemas import EvalCase
from rageval.schemas import RetrievedChunk as C
from rageval.stats import ppi_calibrated_ci


# C1: an unknown entity with its own subject must not inherit a known entity from earlier in the sentence
def test_c1_unknown_subject_does_not_inherit_known_entity():
    ch = [C(1, "a", "s.pdf", 1, "Rectal V70 was 12%, widget score was 4%.")]
    r = audit_numeric_fidelity("Rectal V70 was 4%.", ch)
    assert r.supported_quantities == 0


def test_c1_true_anaphora_still_inherits():
    ch = [C(1, "a", "s.pdf", 1, "Rectal V70 was 12% at baseline; it was 4% after spacer placement.")]
    r = audit_numeric_fidelity("Rectal V70 was 4%.", ch)
    assert r.supported_quantities == 1


# C2: records written before is_mock existed must not launder mock output
def test_c2_legacy_record_infers_mock_from_model_info():
    from rageval.schemas import EvalRecord
    rec = EvalRecord.from_dict({
        "run_id": "r", "pipeline_name": "p", "case_id": "q1", "question": "Q?",
        "response": {"answer": "x", "model_info": {"adapter": "mock", "generator": "mock-generator-v1"}},
    })
    assert rec.is_mock is True


def test_c2_legacy_mock_records_keep_watermark_on_forced_resume(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path, allow_mock=True).run([MockRAGAdapter("p")], cases, run_id="r")
    rec_path = tmp_path / "r" / "p" / "records.jsonl"
    rows = [json.loads(line) for line in rec_path.read_text().splitlines() if line.strip()]
    for row in rows:
        row.pop("is_mock", None)  # simulate a pre-fix checkpoint
    rec_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "r" / "run_manifest.json").unlink()  # pre-fix runs had no manifest
    real = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "real", "retrieved_chunks": []})
    BenchmarkRunner(output_root=tmp_path).run([real], cases, run_id="r", force_resume=True)
    manifest = json.loads((tmp_path / "r" / "run_manifest.json").read_text())
    assert manifest["contains_mock"] is True


def test_c2_watermark_is_sticky_across_forced_resume(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path, allow_mock=True).run([MockRAGAdapter("p")], cases, run_id="r")
    real = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "real", "retrieved_chunks": []})
    BenchmarkRunner(output_root=tmp_path).run([real], [EvalCase("q2", "Other?")], run_id="r", force_resume=True)
    manifest = json.loads((tmp_path / "r" / "run_manifest.json").read_text())
    assert manifest["contains_mock"] is True


# C3: an unverified (None) verdict is excluded from citation denominators, not scored as unsupported
class _NoneBackend:
    name = "llm_judge:test"

    def entails(self, claim, premise):
        return None


def test_c3_unverified_verdict_excluded_from_citation_scores():
    ch = [C(1, "a", "s.pdf", 1, "Spinal cord Dmax is 45 Gy.")]
    r = audit_citations("Spinal cord Dmax is 45 Gy [1].", ch, backend=_NoneBackend())
    assert r.entailment_unverified_count == 1
    assert r.targeted_entailment_rate is None
    assert r.citation_precision is None
    assert r.citation_f1 is None


def test_c3_mixed_verified_and_unverified_scores_only_verified():
    class Half:
        name = "llm_judge:half"

        def entails(self, claim, premise):
            return True if "45 Gy" in claim else None

    ch = [C(1, "a", "s.pdf", 1, "Spinal cord Dmax is 45 Gy. Kidney mean dose limit is 18 Gy.")]
    r = audit_citations("Spinal cord Dmax is 45 Gy [1]. Kidney mean dose limit is 18 Gy [1].", ch, backend=Half())
    assert r.entailment_unverified_count == 1
    assert r.targeted_entailment_rate == 1.0


# C4: negation outside the matched span does not flip polarity
def test_c4_negation_after_matched_span_is_out_of_scope():
    ch = [C(1, "a", "s.pdf", 1, "The spacer reduced rectal toxicity without increasing bladder dose.")]
    assert audit_citations("The spacer reduced rectal toxicity [1].", ch).targeted_entailment_rate == 1.0


def test_c4_negation_before_repeated_shared_token_is_out_of_scope():
    ch = [C(1, "a", "s.pdf", 1, "The spacer reduced rectal toxicity without increasing toxicity elsewhere.")]
    assert audit_citations("The spacer reduced rectal toxicity [1].", ch).targeted_entailment_rate == 1.0


def test_c4_negation_inside_matched_span_still_blocks():
    ch = [C(1, "a", "s.pdf", 1, "The spacer did not reduce rectal toxicity in this cohort.")]
    assert audit_citations("The spacer reduced rectal toxicity [1].", ch).targeted_entailment_rate == 0.0


# C5: a PPI interval that leaves the metric range is flagged (not clipped)
def test_c5_ppi_interval_outside_bounds_is_flagged():
    est = ppi_calibrated_ci([0.8, 0.7], [1.0, 0.0], [0.7, 0.2])
    assert est.ci95_high is not None and est.ci95_high > 1.0
    assert getattr(est, "ci_exceeds_bounds", None) is True

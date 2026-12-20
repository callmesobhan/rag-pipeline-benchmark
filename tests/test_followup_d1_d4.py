from __future__ import annotations

import json
from pathlib import Path

import pytest

from rageval.adapters import GenericCallableAdapter
from rageval.adapters.mock import MockRAGAdapter
from rageval.metrics.citations import audit_citations
from rageval.metrics.numeric import audit_numeric_fidelity
from rageval.runner import BenchmarkRunner
from rageval.schemas import EvalCase, EvalRecord
from rageval.schemas import RetrievedChunk as C


# D1: anaphora with more than one candidate entity group is unverified, never inherited
def test_d1_ambiguous_anaphora_is_unverified_not_supported_or_contradicted():
    ch = [C(1, "a", "s.pdf", 1, "Rectal V70 was 12%, bladder V70 was 8%, it was 4%.")]
    r = audit_numeric_fidelity("Rectal V70 was 4%.", ch)
    assert r.supported_quantities == 0
    assert r.hard_numeric_contradiction_count == 0
    assert r.numeric_unverified_count == 1


def test_d1_ambiguous_anaphora_also_unverified_for_second_entity():
    ch = [C(1, "a", "s.pdf", 1, "Rectal V70 was 12%, bladder V70 was 8%, it was 4%.")]
    r = audit_numeric_fidelity("Bladder V70 was 4%.", ch)
    assert r.supported_quantities == 0
    assert r.hard_numeric_contradiction_count == 0
    assert r.numeric_unverified_count == 1


def test_d1_unambiguous_wrong_value_is_still_a_contradiction():
    ch = [C(1, "a", "s.pdf", 1, "Rectal V70 was 12%, bladder V70 was 8%.")]
    r = audit_numeric_fidelity("Rectal V70 was 4%.", ch)
    assert r.hard_numeric_contradiction_count == 1


def test_d1_single_antecedent_still_inherits():
    ch = [C(1, "a", "s.pdf", 1, "Rectal V70 was 12% at baseline; it was 4% after spacer placement.")]
    assert audit_numeric_fidelity("Rectal V70 was 4%.", ch).supported_quantities == 1


# D2: no adapter and no generator means provenance is unknown, whatever else model_info holds
def _legacy(model_info):
    return EvalRecord.from_dict({
        "run_id": "r", "pipeline_name": "p", "case_id": "q", "question": "Q?",
        "response": {"answer": "x", "model_info": model_info},
    })


def test_d2_model_info_without_identity_is_provenance_unknown():
    rec = _legacy({"temperature": 0})
    assert rec.provenance_unknown is True
    assert rec.is_mock is False


def test_d2_model_info_with_real_adapter_is_known():
    rec = _legacy({"adapter": "pure_rag", "generator": "gemma4:12b"})
    assert rec.provenance_unknown is False
    assert rec.is_mock is False


# D3: a non-resume run into an existing run id must not mix runs or drop the watermark
def _seed_mock_run(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path, allow_mock=True).run([MockRAGAdapter("p")], cases, run_id="r")
    real = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "real", "retrieved_chunks": []})
    return cases, real


def test_d3_no_resume_into_existing_run_refuses(tmp_path: Path):
    cases, real = _seed_mock_run(tmp_path)
    with pytest.raises(ValueError):
        BenchmarkRunner(output_root=tmp_path).run([real], cases, run_id="r", resume=False)


def test_d3_no_resume_refuses_with_records_but_no_manifest(tmp_path: Path):
    cases, real = _seed_mock_run(tmp_path)
    (tmp_path / "r" / "run_manifest.json").unlink()  # only pipeline-subdirectory checkpoints remain
    with pytest.raises(ValueError):
        BenchmarkRunner(output_root=tmp_path).run([real], cases, run_id="r", resume=False)


def test_d3_overwrite_archives_old_run_and_starts_clean(tmp_path: Path):
    cases, real = _seed_mock_run(tmp_path)
    BenchmarkRunner(output_root=tmp_path).run([real], cases, run_id="r", resume=False, overwrite=True)
    rows = [json.loads(x) for x in (tmp_path / "r" / "p" / "records.jsonl").read_text().splitlines() if x.strip()]
    assert len(rows) == 1 and rows[0]["is_mock"] is False
    assert json.loads((tmp_path / "r" / "run_manifest.json").read_text())["contains_mock"] is False
    archives = [d for d in tmp_path.iterdir() if d.is_dir() and d.name.startswith("r.archived-")]
    assert len(archives) == 1
    assert json.loads((archives[0] / "run_manifest.json").read_text())["contains_mock"] is True


# D4: every citation token of an unverified claim leaves the precision denominator
class _NoneBackend:
    name = "llm_judge:none"

    def entails(self, claim, premise):
        return None


def test_d4_unverified_claim_with_invalid_ref_gives_none_precision():
    ch = [C(1, "a", "s.pdf", 1, "Spinal cord Dmax is 45 Gy.")]
    r = audit_citations("Spinal cord Dmax is 45 Gy [1][9].", ch, backend=_NoneBackend())
    assert r.entailment_unverified_count == 1
    assert r.citation_precision is None
    assert r.citation_f1 is None
    assert r.citation_validity_rate == 0.5  # the invalid [9] still counts against validity


def test_d4_verified_claim_invalid_ref_still_counts_against_precision():
    ch = [C(1, "a", "s.pdf", 1, "Spinal cord Dmax is 45 Gy.")]
    r = audit_citations("Spinal cord Dmax is 45 Gy [1][9].", ch)
    assert r.citation_precision == 0.5

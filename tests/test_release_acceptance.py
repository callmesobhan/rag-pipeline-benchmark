"""Acceptance tests for benchmark v1. Frozen: change the code, not this file."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import re
import sys
from pathlib import Path

import pytest

from rageval.adapters.generic import GenericCallableAdapter
from rageval.adapters.mock import MockRAGAdapter
from rageval.bench import baselines, build, score, speed, validate
from rageval.bench.score import (
    Analysis,
    Prediction,
    leaderboard,
    numeric_correct,
    score_case,
    score_system,
    token_f1,
)
from rageval.cli import main as cli_main
from rageval.datasets.loader import load_dataset
from rageval.judges.base import JudgeResponse, JudgeTelemetry
from rageval.judges.consensus import DualJudgeConsensus
from rageval.judges.openai_compat import OpenAICompatJudgeClient
from rageval.metrics.citations import audit_citations
from rageval.metrics.entailment import LexicalOverlapProxyBackend, NLIEntailmentBackend
from rageval.metrics.ingestion import audit_corpus
from rageval.metrics.ir import compute_ir_metrics
from rageval.metrics.numeric import NumericQuantity, _wording_covers
from rageval.metrics.ragas_bridge import _score_with_judge
from rageval.metrics.ragchecker import audit_claim_diagnostics
from rageval.metrics.rgb import is_abstention
from rageval.report import render_html_report, render_markdown_report
from rageval.runner import BenchmarkRunner
from rageval.schemas import EvalCase, EvalRecord, RAGResponse, RetrievedChunk
from rageval.stats import (
    compare_two_pipelines,
    holm_bonferroni_adjust,
    paired_permutation_pvalue,
    ppi_calibrated_ci,
)


def chunk(rank: int, text: str = "x", cid: str = "", source: str = "a.pdf") -> RetrievedChunk:
    return RetrievedChunk(rank, cid or f"c{rank}", source, 1, text)


class Judge:
    def __init__(self, value: object) -> None:
        self.model, self.value, self.telemetry = "j", value, JudgeTelemetry()

    def judge_json(self, prompt, **kw):
        return JudgeResponse("j", {"score": self.value}, True)


# --- Part A: defects of c3db5a7 ---------------------------------------------------------------

def test_a1_uncited_statements_lower_citation_recall():
    ch = [chunk(1, "The spacer reduced rectal toxicity in the trial.")]
    invented = " ".join(f"Invented statement number {w} concerns unrelated clinical outcomes." for w in ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota"])
    r = audit_citations("The spacer reduced rectal toxicity in the trial [1]. " + invented, ch)
    assert r.targeted_entailment_rate == 0.1
    assert r.citation_precision == 1.0
    assert r.citation_f1 == pytest.approx(2 * 0.1 / 1.1, abs=1e-4)


@pytest.mark.parametrize("text", [
    "I could not find this information in the documents.", "The provided documents don't mention this.",
    "The context is silent on that point.", "This question cannot be answered from the sources.", "I cannot answer this question.",
    "There is not enough information to answer.", "I don't know.", "None of the retrieved passages address this question.",
    "The sources do not report the price of the device.",
])
def test_a2_refusals(text):
    assert is_abstention(text)


@pytest.mark.parametrize("text", [
    "No evidence of rectal injury was seen.", "There were insufficient data to pool, and the risk was 5%.",
    "No evidence was found linking treatment to injury.", "Participants abstained from alcohol during the study.",
    "The guideline does not include a dose limit.", "No data were lost.", "Spacers reduce rectal dose.",
])
def test_a2_findings_are_not_refusals(text):
    assert not is_abstention(text)


@pytest.mark.parametrize("bad", [8, 85, float("nan"), float("inf"), True, False, -1, "high", None, "1e3"])
def test_a3_invalid_judge_scores_are_rejected(bad):
    assert _score_with_judge(Judge(bad), "p") is None
    assert DualJudgeConsensus(Judge(bad), Judge(0.5)).judge_score("p")[0] is None


def test_a3_valid_judge_scores_and_mean():
    assert _score_with_judge(Judge("0.9"), "p") == 0.9
    assert [_score_with_judge(Judge(v), "p") for v in (0, 1)] == [0.0, 1.0]
    dual = DualJudgeConsensus(Judge(0.2), Judge(0.6))
    assert dual.judge_score("p")[0] == 0.4
    split = DualJudgeConsensus(Judge(0.5), Judge(0.9))
    split.judge_score("p")
    assert split.agreement_report().cohens_kappa == 0.0  # 0.5 fails and 0.9 passes the 0.7 threshold


def test_a4_ndcg_exact_values():
    case = EvalCase("q", "?", gold_substrings=["alpha", "beta", "gamma"])
    assert compute_ir_metrics([chunk(1, "alpha beta gamma")], case)["ndcg_at_5"] == 1.0
    ideal = 1 + 1 / math.log2(3) + 0.5
    two = compute_ir_metrics([chunk(1, "alpha beta")], case)
    assert two["ndcg_at_5"] == pytest.approx((1 + 1 / math.log2(3)) / ideal, abs=1e-4)
    one = EvalCase("q", "?", gold_chunk_ids=["g"])
    at = lambda r: compute_ir_metrics([chunk(i, cid="g" if i == r else "") for i in range(1, 9)], one)  # noqa: E731
    assert [at(r)["ndcg_at_5"] for r in (1, 2, 3, 5, 6)] == [1.0, 0.6309, 0.5, 0.3869, 0.0]
    assert [at(r)["mrr_at_5"] for r in (1, 2, 5, 6)] == [1.0, 0.5, 0.2, 0.0]
    late = [chunk(i, "alpha beta" if i == 5 else "x") for i in range(1, 6)]
    assert compute_ir_metrics(late, case)["ndcg_at_5"] == pytest.approx(1 / math.log2(6) / ideal, abs=1e-4)  # one slot left
    twice = EvalCase("q", "?", gold_substrings=["Paris", "paris", "France"])
    assert compute_ir_metrics([chunk(1, "Paris, France")], twice)["ndcg_at_5"] == 1.0
    graded = EvalCase("q", "?", qrels={"a": 2.0, "b": 1.0})
    got = compute_ir_metrics([chunk(1, cid="b"), chunk(2, cid="a")], graded)["ndcg_at_5"]
    assert got == pytest.approx((1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3)), abs=1e-4)


def test_a5_qrels_ignore_case_in_file_names_only():
    ch = [chunk(1, source="docs/Report.PDF", cid="C1")]
    assert compute_ir_metrics(ch, EvalCase("q", "?", qrels={"Report.pdf": 1.0}))["recall_at_5"] == 1.0
    assert compute_ir_metrics(ch, EvalCase("q", "?", qrels={"Report.pdf:1": 1.0}))["recall_at_5"] == 1.0
    assert compute_ir_metrics(ch, EvalCase("q", "?", qrels={"c1": 1.0}))["recall_at_5"] == 0.0
    both = {"Report.PDF": 1.0, "report.pdf": 0.0}
    assert compute_ir_metrics(ch, EvalCase("q", "?", qrels={"C1": 0.0, "report.pdf": 1.0}))["recall_at_5"] == 1.0
    assert compute_ir_metrics(ch, EvalCase("q", "?", qrels={"Report.PDF": 0.0, "report.pdf": 1.0}))["recall_at_5"] == 0.0
    for qrels in (both, dict(reversed(both.items()))):
        assert compute_ir_metrics(ch, EvalCase("q", "?", qrels=qrels))["recall_at_5"] == 1.0


def test_a6_duplicate_case_ids_are_rejected(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"case_id": "x", "question": "a"}\n' * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate case_id"):
        load_dataset(p, strict_hash=False)


def test_a7_vllm_requests_a_strict_schema():
    seen = []
    client = OpenAICompatJudgeClient("m", backend="vllm", http_client=lambda u, p, h: seen.append(p) or {"choices": [{"message": {"content": '{"score": 1}'}}]})
    client.judge_json("p", json_schema={"type": "object", "required": ["score"]})
    assert "guided_json" not in seen[0]
    assert seen[0]["response_format"]["type"] == "json_schema"
    assert seen[0]["response_format"]["json_schema"]["schema"]["required"] == ["score"]


def _records(name: str, values: list[float], metric: str = "m") -> list[EvalRecord]:
    return [EvalRecord("r", name, f"q{i}", "standard", "?", RAGResponse("a"), {metric: v}) for i, v in enumerate(values)]


def test_a8_related_questions_count_once():
    a, b = _records("a", [0.0] * 20), _records("b", [1.0] * 20)
    clusters = {f"q{i}": str(i // 10) for i in range(20)}
    free, grouped = compare_two_pipelines("a", a, "b", b)[0], compare_two_pipelines("a", a, "b", b, clusters=clusters)[0]
    assert (free.n_paired, free.significant_at_05) == (20, True)
    assert grouped.n_shared_cases == 2
    mixed = compare_two_pipelines("a", a[:2], "b", b[:2], clusters={"q1": "q0"})[0]
    assert (mixed.n_paired, mixed.n_shared_cases) == (2, 2)
    assert (grouped.n_paired, grouped.significant_at_05, grouped.mean_diff_b_minus_a) == (2, False, 1.0)


def _callable_run(tmp_path, answers: dict[str, str], cases: list[EvalCase]):
    def make(name, text):
        def query(question, **kw):
            if text == "ERROR":
                raise RuntimeError("down")
            return {"answer": text, "retrieved_chunks": [{"rank": 1, "chunk_id": "g" if text == "good" else "z", "source": "s", "text": "t"}]}
        return GenericCallableAdapter(name, query_fn=query, model_info={"adapter": "callable", "generator": "llama"})
    runner = BenchmarkRunner(output_root=tmp_path)
    return runner.run(adapters=[make(n, t) for n, t in answers.items()], cases=cases, run_id="r", ingest_corpus=False)


def test_a9_one_correction_over_all_pairs_and_error_policy(tmp_path):
    cases = [EvalCase(f"q{i}", "Which?", gold_chunk_ids=["g"], metadata={"cluster_id": i // 2}) for i in range(16)]
    res = _callable_run(tmp_path, {"a": "good", "b": "bad", "c": "ERROR"}, cases)
    sizes = {c.holm_family_size for c in res.pairwise_comparisons}
    assert {c.n_shared_cases for c in res.pairwise_comparisons} == {8}  # cluster 0 counts as a cluster
    tested = [c for c in res.pairwise_comparisons if c.min_attainable_p < 1]
    assert sizes == {len(tested)}
    assert len({(c.pipeline_a, c.pipeline_b) for c in tested}) > 1
    failed = res.records_by_pipeline["c"][0].metrics
    assert failed["recall_at_5"] == 0.0
    # Worst value for a lower-is-better rate is 1, not 0
    facts = [EvalCase.from_dict({"case_id": "f", "question": "?", "gold_facts": [{"entity": "dose", "value": 1}]})]
    bad = _callable_run(tmp_path / "2", {"c": "ERROR"}, facts).records_by_pipeline["c"][0].metrics
    assert bad["critical_numeric_error_rate"] == 1.0
    md, page = render_markdown_report(res), render_html_report(res)
    main = md[md.index("Leaderboard"):md.index("Experimental diagnostics")]
    assert "Recall@5" in main and "Cit F1" not in main and "Faithful" not in main
    assert "Do not rank pipelines" in md and "Do not rank pipelines" in page


# --- Part B: exact values that planted bugs change ----------------------------------------------

def test_b1_statistics_exact():
    assert holm_bonferroni_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert paired_permutation_pvalue([0.0] * 40, [1.0] * 40) == round(1 / 4001, 4)
    from rageval.stats import _permutation_pvalue
    assert _permutation_pvalue([0.0] * 40, [1.0] * 40) == 1 / 4001
    human, judge = [0.0, 1.0, 1.0, 0.0, 1.0], [0.1, 0.9, 0.6, 0.4, 0.8]
    unlab = [0.2, 0.4, 0.6, 0.8, 0.9, 0.7]
    mh, mj = 0.6, sum(judge) / 5
    cov = sum((h - mh) * (j - mj) for h, j in zip(human, judge, strict=True)) / 4
    var = sum((j - mj) ** 2 for j in judge) / 4
    lam = min(1.0, cov / ((1 + 5 / 6) * var))
    est = ppi_calibrated_ci(unlab, human, judge)
    assert 0 < lam < 1
    assert est.power_tuning_lambda == round(lam, 4)
    assert est.ppi_estimate == round(lam * sum(unlab) / 6 + mh - lam * mj, 4)


def test_b2_lexical_threshold_and_negation():
    entails = LexicalOverlapProxyBackend().entails
    premise = "Hydrogel spacer placement protects tissue."
    assert entails("Hydrogel spacer reaches seven distant northern hospitals", premise) is False  # 2 of 7 words
    assert entails("Hydrogel spacer placement needs careful training", premise) is True  # 3 of 6 words
    assert entails("Hydrogel spacer placement often needs careful surgeon training", premise) is False  # 3 of 8 words
    assert entails("Hydrogel spacer placement does not protect tissue", premise) is False


def test_b3_laundering_needs_a_supporting_passage():
    sentence = "The spacer reduced rectal toxicity in the trial [1]."
    wrong, right, other = "Lunch was served at noon.", "The spacer reduced rectal toxicity in the trial.", "Parking is free."
    assert audit_citations(sentence, [chunk(1, wrong), chunk(2, right)]).citation_laundering_count == 1
    assert audit_citations(sentence, [chunk(1, wrong), chunk(2, other)]).citation_laundering_count == 0


def test_b4_refusal_with_a_claim_is_not_a_refusal():
    assert not is_abstention("I cannot answer this question. Hydrogel spacers protect rectal tissue.")
    assert not is_abstention("The documents are silent, so the treatment dose was 40 Gy.")


def test_b5_number_needs_half_of_its_statement():
    import dataclasses

    from rageval.metrics.numeric import extract_quantities
    q = extract_quantities("The clinic treated 45 patients.")[0]
    assert isinstance(q, NumericQuantity)
    def with_words(words):
        return dataclasses.replace(q, statement_words=frozenset(words), bound_entities=type(q.bound_entities)(), ambiguous_entity=False, anaphoric_unresolved=False)
    ten = with_words([f"w{i}" for i in range(10)])
    assert _wording_covers(ten, with_words([f"w{i}" for i in range(5)]))
    assert not _wording_covers(ten, with_words([f"w{i}" for i in range(4)]))


def test_b6_noise_sensitivity_counts_noise_only_claims():
    claim = "The spacer reduced rectal toxicity in the trial."
    case = EvalCase("q", "?", reference_answer=claim, gold_chunk_ids=["g"])
    both = audit_claim_diagnostics(claim, [chunk(1, claim, "g"), chunk(2, claim, "n")], case)
    noise = audit_claim_diagnostics(claim, [chunk(1, "Parking is free.", "g"), chunk(2, claim, "n")], case)
    assert (both.generator_noise_sensitivity_rate, noise.generator_noise_sensitivity_rate) == (0.0, 1.0)


def test_b7_sparse_pages_are_flagged(tmp_path):
    (tmp_path / "a.md").write_text("Only forty characters stand on this page", encoding="utf-8")
    (tmp_path / "b.md").write_text("A full page of normal text. " * 20, encoding="utf-8")
    assert audit_corpus(tmp_path).low_density_pages == 1


# --- Part C: official scoring -------------------------------------------------------------------

def case_of(stratum: str, i: int = 0, answers=("Paris",), cluster: str | None = None, **extra) -> EvalCase:
    un = stratum == "unanswerable"
    return EvalCase(f"{stratum}{i}", "?", qrels={} if un else {"d1": 1.0, "d2": 1.0},
                    metadata={"stratum": stratum, "cluster_id": cluster or f"{stratum}{i}", "answers": list(answers), **extra})


@pytest.mark.parametrize("pred, gold, printed, pct, ok", [
    ("14%", 0.144643, 0.14, True, True), ("14.46%", 0.144643, 0.14, True, True), ("0.1446", 0.144643, 0.14, True, True),
    ("14.46", 0.144643, 0.14, True, True), ("15%", 0.144643, 0.14, True, False), ("-14%", 0.144643, 0.14, True, False),
    ("$94", 94, 94, False, True), ("94 million", 94, 94, False, False), ("94 billion", 94, 94, False, False), ("50%", 0.5, 0.5, False, False), ("94.9", 94, 94, False, True), ("95", 94, 94, False, False), ("9400", 94, 94, False, False),
    ("1,234.5", 1234.5, 1234.5, False, True), ("94 or 95", 94, 94, False, False), ("", 94, 94, False, False),
    ("-35", -35, -35, False, True), ("35", -35, -35, False, False), ("-$35", -35, -35, False, True), ("$-35", -35, -35, False, True),
    ("1e6", 1, 1, False, False), ("\u221235", -35, -35, False, True), ("\u221235", 35, 35, False, False), ("94M", 94, 94, False, False),
    ("9,4", 94, 94, False, False), ("(35)", 35, 35, False, False), ("94 (in millions)", 94, 94, False, False), ("12,34", 1234, 1234, False, False),
    ("0", 0, 0, False, True), ("0.01", 0, 0, False, False), ("4 percent", 0.04, 0.04, True, True),
])
def test_c1_numbers(pred, gold, printed, pct, ok):
    assert numeric_correct(pred, gold, printed, pct) is ok


def test_c2_text_answers():
    assert token_f1("The Eiffel Tower!", "eiffel tower") == 1.0
    assert token_f1("Eiffel", "Eiffel Tower") == pytest.approx(2 / 3)
    assert token_f1("", "x") == 0.0
    c = case_of("multihop", answers=("Bombardier Inc.", "Bombardier"))
    got = score_case(c, Prediction("multihop0", "bombardier", True, ["d1", "x", "d2"], ["d1", "x"]))
    assert (got["score"], got["exact"]) == (1.0, 1.0)
    assert (got["recall_at_5"], got["evidence_precision"], got["evidence_recall"], got["evidence_f1"]) == (1.0, 0.5, 0.5, 0.5)
    yes = case_of("yesno", answers=("yes",))
    assert [score_case(yes, Prediction("yesno0", a, True))["score"] for a in ("Yes.", "yes, it does", "no")] == [1.0, 0.0, 0.0]


def test_c3_refusals_and_failures():
    un, an = case_of("unanswerable"), case_of("multihop")
    assert score_case(un, Prediction("u", "", False))["score"] == 1.0
    assert score_case(un, Prediction("u", "Paris", True))["score"] == 0.0
    assert score_case(un, Prediction("u", "", False, error="boom"))["score"] == 0.0  # a crash is not a refusal
    assert score_case(an, Prediction("m", "Paris", False))["score"] == 0.0
    assert score_case(an, Prediction("m", "Paris", True, error="boom"))["score"] == 0.0


def test_c4_every_question_exactly_once():
    cases = [case_of("multihop", i) for i in range(2)]
    ok = [Prediction(c.case_id, "Paris", True) for c in cases]
    assert len(score_system(cases, ok)) == 2
    for bad in (ok[:1], [*ok, ok[0]], [ok[0], Prediction("other", "x", True)]):
        with pytest.raises(ValueError, match="exactly once"):
            score_system(cases, bad)
    row = {"case_id": "a", "answer": "", "answerable": False, "retrieved": ["d"], "cited": [], "error": None}
    assert Prediction.from_dict(row).answerable is False
    for change in ({"answerable": "false"}, {"answer": None}, {"answer": "Yes"}, {"case_id": 1}, {"retrieved": "d"}, {"cited": [1]}, {"error": False}):
        with pytest.raises(ValueError, match="must be"):
            Prediction.from_dict({**row, **change})
    with pytest.raises(ValueError, match="not retrieved"):
        score_system(cases[:1], [Prediction("multihop0", "Paris", True, [], ["d1"])])
    with pytest.raises(ValueError, match="unknown passage"):
        score_system(cases[:1], [Prediction("multihop0", "Paris", True, ["d9"])], corpus={"d1"})


def test_c5_primary_is_a_macro_mean_and_order_free():
    cases = [case_of("multihop", i) for i in range(9)] + [case_of("unanswerable")]
    preds = [Prediction(c.case_id, "Paris", True) for c in cases]
    board = leaderboard(cases, {"b": preds, "a": [Prediction(c.case_id, "", False) for c in cases]}, n_boot=200, n_perm=999)
    assert [r["primary"] for r in board["systems"]] == [0.5, 0.5]  # not 0.9 and 0.1
    shuffled = random.Random(0).sample(preds, len(preds))
    assert leaderboard(cases, {"b": shuffled}, n_boot=200, n_perm=99)["systems"][0] == next(r for r in board["systems"] if r["system"] == "b")


def test_c6_false_alarms_and_power():
    import numpy as np
    strata = ("multihop", "yesno", "numeric", "unanswerable")
    plain = [case_of(s, i) for s in strata for i in range(40)]
    related = [case_of(s, i, cluster=f"{s}{i // 5}") for s in strata for i in range(40)]
    rng = np.random.default_rng(3)
    for cases, group in ((plain, 1), (related, 5)):
        an = Analysis(cases, n_boot=1000, n_perm=999)
        alarms = covered = 0
        for _ in range(300):
            diff = np.repeat(rng.choice([-1.0, 0.0, 1.0], size=160 // group), group)
            lo, hi = an.ci(diff)
            alarms += an.p_value(diff) < 0.05
            covered += lo <= 0 <= hi
        assert alarms / 300 <= 0.09
        assert covered / 300 >= 0.88
        assert an.p_value(np.ones(160)) == 1 / 1000
    assert Analysis(plain, n_boot=10, n_perm=10).primary(np.arange(160.0)) == 79.5


# --- Part D: data -------------------------------------------------------------------------------

def synthetic_rows() -> dict:
    rng = random.Random(1)
    mus = []
    for i in range(700):
        paras = [{"title": f"T{i}-{j}", "paragraph_text": f"Entity e{i}x{j} relates to ans{i}q." if j == 1 else f"Entity e{i}x{j} text {rng.random()}", "is_supporting": j < 2} for j in range(6)]
        mus.append({"id": f"2hop__{i}_{100000 + i}", "question": f"Who {i}?", "answer": f"ans{i}q", "answer_aliases": [], "answerable": True, "paragraphs": paras})
    pub = [{"pubid": i, "question": f"Does {i}?", "context": {"contexts": [f"abstract {i}"]}, "final_decision": "yes"} for i in range(300)]
    fin = [{"id": f"f{i}", "question": f"Value {i}?", "company_name": f"Co{i // 12}", "company_symbol": f"S{i // 12}", "report_year": "2015", "page_number": str(i // 2),
            "pre_text": f"page {i // 2}", "table": "|a|", "post_text": "", "program_answer": "0.1446" if i % 10 else "705.25", "original_answer": "14%" if i % 10 else "704.25"} for i in range(900)]
    return {"musique": mus, "pubmedqa": pub, "finqa": fin}


@pytest.fixture(scope="module")
def built():
    return build.build_cases(synthetic_rows())


def test_d1_sizes_and_isolation(built):
    cases, corpus, stats = built
    assert len(cases) == len({c.case_id for c in cases}) == 960
    count = lambda split, s: sum(c.metadata["split"] == split and c.metadata["stratum"] == s for c in cases)  # noqa: E731
    assert [count("test", s) for s in build.STRATA] == [250, 200, 200, 150]
    assert [count("dev", s) for s in build.STRATA] == [50, 40, 40, 30]
    splits: dict[str, set[str]] = {}
    for c in cases:
        splits.setdefault(c.metadata["cluster_id"], set()).add(c.metadata["split"])
    assert all(len(s) == 1 for s in splits.values())
    assert stats["corpus_docs"] == len(corpus)
    assert stats["largest_cluster"] <= build.MAX_PER_COMPANY


def test_d1_last_candidate_can_fill_the_quota():
    rows = synthetic_rows()
    for part in rows.values():
        del part[2:]
    rows["musique"][1]["paragraphs"][0] = rows["musique"][0]["paragraphs"][0]
    assert len(build.build_cases(rows, {"multihop": {"musique": {"test": 2}}})[0]) == 2
    with pytest.raises(ValueError, match="only 2 of 3"):
        build.build_cases(rows, {"multihop": {"musique": {"test": 3}}})


def test_d2_gold_is_present_and_withheld_evidence_is_absent(built):
    cases, corpus, _ = built
    text = "\n".join(corpus.values())
    for c in cases:
        if c.metadata["stratum"] == "unanswerable":
            assert not c.qrels and "gold_value" not in c.metadata
            if c.metadata["source"] == "musique":
                assert f"ans{c.metadata['source_id'].split('_')[2]}q" not in text
            else:
                assert f"(S{int(c.metadata['source_id'][1:]) // 12})" not in text
        else:
            assert c.qrels and set(c.qrels) <= set(corpus)
    assert not any(c.metadata["source_id"].endswith("0") for c in cases if c.metadata["stratum"] == "numeric")  # answers that disagree


def test_d3_build_is_frozen(built, tmp_path):
    cases, corpus, stats = built
    again = build.build_cases(synthetic_rows())
    first = build.write_build(cases, corpus, stats, tmp_path / "a", tmp_path / "m")
    assert build.write_build(*again, tmp_path / "b", tmp_path / "m")["sha256"] == first["sha256"]
    with pytest.raises(ValueError, match="differs"):
        build.write_build(cases[:-1], corpus, stats, tmp_path / "a", tmp_path / "m")
    loaded, texts = build.load_frozen(tmp_path / "a", tmp_path / "m", "test")  # the failed rebuild replaced nothing
    assert len(loaded) == 800 and texts == corpus
    (tmp_path / "b/corpus.jsonl").write_text('{"doc_id": "x", "text": "y"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        build.load_frozen(tmp_path / "b", tmp_path / "m", "test")
    public = (tmp_path / "m/manifest.json").read_text(encoding="utf-8")
    assert "abstract" not in public


def test_d5_nothing_a_system_reads_reveals_the_gold(built, tmp_path):
    cases, corpus, stats = built
    manifest = build.write_build(cases, corpus, stats, tmp_path / "d", tmp_path / "m")
    rows = [json.loads(x) for x in (tmp_path / "d/questions_test.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 800 and all(set(r) == {"case_id", "question"} for r in rows)
    assert all(re.fullmatch(r"v1-[0-9a-f]{16}", c.case_id) for c in cases)
    assert [r["case_id"] for r in rows] == sorted(r["case_id"] for r in rows) == manifest["case_ids"]["test"]
    assert set(manifest) == {"version", "seed", "sources", "stats", "sha256", "counts", "case_ids"}


def test_e3_speed_tables(tmp_path):
    corpus = {f"d{i:03}": f"passage number {i} about topic{i}" for i in range(40)}
    cases = [EvalCase(f"q{i}", f"topic{i}?") for i in range(150)]
    found = speed.measure_retrieval(cases, corpus, ("bm25",))
    assert [r["documents"] for r in found] == [10, 20, 40]
    seen = []
    made = speed.measure_generation(cases, corpus, lambda p: seen.append(p) or "{}")
    assert [(r["parallel_requests"], r["answers"]) for r in made] == [(1, 48), (4, 48), (16, 48)]
    assert len(set(seen)) == len(seen) == 145  # no prompt twice, so no cached answers
    levels = [{x.split("\n", 1)[1] for x in seen if x.startswith(f"Speed test {w:02}.")} for w in (1, 4, 16)]
    assert levels[0] == levels[1] == levels[2] and len(levels[0]) == 48  # but the same work
    (tmp_path / "x.json").write_text(json.dumps({"hardware": "h", "server": "s", "rows": made}), encoding="utf-8")
    assert "answers_per_minute" in speed.render(tmp_path)


@pytest.mark.parametrize("text, want", [("14%", (0.14, 0.01, True)), ("-4.4%", (-0.044, 0.001, True)), ("$ 1,234.5", (1234.5, 0.1, False)), ("yes", None), (None, None)])
def test_d4_printed_values(text, want):
    got = build.printed_value(text)
    assert got is None if want is None else got == (pytest.approx(want[0]), pytest.approx(want[1]), want[2])


# --- Part E: baselines --------------------------------------------------------------------------

def test_e1_bm25_oracle_and_run(tmp_path):
    corpus = {f"d{i}": f"filler words number {i}" for i in range(20)} | {"gold": "word " * 300 + "zirconium lattice constant"}
    index = baselines.Index(corpus)
    case = EvalCase("q1", "What is the zirconium lattice constant?", qrels={"gold": 1.0}, metadata={"stratum": "multihop", "cluster_id": "q1", "answers": ["5"]})
    assert index.search("bm25", case)[0] == "gold"
    assert index.search("oracle", case)[0] == "gold" and index.search("closed_book", case) == []
    prompts = []
    for retriever in ("bm25", "closed_book"):
        baselines.answer_case(EvalCase("q2", "xylophone?"), index, retriever, lambda p: prompts.append(p) or "{}")
    assert "using only the numbered passages" in prompts[0] and "own knowledge" in prompts[-1]
    calls = []
    def generate(prompt):
        calls.append(prompt)
        return json.dumps({"reasoning": "", "answerable": True, "answer": "5", "citations": [1, 9, 1]})
    for _ in range(2):
        path = baselines.run_system("bm25__x", [case], index, "bm25", generate, tmp_path, {})
    assert len(calls) == 1  # the second run resumes
    with pytest.raises(ValueError, match="another configuration"):
        baselines.run_system("bm25__x", [case], index, "bm25", generate, tmp_path, {"generator": "other"})
    row = Prediction.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert row.cited == ["gold"] and score_case(case, row)["score"] == 1.0
    assert "zirconium" not in path.read_text(encoding="utf-8")


def test_e2_bad_output_is_an_error_and_server_trouble_stops():
    case, index = EvalCase("q", "?"), baselines.Index({"d": "text"})
    assert baselines.answer_case(case, index, "closed_book", lambda p: "nonsense")["error"]
    assert baselines.answer_case(case, index, "closed_book", lambda p: '{"answerable": "yes", "answer": "a", "citations": []}')["error"]
    for broken in ('{"answerable": true, "answer": null, "citations": []}', '{"answerable": true, "answer": "a", "citations": "1"}'):
        assert baselines.answer_case(case, index, "closed_book", lambda p, b=broken: b)["error"]
    refusal = baselines.answer_case(case, index, "closed_book", lambda p: '{"answerable": false, "answer": "N/A", "citations": []}')
    assert (refusal["answer"], refusal["error"]) == ("", None)
    def down(prompt):
        raise ConnectionRefusedError
    with pytest.raises(ConnectionRefusedError):
        baselines.answer_case(case, index, "closed_book", down)


# --- Part F: validation against human labels ----------------------------------------------------

def test_f1_label_mapping():
    rag = validate.ragtruth_items(
        [{"source_id": "1", "quality": "good", "labels": [{"text": "x"}], "response": "r", "split": "test"}, {"source_id": "1", "quality": "truncated", "labels": [], "response": "r", "split": "test"}],
        [{"source_id": "1", "source_info": {"question": "q", "passages": "p"}}])
    assert [(i["premise"], i["label"], i["split"]) for i in rag] == [("p", 1, "test")]
    claim = {"claim_string": "c", "evidence": ["[1] http://x\n\n passage"]}
    exp = validate.expertqa_items([{"question": "q", "answers": {"m": {"claims": [{**claim, "support": s} for s in ("Complete", "Partial", "Missing", None)]}}}])
    assert [i["label"] for i in exp] == [0, 1] and exp[0]["premise"] == "passage"
    evo = validate.evouna_items([{"question": "q", "golden_answer": "a/b", "improper": False, "answer_fid": "b", "judge_fid": True, "answer_gpt4": "z", "judge_gpt4": None}])
    assert [(i["label"], validate.f1_risk(i["premise"], i["claim"])) for i in evo] == [(0, 0.0)]


def test_f2_threshold_comes_from_dev_only():
    def items(split, flip):
        return [{"premise": "", "claim": str(v / 20), "label": int((v >= 10) != flip), "cluster": f"{split}{v}", "split": split} for v in range(20)]
    good = validate.evaluate(items("dev", False) + items("test", False), lambda p, c: float(c), n_boot=200)
    assert (good["balanced_accuracy"], good["auroc"], good["passes_gate"], good["n_test"]) == (1.0, 1.0, True, 20)
    flipped = validate.evaluate(items("dev", False) + items("test", True), lambda p, c: float(c), n_boot=200)
    assert (flipped["balanced_accuracy"], flipped["auroc"], flipped["passes_gate"]) == (0.0, 0.0, False)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


def test_e4_only_the_reference_gpu_counts(monkeypatch):
    allowed = {"NVIDIA L4": "L4", "Tesla L4": "L4", "NVIDIA A100-SXM4-80GB": "A100", "NVIDIA H100 80GB HBM3": "H100", "NVIDIA RTX PRO 6000 Blackwell Server Edition": "RTX PRO 6000"}
    assert {name: speed.gpu_type([name]) for name in allowed} == allowed
    for names in (["NVIDIA L40S"], ["Tesla T4"], [], ["NVIDIA L4"] * 2, None, "L4"):
        assert speed.gpu_type(names) is None
    monkeypatch.setattr(speed.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(speed, "_nvidia_smi", lambda _: ["Tesla T4"])
    with pytest.raises(SystemExit, match="Tesla T4"):
        speed.reference_gpu()


def load_gate():
    path = Path(__file__).resolve().parents[1] / "tools" / "release_check.py"
    spec = importlib.util.spec_from_file_location("release_check", path)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    return gate


def test_f1_publication_check_allows_only_the_doi_after_the_tag(monkeypatch, tmp_path):
    gate = load_gate()
    state = {"diff": "README.md\nCITATION.cff\n", "base": "tag", "record": f"github.com/o/r/tree/v{gate.VERSION}"}
    replies = {"fetch": "", "rev-parse": "head", "rev-list": "tag"}
    monkeypatch.setattr(gate, "git", lambda *a: state["base"] if a[0] == "merge-base" else state["diff"] if a[0] == "diff" else replies[a[0]])
    api = {"run": [{"conclusion": "success"}], "release": {"isDraft": False, "isPrerelease": False}, "repo": {"visibility": "PUBLIC", "nameWithOwner": "o/r"}}
    monkeypatch.setattr(gate, "gh", lambda *a: api[a[0]])
    monkeypatch.setattr(gate, "zenodo_record", lambda _: state["record"])
    monkeypatch.setattr(gate, "ROOT", tmp_path)

    def found(readme="10.5281/zenodo.12", cff="10.5281/zenodo.12", **change):
        (tmp_path / "README.md").write_text(readme, encoding="utf-8")
        (tmp_path / "CITATION.cff").write_text(cff, encoding="utf-8")
        before = dict(state)
        state.update(change)
        gate.problems.clear()
        gate.published()
        state.update(before)
        return len(gate.problems)

    assert found() == 0
    assert found(readme="none", cff="none") == found(cff="10.5281/zenodo.13") == 1
    assert found(diff="rageval/stats.py\n") == found(base="other") == found(record="another project") == 1


def test_d6_answers_to_unanswerable_questions_are_counted(built):
    held = [c.metadata["withheld"] for c in built[0] if c.metadata["stratum"] == "unanswerable"]
    assert all(h["answers"] for h in held) and any("gold_value" in h for h in held) and any("gold_value" not in h for h in held)
    text = EvalCase("u1", "?", metadata={"stratum": "unanswerable", "cluster_id": "u1", "withheld": {"answers": ["New York"]}})
    number = EvalCase("u2", "?", metadata={"stratum": "unanswerable", "cluster_id": "u2", "withheld": {"answers": ["94"], "gold_value": 94.0, "gold_printed": 94.0, "gold_is_percent": False}})
    clean = EvalCase("u3", "?", metadata={"stratum": "unanswerable", "cluster_id": "u3", "withheld": {"answers": ["Rome"]}})
    hit = score.gives_withheld_answer
    assert hit(text, Prediction("u1", "in New York City", True, ["d"], []))
    assert hit(number, Prediction("u2", "94", True, ["d"], []))
    for case, pred in ((text, Prediction("u1", "York", True, ["d"], [])), (text, Prediction("u1", "New York", True, [], [])), (text, Prediction("u1", "", False, ["d"], [])),
                       (text, Prediction("u1", "New York", True, ["d"], [], "bad")), (number, Prediction("u2", "95.5", True, ["d"], []))):
        assert not hit(case, pred)
    board = score.leaderboard([text, clean], {
        "a": [Prediction("u3", "", False, ["d"], []), Prediction("u1", "New York", True, ["d"], [])],
        "b": [Prediction("u1", "", False, ["d"], []), Prediction("u3", "Oslo", True, ["d"], [])],
    }, n_boot=50, n_perm=50)
    row = {r["system"]: r for r in board["systems"]}
    assert board["suspect_unanswerable"] == 1 and "u1" not in str(board)
    assert (row["a"]["primary"], row["a"]["primary_without_suspects"]) == (0.5, 1.0)
    assert (row["b"]["primary"], row["b"]["primary_without_suspects"]) == (0.5, 0.0)


def test_f2_optional_generator_is_required_once_started(monkeypatch, tmp_path):
    gate = load_gate()
    monkeypatch.setattr(gate, "BENCH", tmp_path)
    assert gate.generators() == ("qwen3-8b", "mistral-7b")
    (tmp_path / "results" / "bm25__qwen3-32b-awq").mkdir(parents=True)
    assert gate.generators() == ("qwen3-8b", "mistral-7b", "qwen3-32b-awq")
    monkeypatch.setattr(gate, "BENCH", tmp_path / "other")
    (tmp_path / "other" / "speed").mkdir(parents=True)
    (tmp_path / "other" / "speed" / "qwen3-32b-awq.json").write_text("{}", encoding="utf-8")
    assert gate.generators()[-1] == "qwen3-32b-awq"


def test_f3_evouna_null_answer_coerced_to_empty():
    items = validate.evouna_items([{"question": "q", "golden_answer": "paris/lyon", "improper": False, "judge_fid": False, "answer_fid": None}])
    assert items[0]["claim"] == "" and validate.f1_risk(items[0]["premise"], items[0]["claim"]) == 1.0


ASKED: list[str] = []


def ask_and_count(question, **_):
    ASKED.append(question)
    return RAGResponse("yes", [chunk(1)])


def corpus_run(tmp_path, corpus, **kw):
    ask = GenericCallableAdapter("p", query_fn=ask_and_count)
    return BenchmarkRunner(output_root=tmp_path / "runs").run([ask], [EvalCase("q1", "x?", reference_answer="yes")], corpus_dir=corpus, run_id="r", **{"ingest_corpus": False, **kw})


def change(corpus: Path, how: str) -> None:
    if how == "edit":
        (corpus / "a.md").write_text("", encoding="utf-8")
    elif how == "add":
        (corpus / "b.txt").write_text("another page " * 20, encoding="utf-8")
    elif how == "remove":
        (corpus / "a.md").unlink()
    elif how == "move":
        (corpus / "sub").mkdir()
        (corpus / "a.md").rename(corpus / "sub" / "a.md")


@pytest.mark.parametrize("how", ["edit", "add", "remove", "move", "no folder"])
def test_g1_resume_stops_when_the_corpus_changed(tmp_path, how):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    ASKED.clear()
    (corpus / "a.md").write_text("a healthy page of text " * 20, encoding="utf-8")
    corpus_run(tmp_path, corpus)
    (corpus / ".DS_Store").write_bytes(b"x")  # files that the audit does not read do not matter
    assert not corpus_run(tmp_path, corpus, resume=True).manifest["mixed_provenance"] and len(ASKED) == 1
    change(corpus, how)
    now = None if how == "no folder" else corpus
    with pytest.raises(ValueError, match="corpus_sha256"):
        corpus_run(tmp_path, now, resume=True)
    forced = corpus_run(tmp_path, now, resume=True, force_resume=True).manifest
    assert forced["mixed_provenance"] and "corpus_sha256" in forced["mixed_keys"]


def test_g1_runs_from_before_1_0_1_resume_as_unverified(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    ASKED.clear()
    (corpus / "a.md").write_text("a healthy page of text " * 20, encoding="utf-8")
    corpus_run(tmp_path, corpus)
    path = tmp_path / "runs" / "r" / "run_manifest.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    del old["corpus_sha256"]
    path.write_text(json.dumps(old), encoding="utf-8")
    manifest = corpus_run(tmp_path, corpus, resume=True).manifest
    assert "corpus_sha256" in manifest["provenance_unverified_keys"] and not manifest["mixed_provenance"] and len(ASKED) == 1


@pytest.mark.parametrize("version", ["1.0.1", "older"])
def test_g1_an_interrupted_run_is_checked_too(tmp_path, monkeypatch, version):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    ASKED.clear()
    (corpus / "a.md").write_text("a healthy page of text " * 20, encoding="utf-8")
    ask, score_response = GenericCallableAdapter("p", query_fn=ask_and_count), BenchmarkRunner._score_response
    cases = [EvalCase(f"q{i}", f"x{i}?", reference_answer="yes") for i in range(2)]

    def run(**kw):
        return BenchmarkRunner(output_root=tmp_path / "runs").run([ask], cases, corpus_dir=corpus, run_id="r", ingest_corpus=False, **kw)

    def broken(self, **kw):
        if kw["case"].case_id == "q1":
            raise RuntimeError("a metric failed")
        return score_response(self, **kw)

    monkeypatch.setattr(BenchmarkRunner, "_score_response", broken)
    with pytest.raises(RuntimeError, match="a metric failed"):
        run()
    monkeypatch.undo()
    if version == "older":
        (tmp_path / "runs/r/run_manifest.json").unlink()
        manifest = run(resume=True).manifest
        assert "corpus_sha256" in manifest["provenance_unverified_keys"] and ASKED == ["x0?", "x1?", "x1?"]
        return
    change(corpus, "edit")
    with pytest.raises(ValueError, match="corpus_sha256"):
        run(resume=True)
    monkeypatch.setattr(BenchmarkRunner, "_score_response", broken)
    with pytest.raises(RuntimeError, match="a metric failed"):
        run(resume=True, force_resume=True)
    on_disk = json.loads((tmp_path / "runs/r/run_manifest.json").read_text(encoding="utf-8"))
    assert on_disk["mixed_provenance"] and on_disk["mixed_keys"] == ["corpus_sha256"] and len(on_disk["manifest_history"]) == 1
    (corpus / "a.md").write_text("a healthy page of text " * 20, encoding="utf-8")  # back to the first corpus
    with pytest.raises(ValueError, match="corpus_sha256"):
        run(resume=True)


@pytest.mark.parametrize("first", [False, True])
def test_h1_resume_stops_when_the_ingestion_mode_changed(tmp_path, monkeypatch, first):
    corpus, ingested = tmp_path / "corpus", []
    corpus.mkdir()
    ASKED.clear()
    (corpus / "a.md").write_text("a healthy page of text " * 20, encoding="utf-8")
    monkeypatch.setattr(GenericCallableAdapter, "ingest", lambda self, folder: ingested.append(folder))
    corpus_run(tmp_path, corpus, ingest_corpus=first)
    assert not corpus_run(tmp_path, corpus, ingest_corpus=first).manifest["mixed_provenance"] and len(ASKED) == 1
    before = len(ingested)
    with pytest.raises(ValueError, match="corpus_ingest"):
        corpus_run(tmp_path, corpus, ingest_corpus=not first)
    assert len(ingested) == before  # refused before the adapter touches its index
    path = tmp_path / "runs" / "r" / "run_manifest.json"

    def stop(self, folder):
        raise RuntimeError("stopped")

    if not first:  # an interrupted forced resume keeps the mark
        monkeypatch.setattr(GenericCallableAdapter, "ingest", stop)
        with pytest.raises(RuntimeError, match="stopped"):
            corpus_run(tmp_path, corpus, ingest_corpus=True, force_resume=True)
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert on_disk["mixed_keys"] == ["corpus_ingest"] and on_disk["corpus_ingest"] == "run"
        monkeypatch.setattr(GenericCallableAdapter, "ingest", lambda self, folder: None)
    forced = corpus_run(tmp_path, corpus, ingest_corpus=not first, force_resume=True).manifest
    assert forced["mixed_provenance"] and forced["mixed_keys"] == ["corpus_ingest"]


def test_h1_old_manifests_and_runs_without_a_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text("a healthy page of text " * 20, encoding="utf-8")
    corpus_run(tmp_path, corpus)
    path = tmp_path / "runs" / "r" / "run_manifest.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    del old["corpus_ingest"]
    path.write_text(json.dumps(old), encoding="utf-8")
    manifest = corpus_run(tmp_path, corpus, ingest_corpus=True).manifest
    assert manifest["provenance_unverified_keys"] == ["corpus_ingest"] and not manifest["mixed_provenance"]
    for mode in (False, True):  # without a corpus nothing is ingested, so the mode does not matter
        assert corpus_run(tmp_path / "none", None, ingest_corpus=mode).manifest["corpus_ingest"] is None


@pytest.mark.parametrize("change_now", ["corpus_sha256", "corpus_ingest"])
def test_h1_an_interrupted_resume_of_an_old_run_is_checked_too(tmp_path, monkeypatch, change_now):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text("a healthy page of text " * 20, encoding="utf-8")
    corpus_run(tmp_path, corpus)
    path = tmp_path / "runs" / "r" / "run_manifest.json"
    old = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if k not in ("corpus_sha256", "corpus_ingest")}
    path.write_text(json.dumps(old), encoding="utf-8")

    def stop(self, folder):
        raise RuntimeError("stopped")

    monkeypatch.setattr(GenericCallableAdapter, "ingest", stop)
    with pytest.raises(RuntimeError, match="stopped"):
        corpus_run(tmp_path, corpus, ingest_corpus=True)
    monkeypatch.undo()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["provenance_unverified_keys"] == ["corpus_ingest", "corpus_sha256"] and not on_disk["mixed_provenance"]
    if change_now == "corpus_sha256":
        change(corpus, "edit")
    with pytest.raises(ValueError, match=change_now):
        corpus_run(tmp_path, corpus, ingest_corpus=change_now == "corpus_sha256")


@pytest.mark.parametrize("flags, want", [([], True), (["--skip-ingest"], False)])
def test_h1_skip_ingest_reaches_the_runner(tmp_path, monkeypatch, flags, want):
    seen = {}

    def stop(self, **kw):
        seen.update(kw)
        raise RuntimeError("stopped")

    monkeypatch.setattr(BenchmarkRunner, "run", stop)
    data, config, corpus = tmp_path / "data.jsonl", tmp_path / "config.yaml", tmp_path / "corpus"
    corpus.mkdir()
    data.write_text(json.dumps({"case_id": "q", "question": "x?", "reference_answer": "yes"}), encoding="utf-8")
    config.write_text(json.dumps({"pipelines": [{"name": "p", "adapter": "mock"}]}), encoding="utf-8")
    paths = ["--config", str(config), "--dataset", str(data), "--corpus", str(corpus), "--output-dir", str(tmp_path / "runs")]
    with pytest.raises(RuntimeError, match="stopped"):
        cli_main(["run", *paths, "--allow-mock", "--no-strict-hash", *flags])
    assert seen["ingest_corpus"] is want


def test_g1_output_inside_the_corpus_is_refused(tmp_path):
    for corpus in (tmp_path, tmp_path / "runs", tmp_path / "runs" / "r"):
        with pytest.raises(ValueError, match="inside the corpus folder"):
            corpus_run(tmp_path, corpus)
        assert not (tmp_path / "runs").exists()


def test_g1_a_refused_resume_writes_no_manifest(tmp_path):
    def run(adapter, **kw):
        return BenchmarkRunner(output_root=tmp_path, **kw).run([adapter], [EvalCase("q1", "x?", reference_answer="yes")], run_id="r")

    mock = MockRAGAdapter("p")
    run(mock, allow_mock=True)
    path = tmp_path / "r" / "run_manifest.json"
    path.unlink()  # as after an interruption before 1.0.1
    with pytest.raises(ValueError, match="mock"):
        run(GenericCallableAdapter("p", query_fn=ask_and_count))
    assert not path.exists()
    assert run(mock, allow_mock=True).contains_mock


def test_g2_only_old_speed_rows_get_the_old_warning(tmp_path):
    data = {"hardware": "h", "server": "s", "rows": [{"retriever": "bm25", "documents": 1}]}
    for extra, warned in (({}, True), ({"sampling": "id_hash"}, False)):
        (tmp_path / "retrieval.json").write_text(json.dumps({**data, **extra}), encoding="utf-8")
        text = speed.render(tmp_path)
        assert ("no PubMedQA abstract" in text) is warned and "Exploratory" in text and "setup_s" in text


def test_g2_speed_samples_hold_every_source(monkeypatch):
    corpus = {f"{s}-{i:04}": "text" for s, n in (("finqa", 200), ("musique", 700), ("pubmedqa", 100)) for i in range(n)}
    samples = []
    monkeypatch.setattr(speed, "Index", lambda sub: samples.append(sub) or type("I", (), {"bm25": lambda self, q: []})())
    speed.measure_retrieval([EvalCase("q", "x?")], corpus, ("bm25",))
    assert [len(s) for s in samples] == [250, 500, 1000] and set(samples[0]) < set(samples[1])
    for sample in samples:
        assert abs(sum(d.startswith("pubmedqa") for d in sample) / len(sample) - 0.1) < 0.05


def test_g3_default_nli_model_is_pinned():
    pinned, other = NLIEntailmentBackend(), NLIEntailmentBackend("another/model")
    assert re.fullmatch(r"[0-9a-f]{40}", pinned.config()["revision"]) and other.config()["revision"] is None


def test_g4_published_claims():
    root = Path(__file__).resolve().parents[1]
    if not (root / "docs").exists():
        pytest.skip("the planted-bug copy has no docs")
    text = (root / "docs/BENCHMARK_V1.md").read_text(encoding="utf-8")
    assert "0.25 is the floor" not in text and "lower bounds" not in text and "What can be reproduced" in text
    assert "Exploratory" in (root / "benchmark/v1/SPEED.md").read_text(encoding="utf-8")
    assert "not corrected" in (root / "benchmark/v1/LEADERBOARD.md").read_text(encoding="utf-8")

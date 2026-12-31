<div align="center">

# rag-pipeline-benchmark ⚖️🔬

**Standalone, Adapter-Decoupled, Offline Local-GPU-First RAG Evaluation & A/B Auditing Harness**  
*Evaluate, diagnose, and statistically compare any Retrieval-Augmented Generation pipeline with deterministic verifiers, pluggable entailment backends, corpus ingestion audits, and paired statistical tests*

[![CI](https://github.com/callmesobhan/rag-pipeline-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/callmesobhan/rag-pipeline-benchmark/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25817148.svg)](https://doi.org/10.5281/zenodo.25817148)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-10b981)](#hardware-tier-system-offline-local-gpu-first)

</div>

---

## ✨ What `rag-pipeline-benchmark` Is (and Honest Scope)

**`rag-pipeline-benchmark`** (import name `rageval`) is a **standalone, repo-independent** evaluation harness designed to benchmark and A/B-compare RAG pipelines without coupling evaluation libraries into your target RAG repositories.

It combines:
- **Deterministic IR & Quantitative Verification**: deduplicated target-level `Recall@k`, `MRR@5`, `nDCG@5` (guaranteed `0 ≤ nDCG ≤ 1`, with page-level `gold_pages` and graded `qrels`), entity-bound numeric/unit/range verification, and structured `gold_facts` recall/precision/critical-error scoring.
- **Per-Sentence Citation Auditing**: pluggable `EntailmentBackend` (`lexical_overlap_proxy` by default, optional local `NLIEntailmentBackend`, or `JudgeEntailmentBackend`), ALCE necessity-based citation precision, citation laundering detection, and author-year / bracketed / trailing citation parsing.
- **Independent Corpus Ingestion Auditing**: audits raw PDFs/Markdown/text independently of the RAG pipeline's self-report and computes per-question `effective_recall`.
- **Statistical A/B Engine**: paired bootstrap 95% CIs, exact/Monte-Carlo paired permutation tests, Holm–Bonferroni multiple-comparison adjustment, paired Cohen's $d_z$, tie-corrected Wilcoxon signed-rank tests, low-power (`min_attainable_p >= 0.05`) warnings, and PPI++ single/paired-difference estimators.
- **Reproducible Provenance**: strict SHA-256 dataset verification, `run_manifest.json` resume validation that includes the content of the `--corpus` folder, isolation of failed pipeline queries (`status="error"`; an error inside a metric stops the run, and finished cases are kept for the resume), and mandatory `--allow-mock` + `MOCK — NOT A MEASUREMENT` watermarks whenever mock components are used.

---

## 🏁 RAG Pipeline Benchmark v1

800 test questions over one shared corpus, in four groups: multi-hop, yes/no research questions, calculations, and questions with no answer in the corpus. The primary score uses exact rules only, with no AI judge.

- [What it measures, how to submit, and its limits](docs/BENCHMARK_V1.md)
- [Data card](docs/DATA_CARD_V1.md)
- [Leaderboard with the reference systems](benchmark/v1/LEADERBOARD.md)
- [Automatic checks compared with human labels](benchmark/v1/VALIDATION.md)
- [Speed and memory](benchmark/v1/SPEED.md)

```bash
pip install -e ".[bench,dev]"
python -m rageval.bench build     # rebuild the data and check them against the frozen hashes
python -m rageval.bench score     # recompute the leaderboard from the archived predictions
python tools/release_check.py     # check the whole release
```

Status: public release (`v1.0.2`, DOI: [10.5281/zenodo.25817148](https://doi.org/10.5281/zenodo.25817148)), not peer reviewed. `v1.0.1` and `v1.0.2` correct the documentation and the evaluation tool. The questions, answers and scores are the same as in `v1.0.0`. The rest of this README describes the general evaluation tool, whose heuristic and judge metrics stay experimental and do not enter the benchmark score.

---

## 🏗️ Evaluation Architecture

```mermaid
flowchart TD
    C["📂 Raw Corpus (PDF, MD, TXT)"] --> E["Layer E: Independent Corpus Audit<br/>(Empty/Scanned, Garbled cid, Low-Density)"]
    D["🔒 Frozen JSONL Dataset + Required SHA-256"] --> R["Unified Benchmark Runner<br/>(run_manifest.json + Safe Resume + Crash Isolation)"]
    E --> R

    R --> A1["RAG Pipeline A<br/>(Generic / HTTP / Optional Contrib)"]
    R --> A2["RAG Pipeline B<br/>(Generic / HTTP / Optional Contrib)"]

    A1 --> M["6-Layer Evaluation Engine"]
    A2 --> M

    subgraph M["Evaluation Layers"]
        LA["Layer A: Deterministic IR + Holistic Judge<br/>(Deduplicated nDCG<=1, Recall@k, MRR, Holistic Judge)"]
        LB["Layer B: Cross-Family Judge Harness<br/>(Anti-Self-Preference, Dual Consensus, Swap-Order Bias)"]
        LC["Layer C: Entity-Bound Numeric & Gold-Fact Verifier<br/>(Ranges, Clinical Stats, SI/Clinical Units, gold_facts)"]
        LD["Layer D: Per-Sentence Citation Auditor<br/>(Pluggable EntailmentBackend, ALCE Necessity Precision)"]
        LE["Layer E: Per-Question Effective Recall<br/>(Independent Audit vs Adapter Self-Report)"]
        LF["Layer F: Proxy Claim Diagnostics, Robustness & Style<br/>(Abstention, Counterfactual Stance, Counter-Evidence, Style)"]
    end

    M --> S["Statistical A/B Engine<br/>(Paired Bootstrap CI, Permutation, Holm-Bonferroni, d_z, PPI++)"]
    S --> OUT["📈 report.md | report.html | report.json | run_manifest.json"]
```

---

## 🔬 Layer Breakdown & Explicit Backend Disclosure

| Layer | Core Modules | Key Metrics | Backend Type |
| :--- | :--- | :--- | :--- |
| **Layer A — IR & Holistic Judge** | `metrics/ir.py`, `metrics/ragas_bridge.py` | `Recall@1/3/5`, `MRR@5`, `nDCG@5`, `holistic_faithfulness`, `holistic_answer_relevancy`, `holistic_context_precision/recall`, `holistic_answer_correctness` | IR: **Deterministic Exact** (`qrels`, `gold_pages`). Judge metrics: **Holistic LLM Judge** (does *not* call external `ragas` package). |
| **Layer B — Cross-Family Judge** | `judges/base.py`, `judges/openai_compat.py`, `judges/consensus.py` | `judge_parse_success_rate`, `cohens_kappa`, `spearman_rho`, `position_consistency_rate` | Local Ollama/vLLM constrained JSON decoding, anti-self-preference warnings (including `unknown` generator), no silent single-judge fallback in dual-judge means. |
| **Layer C — Entity-Bound Numerics & `gold_facts`** | `metrics/numeric.py` | `gold_fact_recall`, `gold_fact_precision`, `critical_numeric_error_rate`, `numeric_fidelity_rate`, `hard_numeric_contradiction_count` | **Deterministic Exact**: entity-bound matching, ranges (`45–50 Gy`), clinical stats (`patients`, `p`, `HR/OR/RR`), dose-per-fraction vs. total dose separation. |
| **Layer D — Per-Sentence Citation Auditor** | `metrics/citations.py`, `metrics/entailment.py` | `citation_validity_rate`, `citation_recall`, `citation_precision` (ALCE necessity), `citation_f1`, `citation_laundering_count`, `uncited_factual_claim_rate` | Pluggable `EntailmentBackend`: defaults to `lexical_overlap_proxy` (with negation-polarity guard); supports local `NLIEntailmentBackend` or `JudgeEntailmentBackend`. |
| **Layer E — Independent Corpus Audit** | `metrics/ingestion.py` | `ingestion_coverage_pct`, per-question `effective_recall` | **Deterministic**: runs independently of adapter self-reports and flags coverage disagreements. |
| **Layer F — Proxy Diagnostics & Robustness** | `metrics/ragchecker.py`, `metrics/rgb.py`, `metrics/adversarial.py` | `lexical_claim_recall`, `lexical_hallucination_rate`, `negative_rejection_score`, `counterfactual_robustness_score`, `counter_evidence_f1`, `style_compliance_score` | **Lexical/Stance Proxies**: per-sentence abstention & counterfactual stance checks, trap-disqualifying counter-evidence scoring, configurable style bounds. |

---

## 🖥️ Hardware Tier System (Offline Local-GPU-First)

Run `rageval hardware` to inspect your local GPU/Apple Silicon/CPU and recommended offline tier:

| Tier ID | Target Local Hardware | Judge Runtime | Example Local Judge(s) | Context (`num_ctx`) |
| :--- | :--- | :--- | :--- | :---: |
| **`tier_0_cpu_deterministic`** | Any CPU (`0 GB VRAM`) | 100% deterministic offline | None (deterministic & lexical-proxy layers only) | — |
| **`tier_1_local_8gb`** | `8–15 GB VRAM` / `16 GB` Apple Silicon | Local Ollama Q4_K_M (`KV=q4_0`) | `qwen2.5:14b` (`gemma3:12b`, `mistral-nemo:12b`) | `4096` |
| **`tier_2_local_16gb_24gb`** | `16–32 GB VRAM` / `32–48 GB` Apple Silicon | Local Ollama / vLLM AWQ | `qwen3:32b` (`gemma3:27b`, etc.) | `8192` |
| **`tier_3_local_48gb_plus`** | `48+ GB VRAM` / `64+ GB` Apple Silicon | Local vLLM FP8 Dual-Judge | Dual cross-family consensus | `16384` |

*(Judge tags above are examples; configure exact local Ollama tags/digests or HF revisions in YAML or via `--judge-a` / `--judge-b`. Optional Colab/Kaggle notebooks are in [notebooks/](notebooks/).)*

---

## 🚀 Quickstart CLI

```bash
git clone https://github.com/callmesobhan/rag-pipeline-benchmark.git
cd rag-pipeline-benchmark
pip install -e ".[dev]"

# 1. Profile local hardware and recommended offline tier
rageval hardware

# 2. Audit a raw corpus for silent scanned/garbled PDF blind spots
rageval audit-corpus --corpus datasets/corpus

# 3. Run the demo config (uses mock adapters, so --allow-mock is required and reports are watermarked)
rageval run --config configs/compare.yaml --allow-mock --run-id demo_v1

# 4. Run a real pipeline config (no --allow-mock needed; exits with error if any mock component is present)
rageval run --config my_pipelines.yaml --tier tier_0_cpu_deterministic --run-id real_audit_v1

# 5. Re-run the same --run-id cleanly from scratch (archives old run to <run_id>.archived-<UTC>/)
rageval run --config my_pipelines.yaml --no-resume --overwrite --run-id real_audit_v1
```

---

## 🔌 Plug In Any RAG Pipeline in `<30` Lines

```python
from pathlib import Path
from rageval.adapters import GenericCallableAdapter
from rageval.datasets import load_dataset
from rageval.report import write_reports
from rageval.runner import BenchmarkRunner

def my_rag_query(question: str, *, style="standard", length="balanced", top_k=6, **kwargs):
    return {
        "answer": "Spinal cord Dmax is 45 Gy [1].",
        "retrieved_chunks": [
            {"rank": 1, "chunk_id": "c1", "source": "dosimetry.md", "page": 1, "text": "Spinal cord Dmax constraint is 45 Gy."}
        ],
        "model_info": {"generator": "llama3.3:8b"},
    }

adapter = GenericCallableAdapter(
    "my-custom-rag",
    query_fn=my_rag_query,
    model_info={"adapter": "callable", "generator": "llama3.3:8b"},
    pipeline_version="v1.0",  # bump whenever the underlying pipeline changes
)
cases, sha = load_dataset("datasets/starter_medical_physics_and_general.jsonl")
result = BenchmarkRunner(allow_mock=False).run(
    adapters=[adapter], cases=cases, corpus_dir=Path("datasets/corpus"), dataset_sha256=sha
)
write_reports(result, Path("runs") / result.run_id)
```

Optional external-repo adapters live under `rageval.adapters.contrib` (`PureRAGAdapter`, `EvidenceTraceAdapter`) and are never imported unless requested.

### Connecting an HTTP RAG Endpoint

`OpenAICompatRAGAdapter` expects your HTTP RAG endpoint to return its retrieved chunks alongside the generated answer. A plain OpenAI chat-completion response (returning only `choices[0].message.content`) is **not** enough for retrieval or citation metrics and will fail with `AdapterContractError` by default (`require_chunks=True`).

Expected JSON response schema (`retrieved_chunks` at top level, under `choices[0].message.retrieved_chunks`, or via `citations`):

```json
{
  "model": "my-rag-generator",
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "Total revenue was 4.2 billion USD in fiscal 2025 [1]."
      }
    }
  ],
  "retrieved_chunks": [
    {
      "rank": 1,
      "chunk_id": "k1",
      "source": "10k_2025.pdf",
      "page": 12,
      "text": "Total revenue was 4.2 billion USD in fiscal 2025, up 8% from 2024."
    }
  ]
}
```

- Returning `"retrieved_chunks": []` is treated as a valid zero-hit retrieval (`status="ok"`).
- Omitting the chunk field entirely raises `AdapterContractError` (`status="error"`); pass `require_chunks=False` only if you intentionally want answer-only evaluation with a `NO_RETRIEVED_CHUNKS_RETURNED` warning.
- Pass `pipeline_version="..."` on `GenericCallableAdapter` and `OpenAICompatRAGAdapter` whenever the underlying pipeline changes:
  - The callable fingerprint is a hash of the function's compiled code (including called names and nested functions), its raw source text when available, plus its closure values and captured functions, and is stable across processes.
  - Changes inside helpers reached **only** through globals or behind HTTP services still need `pipeline_version`.
  - A run upgraded from an older fingerprint is marked `PROVENANCE UNVERIFIED` when its callable could not be confirmed unchanged, or `PROVENANCE WEAK` when confirmed only by a legacy fingerprint that did not cover called names or closures.

### Resuming Runs

- **User scoring-setting changes** (entity/unit lexicons, entailment backend, judge, `reference_free`) require `--force-resume` and re-score reused records from their stored responses.
- **Evaluator upgrades** (`package_version`, `git_sha`, or `evaluator_source_sha256` changed or previously unknown) resume normally without `--force-resume`, automatically re-score reused `ok` records under the current evaluator without setting `mixed_provenance`, and print `EVALUATOR UPGRADED: re-scored <n> records` in the report header.
- Legacy fingerprint upgrades that match only a weaker historical fingerprint emit a sticky `PROVENANCE WEAK` header line (cleared only by `--overwrite`).

---

## 🚨 Breaking Changes

- **Version 1.0.2 notices a changed ingestion mode.** A resume stops if only one of the two runs used `--skip-ingest`, because the answers could come from different indexes. Resume with the same setting, use a new `--run-id`, or continue with `--force-resume`, which marks the run as mixed. Runs from before 1.0.2 resume with `corpus_ingest` listed as unverified.
- **Version 1.0.1 notices a changed corpus.** A resume stops if a `.pdf`, `.md` or `.txt` file in the `--corpus` folder was added, removed, moved or edited, or if the folder is given in only one of the two runs. `--force-resume` continues and marks the run as mixed. Runs from before 1.0.1 resume with `corpus_sha256` listed as unverified. An index that your pipeline keeps elsewhere is not covered: give it a version in `pipeline_version`. The run folder must be outside the corpus folder.
- **Version 1.0.1 writes `run_manifest.json` before the first question**, so the resume of an interrupted run is checked too. A run that an older version left without a manifest resumes as unverified.
- **Version 1.0.1 pins the revision of the default NLI model.** Older runs with `--entailment-backend nli` need `--force-resume` and are scored again.

- **Version 1.0.0 changes scores. Rescore both sides of any comparison:**
  - `citation_recall` counts an uncited factual sentence as 0, as ALCE does. `citation_f1` changes with it.
  - Judge scores outside 0 to 1, `NaN` and `true`/`false` are rejected and no longer clamped.
  - nDCG reaches 1.0 when one passage holds several gold targets.
  - File names in `qrels` ignore upper and lower case. Duplicate `case_id` values are an error.
  - Refusal detection uses new rules.
  - Holm correction covers every metric of every pipeline pair in a run. `metadata.cluster_id` groups related questions into one observation.
  - Reports show experimental metrics in a separate table.

- **`OpenAICompatRAGAdapter` requires the retrieved-chunks field by default (`require_chunks=True`)**: HTTP responses that omit `message.retrieved_chunks`, `retrieved_chunks`, and `citations` now raise `AdapterContractError` (recorded as `status="error"` by the runner) instead of silently scoring retrieval and citations on an empty chunk list. Pass `require_chunks=False` to opt out with a `NO_RETRIEVED_CHUNKS_RETURNED` warning.

---

## ⚠️ Honest Limitations, Proxy Disclosure & Known Open Issues

1. **No metric is marked `validated` yet**: In [rageval/metrics/registry.py](rageval/metrics/registry.py), exact arithmetic on gold labels (IR metrics, `citation_validity_rate`) is marked `deterministic_unvalidated`; all heuristic, lexical-proxy, extractor-dependent, and judge metrics are marked `experimental`. Status `validated` is reserved exclusively for metrics calibrated against a future human meta-evaluation set.
2. **Default entailment backend is a lexical proxy**: `LexicalOverlapProxyBackend` checks matched-span negation polarity within the aligned clause, entity- and study-group-bound numbers, clause-level direction, and token overlap; it is still a word-matching proxy and not a validated entailment model. Known limits:
   - Study-group words cover `spacer`, `hydrogel`, `balloon`, `treatment`, `intervention`, `experimental`, `control`, and `placebo`; other study designs stay unbound, so a swap there is still missed.
   - Direction words are a short list (`higher`, `lower`, `increased`, `reduced`, and similar); `"improved"` and `"worse"` are not covered.
   - Direction is read by word rules, so unusual sentences can be misread; an outcome named with different words in the source comes back as unverified (`None`).
   - A claim that says `"at least X"` is rejected if the source says only `"X"`.
   - Plug in `--entailment-backend nli` (local DeBERTa-v3 MNLI) or `--entailment-backend judge` when semantic paraphrase entailment is required.
3. **Numeric verification, statement wording & anaphora**: When an answer names a known entity (`configs/entity_lexicon.yaml`, overridable via `--entity-lexicon`), the source must name the same entity. A number without a known entity can now be supported by its wording (the source statement must share at least 3 content words and at least half of the answer statement's words, with compatible attribute and limit, and no other value for the same subject fitting the nearby words better). Every `unverified` entry (`numeric_unverified_count`) means **"the tool could not confirm this number"**, not that it is wrong, and carries a reason (`ambiguous_or_unresolved_anaphora`, `value_found_context_differs`, or `value_not_found`). **Numeric scores from before and after this change are not comparable** — rescore both sides of any comparison with the same version.
   - Anaphora is resolved within the same sentence and the directly preceding sentence only. Ambiguous or unresolved anaphoric values make a matching answer unverified, never contradicted. An explicit match for the same entity can still support a number. The value, the kind of number and the negation must match, the study groups must not conflict, and no other value for the same subject with the same negation may fit the nearby words better. The evaluator first checks the cited passages (or all retrieved passages if no citation can be used) together with any reference answer. If that gives no support, it checks again with all retrieved passages added.
   - The support rule ignores comparators when both sides name a known entity: an evidence value of "<4%" supports a claim of "=4%".
   - The contradiction rule ignores attributes: "Rectal V50 was 12%" contradicts "Rectal V70 was 4%".
   - Known numeric-support limits: one differing word can be missed ("lateral" against "vertical" displacement, if the rest of the sentence agrees); word order is ignored ("A exceeded B by 5 mm" also matches "B exceeded A by 5 mm"); paraphrases that share fewer than half of the words stay unverified; a wrong value that also occurs for the same organ elsewhere is reported as unverified, not as a contradiction; and the word rules are for English.
   - Sentences are split at a period followed by whitespace, except after a fixed abbreviation list (`al`, `fig`, `vs`, `e.g`, `i.e`, `p`, …); other abbreviations can still split a sentence.
   - Custom unit lexicons (`--unit-lexicon`, see [configs/unit_lexicon_finance.yaml](configs/unit_lexicon_finance.yaml)) extract currency/unit quantities with optional magnitude words (`4.2 billion USD`, `$4.2 billion`); a number followed by a magnitude word with **no** unit stays unextracted.
4. **Starter dataset (10 cases) & test-only corpus, not Benchmark v1**: `datasets/starter_medical_physics_and_general.jsonl` is a smoke/diagnostic suite, not a powered statistical benchmark, and the bundled `datasets/corpus/` texts are test material — **not clinical guidance**. The A/B report automatically flags underpowered comparisons using the Holm-adjusted floor (when a metric's best attainable p-value after Holm correction is `>= 0.05`; metrics with no differing pair are left out of the Holm family and reported as `NOT TESTED (no pair differs)`).
5. **Holistic judge metrics vs. RAGAS**: `metrics/ragas_bridge.py` issues single-prompt holistic rubric queries (`holistic_*`); it does not invoke the external `ragas` package.
6. **PPI++ validity & returned flags**: `ppi_calibrated_ci` and `ppi_paired_difference_ci` provide valid 95% CIs for the aggregate mean *only* when the human calibration set is an i.i.d. random sample from the evaluated distribution. The diagnostic flags `small_sample_warning`, `estimate_out_of_range`, and `ci_exceeds_bounds` are **returned fields** on `PPICalibratedEstimate`, not printed warnings.
7. **Known open issues (tracked for next release)**:
   - primary-metric pre-registration in YAML configs;
   - wiring PPI++ and position-bias auditing into the CLI and report (printing a warning line whenever `small_sample_warning`, `estimate_out_of_range`, or `ci_exceeds_bounds` is true);
   - inter-judge κ on native categorical verdicts instead of the 0.7 continuous threshold;
   - propagating `context_truncated` flags into records and reports;
   - passing a live judge into `rageval generate-dataset`;
   - shipping a multi-annotator human meta-evaluation set and written qualitative rubric;
   - Porting to a new domain needs both an entity lexicon (`--entity-lexicon`) and, for non-clinical quantities, a unit lexicon (`--unit-lexicon`). Run `rageval check-lexicon` first.
   - Number parsing covers the unit lexicon's aliases and magnitudes only; numbers it cannot parse make a gold fact unverifiable, not missed.

## 🧪 Verification

```bash
ruff check rageval tests tools
pytest -v
python tools/mutation_check.py
```

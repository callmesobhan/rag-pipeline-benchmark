<div align="center">

# RAG Pipeline Benchmark ⚖️🔬

**The Standalone, Offline Local-GPU-First, Academically Defensible RAG Benchmarking & A/B Auditing Suite**  
*Evaluate, diagnose, and statistically compare ANY Retrieval-Augmented Generation pipeline across 6 rigorous layers — zero lock-in, zero silent blind spots*

[![CI](https://github.com/callmesobhan/rag-pipeline-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/callmesobhan/rag-pipeline-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-10b981)](#hardware-tier-system-offline-local-gpu-first)
[![Academic Stack](https://img.shields.io/badge/Stack-RAGAS%20%7C%20ARES--PPI%20%7C%20RAGChecker%20%7C%20RGB%20%7C%20ALCE-8b5cf6)](docs/METHODOLOGY.md)

</div>

---

## ✨ Why `rag-pipeline-benchmark`?

Standard LLM-as-a-judge RAG evaluators (such as vanilla RAGAS) are fast to set up, but in scientific, clinical, legal, and engineering domains they suffer from **six well-documented blind spots**: small-judge variance & self-preference bias, semantic blindness to 1-digit or 10× unit errors, pool-level citation laundering, silent failure on scanned/garbled PDFs, confirmation bias against caveats, and lack of statistical significance testing.

**`rag-pipeline-benchmark`** is a **100% standalone, repo-independent** benchmarking harness that captures **all benefits of RAGAS** while unifying the strongest peer-reviewed innovations from **ARES (NAACL 2024)**, **RAGChecker (NeurIPS 2024)**, **RGB (AAAI 2024)**, and **ALCE (EMNLP 2023)** into one offline-first CLI and Python package:

- **🔌 Completely Adapter-Decoupled**: Never pollutes your RAG repo with evaluation dependencies. Register any Python callable or HTTP/OpenAI-compatible RAG endpoint in `<30` lines; optional repo-specific plugins live under `rageval.adapters.contrib`.
- **🖥️ Offline Local-GPU-First with Hardware Tiers**: Auto-detects your local NVIDIA CUDA GPU, Apple Silicon Metal unified memory, or CPU (`rageval hardware`) and selects the optimal tier from 0 GB CPU deterministic auditing up to 48+ GB dual-judge consensus. Colab & Kaggle notebooks are included strictly as **optional** remote GPU launchers.
- **📊 Publication-Grade Statistical Rigor**: Paired bootstrap 95% CIs, paired permutation & Wilcoxon signed-rank `p`-values, ARES Prediction-Powered Inference (PPI) human-calibrated CIs, dual-judge Cohen's $\kappa$ / Spearman $\rho$, and swap-order position-bias auditing.

---

## 🏗️ End-to-End 6-Layer Auditing Architecture

```mermaid
flowchart TD
    C["📂 Raw Corpus (PDF, MD, TXT)"] --> E["Layer E: Ingestion Coverage Gate<br/>(Scanned / Garbled cid / Low-Density Audit)"]
    D["🔒 Frozen JSONL Dataset + SHA-256"] --> R["Unified Benchmark Runner<br/>(JSONL Checkpoint & Resume)"]
    E -->|"ingestion_coverage_pct"| R

    R --> A1["RAG Pipeline A<br/>(Generic / HTTP / Optional Contrib)"]
    R --> A2["RAG Pipeline B<br/>(Generic / HTTP / Optional Contrib)"]

    A1 --> M["6-Layer Multi-Metric Evaluation Engine"]
    A2 --> M

    subgraph M["6-Layer Evaluation Suite"]
        LA["Layer A: Core RAGAS + IR<br/>(Recall@k, MRR, nDCG, Faithfulness, Relevancy)"]
        LB["Layer B: Cross-Family Large Judge<br/>(Anti-Self-Preference, Dual Consensus, Swap-Order Bias)"]
        LC["Layer C: Deterministic Numeric & Unit Verifier<br/>(SI/Clinical Normalization, 1-Digit & 10x Slip Guard)"]
        LD["Layer D: Per-Sentence Citation Auditor<br/>(ALCE Precision/Recall/F1, Laundering, Uncited Rate)"]
        LE["Layer E: Coverage-Adjusted Effective Recall<br/>(Cov% x Context Recall + Raster PDF Track)"]
        LF["Layer F: Adversarial & SOTA Diagnostics<br/>(RAGChecker Claims, RGB Abstention, Counter-Evidence, Style)"]
    end

    M --> S["Statistical A/B Engine<br/>(Paired Bootstrap 95% CI, Permutation, Wilcoxon, ARES PPI)"]
    S --> OUT["📈 report.md | report.html | report.json | records.jsonl"]
```

---

## 🔬 The 6 Evaluation Layers & Their Strengths

Every layer is engineered to catch a specific class of failure that the other layers cannot see alone.

| Layer | Core Modules | Key Metrics | Primary Strength |
| :--- | :--- | :--- | :--- |
| **Layer A — Core RAGAS + Deterministic IR** | `metrics/ir.py`, `metrics/ragas_bridge.py`, `datasets/` | `Recall@1/3/5`, `MRR@5`, `nDCG@5`, `Context Precision`, `Context Recall`, `Faithfulness`, `Answer Relevancy`, `Answer Correctness` | **Baseline Completeness & Reproducibility:** Combines exact IR ranking metrics with reference-based or reference-free RAGAS scoring on SHA-256 frozen multi-hop datasets so every pipeline is tested on identical questions. |
| **Layer B — Cross-Family Large Judge Harness** | `judges/base.py`, `judges/openai_compat.py`, `judges/consensus.py` | `judge_parse_success_rate`, `cohens_kappa`, `spearman_rho`, `position_consistency_rate`, `ANTI_SELF_PREFERENCE_WARNING` | **Eliminates Judge Bias & Silent Corruption:** Runs 14B–35B+ local Ollama/vLLM judges with constrained JSON decoding (`format: "json"` / `guided_json`), flags same-family self-preference bias (e.g., `medgemma` judged by `gemma3`), measures dual-judge agreement, and detects A/B swap-order position bias. |
| **Layer C — Deterministic Numeric & Unit Verifier** | `metrics/numeric.py` | `numeric_fidelity_rate`, `hard_numeric_contradiction_count` | **Zero Semantic Blindness to Quantitative Errors:** Extracts `(value, unit, entity)` tuples (`Gy`/`cGy`, `GBq`/`MBq`/`mCi`, `days`/`h`, `mg`/`g`/`mcg`, `mL/min`, `mm`/`cm`, `%`, `MeV`, `K`) and normalizes compatible units. Strictly fails a `46 Gy` vs `45 Gy` 1-digit slip or `450 cGy` vs `45 Gy` 10× slip even if LLM faithfulness scores `0.95`. |
| **Layer D — Per-Sentence Citation Attribution Auditor (ALCE)** | `metrics/citations.py` | `citation_validity_rate`, `targeted_entailment_rate` (ALCE Recall), `citation_precision`, `citation_f1`, `citation_laundering_count`, `uncited_factual_claim_rate` | **Catches Citation Laundering & Citation Spam:** Verifies that sentence *i* citing `[k]` is entailed specifically by chunk `k` (not merely by some uncited chunk elsewhere in the context pool), catches fabricated indices like `[99]`, and penalizes `[1][2][3]` citation spamming via ALCE Citation Precision. |
| **Layer E — Ingestion Coverage Gate & Effective Recall** | `metrics/ingestion.py` | `ingestion_coverage_pct`, `effective_recall` (`Cov% × Recall`), `empty_or_scanned_pages`, `garbled_encoding_pages` | **Exposes Silent PDF Ingestion Blind Spots:** Audits the raw corpus *before* RAGAS runs for image-only scanned PDFs, `(cid:...)` font garbling, and low-density figure/table pages. Multiplies Context Recall by coverage so a pipeline that silently drops 30% of scanned pages cannot claim 100% recall. |
| **Layer F — Adversarial Counter-Evidence, RAGChecker, RGB & Style** | `metrics/adversarial.py`, `metrics/ragchecker.py`, `metrics/rgb.py` | `counter_evidence_f1`, `false_positive_elimination_rate`, `retriever_claim_recall`, `generator_self_knowledge_rate`, `generator_hallucination_rate`, `negative_rejection_score`, `style_compliance_score` | **Deep Root-Cause Diagnostics & Robustness:** Isolates retriever vs. generator errors (RAGChecker), rewards abstaining on unanswerable queries & resisting counterfactual traps (RGB), verifies subgroup caveats while rejecting cross-entity traps (e.g., Kidney `Gy` vs Spinal Cord `Gy`), and flags style-distorted metrics (`citations_only`, `shorter`). |

### Why Combining All 6 Layers Is Academically Defensible
- **Single-metric collapse is impossible:** A pipeline cannot game `Faithfulness` by omitting numbers, spamming `[1][2][3]`, dropping scanned PDFs, or relying on a same-family judge.
- **Statistical certainty over point estimates:** [rageval/stats.py](rageval/stats.py) pairs every A/B difference with **paired bootstrap 95% CIs**, **paired permutation & Wilcoxon `p`-values**, and **ARES Prediction-Powered Inference (PPI)** (`ppi_calibrated_ci`) to mathematically debias automated judge scores against a small human calibration set.
- Full equations, literature comparison matrix (RAGAS, ARES, RAGChecker, RGB, ALCE, TruLens, DeepEval), and references are documented in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

---

## 🖥️ Hardware Tier System (Offline Local-GPU-First)

Run `rageval hardware` to auto-detect your NVIDIA CUDA GPU, Apple Silicon Metal unified memory, CPU RAM, and offline Ollama manifests — then pass `--tier auto` (or an explicit tier ID) to `rageval run`:

| Tier ID | Target Local Hardware | Judge Runtime | Recommended Local Judge(s) | Context (`num_ctx`) |
| :--- | :--- | :--- | :--- | :---: |
| **`tier_0_cpu_deterministic`** | Any CPU (`0 GB VRAM`) | 100% deterministic offline | None — runs IR, Numeric/Unit, ALCE Citations, RAGChecker Claims, Ingestion Gate, RGB, Counter-Evidence & Style instantly | — |
| **`tier_1_local_8gb`** | `8–15 GB VRAM` / `16 GB` Apple Silicon | Local Ollama Q4_K_M (`KV=q4_0`) | **`qwen2.5:14b`** (`gemma3:12b`, `mistral-nemo:12b`, `phi4:14b`) | `4096` |
| **`tier_2_local_16gb_24gb`** | `16–32 GB VRAM` (RTX 3090/4080/4090) / `32–48 GB` Apple Silicon | Local Ollama / vLLM AWQ | **`qwen3:32b`** (`qwen3.8:27b`, `gemma3:27b`, `medgemma2:26b`, `qwen4:35b`) | `8192` |
| **`tier_3_local_48gb_plus`** | `48+ GB VRAM` / `64+ GB` Apple Silicon | Local vLLM FP8 Dual-Judge | **`qwen4:35b` + `gemma3:27b`** cross-family consensus | `16384` |

> **Optional Cloud Profiles:** If you don't have a local GPU, optional remote launchers for **Google Colab (T4 / L4 / A100)** and **Kaggle (2×T4 30 GB)** are provided in [notebooks/run_benchmark_colab.ipynb](notebooks/run_benchmark_colab.ipynb), [notebooks/run_benchmark_kaggle.ipynb](notebooks/run_benchmark_kaggle.ipynb), and [configs/local_tiers.yaml](configs/local_tiers.yaml). Secrets (`HF_TOKEN`, `OPENAI_API_KEY`) are read strictly from environment variables and never stored in files.

---

## 🚀 Quickstart CLI

```bash
git clone https://github.com/callmesobhan/rag-pipeline-benchmark.git
cd rag-pipeline-benchmark
pip install -e ".[dev]"

# 1. Profile local hardware and see your recommended offline tier
rageval hardware

# 2. Audit a raw corpus for silent scanned/garbled PDF blind spots (Layer E)
rageval audit-corpus --corpus datasets/corpus

# 3. Run an offline side-by-side A/B benchmark (with JSONL checkpoint & resume)
rageval run --config configs/compare.yaml --tier tier_0_cpu_deterministic --run-id local_audit_v1

# 4. Run in reference-free mode (for auditing real exported Q&A logs)
rageval run --config configs/compare.yaml --reference-free

# 5. Generate a frozen synthetic multi-hop QA dataset with SHA-256 hash
rageval generate-dataset --corpus datasets/corpus --output datasets/my_multihop.jsonl

# 6. List all local offline tiers and optional cloud profiles
rageval profiles
```

Outputs are written to `runs/<run_id>/`:
- `report.md` — full 6-layer leaderboard, A/B statistical comparison table, judge telemetry, and warnings
- `report.html` — standalone side-by-side HTML comparison dashboard
- `report.json` & `<pipeline>/records.jsonl` — complete machine-readable audit trail + resume checkpoints

---

## 🔌 Plug In Any RAG Pipeline in `<30` Lines

```python
from pathlib import Path
from rageval.adapters import GenericCallableAdapter
from rageval.datasets import load_dataset
from rageval.judges import OpenAICompatJudgeClient
from rageval.report import write_reports
from rageval.runner import BenchmarkRunner

def my_rag_query(question: str, *, style="standard", length="balanced", top_k=6, **kwargs):
    # Call your own RAG repo here and return answer + retrieved_chunks
    return {
        "answer": "Spinal cord Dmax is 45 Gy [1].",
        "retrieved_chunks": [
            {"rank": 1, "chunk_id": "c1", "source": "dosimetry.md", "page": 1, "text": "Spinal cord Dmax constraint is 45 Gy."}
        ],
        "model_info": {"generator": "llama3.3:8b"},
    }

adapter = GenericCallableAdapter("my-custom-rag", query_fn=my_rag_query)
cases, sha = load_dataset("datasets/starter_medical_physics_and_general.jsonl")
judge = OpenAICompatJudgeClient(model="qwen3:32b", base_url="http://127.0.0.1:11434/v1")

result = BenchmarkRunner(judge=judge).run(
    adapters=[adapter], cases=cases, corpus_dir=Path("datasets/corpus"), dataset_sha256=sha
)
write_reports(result, Path("runs") / result.run_id)
```

### Optional Contrib Adapters (External Repos)
Core `rageval` is 100% independent. If you want to benchmark external repos side-by-side, opt in via `rageval.adapters.contrib` (or set `adapter: pure_rag` / `adapter: evidencetrace` in YAML):
```python
from rageval.adapters.contrib import EvidenceTraceAdapter, PureRAGAdapter
```

---

## 🧪 Verification & Honest Limitations

```bash
pytest -v   # 30 offline deterministic unit & secret-hygiene tests (<1s, zero GPU required)
```

- **What runs deterministically on Tier 0 CPU:** IR baselines (`Recall@k`, `MRR`, `nDCG`), numeric/unit normalization verifier, ALCE citation precision/recall/laundering, RAGChecker deterministic claim decomposition, corpus ingestion coverage gate, RGB negative rejection & counterfactual checks, counter-evidence, style calibration, paired bootstrap / permutation / Wilcoxon / ARES PPI statistics, and checkpoint/resume.
- **What benefits from Tier 1–3 local GPU judges:** Semantic RAGAS scoring (`Faithfulness`, `Answer Relevancy`, `Context Precision/Recall`, `Answer Correctness`), subtle paraphrase entailment, and pairwise swap-order preference judging. Always pair LLM judge scores with `judge_parse_success_rate`, cross-family warnings, and deterministic verifiers.

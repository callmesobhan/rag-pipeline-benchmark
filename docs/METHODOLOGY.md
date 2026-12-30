# Academic Methodology & Comparative Literature Synthesis

`rag-pipeline-benchmark` synthesizes the key methodological innovations from peer-reviewed RAG evaluation literature (2023–2025) into a single, offline-first, adapter-decoupled auditing suite.

---

## 1. Comparative Matrix vs. Existing Frameworks

This table is a reading of the cited papers and public documentation. The other tools were not installed or tested, no versions were compared, and they may have changed since. "No" means "not found".

| Capability | RAGAS (EACL 2024) | ARES (NAACL 2024) | RAGChecker (NeurIPS 2024) | RGB (AAAI 2024) | ALCE (EMNLP 2023) | TruLens / DeepEval | **`rag-pipeline-benchmark`** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Core RAG Triad (Faithfulness, Relevancy, Context P/R) | Yes | Yes | Partial | No | No | Yes | **Yes (Layer A)** |
| Deterministic IR Baselines (`Recall@k`, `MRR`, `nDCG`) | Partial (ID-based and non-LLM context precision and recall) | No | No | No | No | Partial | **Yes (Layer A)** |
| Prediction-Powered Inference (PPI) Debiased 95% CI | No | **Yes** | No | No | No | No | **Yes (`stats.ppi_calibrated_ci`)** |
| Paired Bootstrap CI + Permutation + Wilcoxon Tests | No | No | No | No | No | No | **Yes (`stats.py`)** |
| Fine-Grained Claim Diagnostics (Retriever vs Generator, Self-Knowledge, Hallucination, Noise Sensitivity) | Partial (noise sensitivity) | No | **Yes** | No | No | No | **Yes (`metrics/ragchecker.py`)** |
| Negative Rejection / Abstention & Counterfactual Robustness | No | No | No | **Yes** | No | No | **Yes (`metrics/rgb.py`)** |
| ALCE Citation Precision, Recall, F1 + Citation Laundering Detection | No | No | No | No | **Yes** | No | **Yes (`metrics/citations.py`)** |
| Deterministic Numeric & SI/Clinical Unit Normalization Verifier | No | No | No | No | No | No | **Yes (`metrics/numeric.py`)** |
| Corpus Ingestion Coverage Gate & Effective Recall ($\min(R_{\text{base}}, H_{\text{targets}})$) | No | No | No | No | No | No | **Yes (`metrics/ingestion.py`)** |
| Cross-Family Anti-Self-Preference Guard & Swap-Order Position Bias Audit | No | No | No | No | No | No | **Yes (`judges/`)** |
| Offline Local-GPU Hardware Tiers (0 GB CPU → 48+ GB Dual-Judge) | No | Partial | No | No | No | No | **Yes (`hardware.py`)** |
| Adversarial Counter-Evidence & Style-Aware Calibration | No | No | No | No | No | No | **Yes (`metrics/adversarial.py`)** |

---

## 2. Mathematical Foundations

### A. Coverage-Adjusted Effective Recall (Layer E)
Let $H_{\text{targets}} \in [0, 1]$ be the healthy (or explicitly retrieved) share of a question's gold targets (`gold_pages` or `gold_sources`) under the Ingestion Coverage Gate (excluding `empty_or_scanned`, `garbled_encoding`, and `low_density` blind spots), and let $R_{\text{base}} \in [0, 1]$ be the case's base recall (`holistic_context_recall` when available, otherwise `recall_at_5`, recorded in `effective_recall_base`). Per-question Effective Recall (`compute_per_question_effective_recall`) is:

$$R_{\text{eff}} = \min\!\left(R_{\text{base}},\, H_{\text{targets}}\right)$$

This caps a question's effective recall at the healthy share of its gold targets so a pipeline that silently drops scanned or garbled gold pages cannot report 100% recall.

### B. Prediction-Powered Inference (ARES / PPI++ / Angelopoulos et al., Science 2023)
Given $N$ unlabeled automated judge scores $\{\hat{Y}_j\}_{j=1}^{N}$ and a small i.i.d. human-annotated calibration set $\{(Y_i, \hat{Y}_i)\}_{i=1}^{n}$, `rageval.stats.ppi_calibrated_ci` computes the power-tuned PPI++ factor:

$$\hat{\lambda} = \operatorname{clip}\!\left(\frac{\widehat{\operatorname{Cov}}(Y, \hat{Y})}{\left(1 + \frac{n}{N}\right)\widehat{\operatorname{Var}}(\hat{Y})},\; 0,\; 1\right)$$

(defaulting to $\hat{\lambda} = 1$ when `power_tuned=False` or $\widehat{\operatorname{Var}}(\hat{Y}) \le 10^{-12}$), and forms the rectified estimator and standard error:

$$\hat{\theta}_{\text{PPI++}} = \frac{1}{N}\sum_{j=1}^{N}\hat{\lambda}\hat{Y}_j + \frac{1}{n}\sum_{i=1}^{n}(Y_i - \hat{\lambda}\hat{Y}_i), \qquad \text{SE}_{\text{PPI++}} = \sqrt{\frac{\widehat{\operatorname{Var}}(\hat{\lambda}\hat{Y}_{\text{unlab}})}{N} + \frac{\widehat{\operatorname{Var}}(Y - \hat{\lambda}\hat{Y}_{\text{calib}})}{n}}$$

yielding an asymptotically valid $(1-\alpha)$ confidence interval $\hat{\theta}_{\text{PPI++}} \pm z_{1-\alpha/2}\,\text{SE}_{\text{PPI++}}$.

> **Library-only note:** Both PPI++ (`ppi_calibrated_ci`, `ppi_paired_difference_ci`) and the swap-order position-bias audit (`PositionBiasAuditor`) are Python library functions that the `rageval` CLI does not run automatically.

### C. ALCE Citation Precision, Recall, and Laundering (Layer D)
- **Citation Recall (`targeted_entailment_rate`)**: fraction of factual sentences $s_i$ entailed by their cited chunk(s) $K_i$. An uncited factual sentence counts as 0, as in ALCE. Sentences the backend cannot decide are left out and counted in `entailment_unverified_count`.
- **Citation Precision (`citation_precision`)**: fraction of individual citation tokens $[k]$ across the answer that individually entail their attached sentence (penalizing `[1][2][3][4]` citation spamming).
- **Citation Laundering**: count of sentences citing valid chunk(s) $K_i$ that do *not* entail $s_i$, while some uncited chunk $c \notin K_i$ in the retrieved pool *does* entail $s_i$.

### D. Judge Bias Controls (Layer B)
1. **Anti-Self-Preference Guard** (Panickssery et al., 2024): flags any evaluation where the judge model shares the base model family of the evaluated RAG generator.
2. **Swap-Order Position Bias Audit** (Zheng et al., NeurIPS 2023): evaluates pairwise `(A, B)` and `(B, A)` orderings and reports `position_consistency_rate` and `position_bias_rate`.
3. **Dual-Judge Consensus**: reports inter-judge Cohen's $\kappa$ and Spearman's $\rho$ alongside `judge_parse_success_rate`.

---

## 3. References
1. Es et al. (2024). *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. EACL 2024.
2. Saad-Falcon et al. (2024). *ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems*. NAACL 2024.
3. Angelopoulos et al. (2023). *Prediction-Powered Inference*. Science, 382(6671).
4. Ru et al. (2024). *RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation*. NeurIPS 2024.
5. Chen et al. (2024). *Benchmarking Large Language Models in Retrieval-Augmented Generation (RGB)*. AAAI 2024.
6. Gao et al. (2023). *Enabling Large Language Models to Generate Text with Citations (ALCE)*. EMNLP 2023.
7. Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. NeurIPS 2023.
8. Panickssery et al. (2024). *LLM Evaluators Recognize and Favor Their Own Generations*.

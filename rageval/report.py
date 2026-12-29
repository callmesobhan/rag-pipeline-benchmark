"""Structured JSON, Markdown leaderboard, and standalone HTML comparison report generator.

Enforces:
- P0-1: Prominent `MOCK — NOT A MEASUREMENT` watermark whenever `result.contains_mock` is True.
- P0-6: Displays `value (n/N)` denominator counts in every leaderboard cell and asymmetric missingness.
- P1-4 & P2-1: Displays Holm-Bonferroni adjusted p-values, paired Cohen's d_z, and low-power warnings.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from rageval.metrics.registry import get_metric_spec
from rageval.runner import BenchmarkResult

LEADERBOARD_METRICS = [
    ("recall_at_5", "Recall@5"),
    ("mrr_at_5", "MRR@5"),
    ("ndcg_at_5", "nDCG@5"),
    ("effective_recall", "Eff Rec"),
    ("gold_fact_recall", "Fact Rec"),
    ("critical_numeric_error_rate", "Crit Num Err"),
    ("numeric_fidelity_rate", "Num Fid"),
    ("hard_numeric_contradiction_count", "Num Contr"),
    ("citation_precision", "Cit Prec"),
    ("citation_recall", "Cit Rec"),
    ("citation_f1", "Cit F1"),
    ("uncited_factual_claim_rate", "Uncited"),
    ("entailment_unverified_count", "Entail Unver"),
    ("holistic_faithfulness", "Faithful (Judge)"),
    ("holistic_answer_relevancy", "Relevancy (Judge)"),
    ("holistic_answer_correctness", "Correct (Judge)"),
    ("lexical_claim_recall", "Claim Rec (Proxy)"),
    ("lexical_hallucination_rate", "Halluc (Proxy)"),
    ("negative_rejection_score", "Neg Rej"),
    ("counterfactual_robustness_score", "CF Robust"),
    ("counter_evidence_f1", "CE F1"),
    ("false_positive_elimination_rate", "FP Elim"),
    ("style_compliance_score", "Style"),
]

RANKING_METRICS = [m for m in LEADERBOARD_METRICS if get_metric_spec(m[0]).status != "experimental"]
DIAGNOSTIC_METRICS = [m for m in LEADERBOARD_METRICS if m not in RANKING_METRICS]
DIAGNOSTIC_NOTE = "Not validated against human labels. Do not rank pipelines by these numbers."

MOCK_WATERMARK = "MOCK — NOT A MEASUREMENT"


def _fmt(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.3f}"


def _fmt_cell(val: float | None, count: int, total: int) -> str:
    if val is None:
        return f"— (0/{total})"
    return f"{val:.3f} ({count}/{total})"


def render_markdown_report(result: BenchmarkResult) -> str:
    """Render a comprehensive Markdown leaderboard & A/B statistical comparison report."""
    title_suffix = f" [{MOCK_WATERMARK}]" if result.contains_mock else ""
    lines: list[str] = [
        f"# rag-pipeline-benchmark Report — `{result.run_id}`{title_suffix}",
        "",
    ]

    if result.contains_mock:
        lines.extend(
            [
                f"> **WARNING: {MOCK_WATERMARK}** — This run used one or more mock adapters or mock judges. "
                "Do NOT treat these numbers as real benchmark measurements.",
                "",
            ]
        )

    if result.manifest.get("mixed_provenance"):
        mixed_keys = ", ".join(result.manifest.get("mixed_keys") or [])
        lines.extend(
            [
                f"> **WARNING: MIXED PROVENANCE** — Forced resume combined records across changed response settings ({mixed_keys}).",
                "",
            ]
        )

    if result.manifest.get("evaluator_upgraded_from"):
        rs = result.manifest.get("evaluator_rescore_summary") or {}
        n_ok = int(rs.get("rescored_ok", 0))
        n_err = int(rs.get("not_rescored_error", 0))
        err_suffix = f"; {n_err} error records not re-scored" if n_err > 0 else ""
        lines.extend(
            [
                f"> **EVALUATOR UPGRADED: re-scored {n_ok} records{err_suffix}**",
                "",
            ]
        )

    weak_keys = result.manifest.get("provenance_weak_keys") or []
    weak_reasons = result.manifest.get("provenance_weak_reasons") or {}
    for wk in weak_keys:
        reason = str(weak_reasons.get(wk, ""))
        if reason.startswith("v1 match"):
            detail = "legacy v1 match; called names not verified"
        elif reason:
            detail = reason
        else:
            detail = "legacy match"
        lines.extend([f"> **PROVENANCE WEAK: {wk} ({detail})**", ""])

    for rw in result.manifest.get("warnings") or []:
        lines.extend([f"> **WARNING:** `{rw}`", ""])

    eb_raw = result.manifest.get("entailment_backend", "lexical_overlap_proxy")
    eb_display = eb_raw.get("name", "lexical_overlap_proxy") if isinstance(eb_raw, dict) else str(eb_raw)
    lines.extend(
        [
            f"- **Generated (UTC):** `{result.created_at_utc}`",
            f"- **Dataset SHA-256:** `{result.dataset_sha256 or 'unverified'}`",
            f"- **Reference-Free Mode:** `{result.reference_free}`",
            f"- **Entailment Backend:** `{eb_display}`",
            f"- **Contains Mock Components:** `{result.contains_mock}`",
            "",
        ]
    )

    if result.corpus_audit is not None:
        ca = result.corpus_audit
        lines.extend(
            [
                "## Layer E — Independent Corpus Ingestion Audit",
                "",
                f"- **Corpus:** `{ca.corpus_dir}` ({ca.total_files} files, {ca.total_pages} pages)",
                f"- **Independent Corpus Coverage:** `{ca.ingestion_coverage_pct * 100:.1f}%` "
                f"(healthy={ca.healthy_pages}, empty/scanned={ca.empty_or_scanned_pages}, "
                f"garbled={ca.garbled_encoding_pages}, low_density={ca.low_density_pages}, "
                f"extraction_unavailable={ca.extraction_unavailable_pages})",
                "",
            ]
        )

    table_tag = f" ({MOCK_WATERMARK})" if result.contains_mock else ""
    lines.extend([f"## 6-Layer Pipeline Leaderboard{table_tag}", ""])
    headers = ["Pipeline", "Err%", "Cov%", "p50 ms", "p95 ms"] + [label for _, label in RANKING_METRICS]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for name, summary in result.pipeline_summaries.items():
        row = [
            f"`{name}`",
            f"{summary.error_rate * 100:.1f}%",
            f"{summary.ingestion_coverage_pct * 100:.1f}%",
            _fmt(summary.latency.get("p50_ms")),
            _fmt(summary.latency.get("p95_ms")),
        ]
        for key, _ in RANKING_METRICS:
            row.append(
                _fmt_cell(
                    summary.mean_metrics.get(key),
                    summary.metric_counts.get(key, 0),
                    summary.num_cases,
                )
            )
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # One row per metric: 20 diagnostic columns would be unreadable
    lines.extend([f"## Experimental diagnostics{table_tag}", "", f"> {DIAGNOSTIC_NOTE}", ""])
    summaries = result.pipeline_summaries
    lines.append("| Metric | " + " | ".join(f"`{n}`" for n in summaries) + " |")
    lines.append("| --- |" + " --- |" * len(summaries))
    for key, label in DIAGNOSTIC_METRICS:
        vals = [_fmt_cell(s.mean_metrics.get(key), s.metric_counts.get(key, 0), s.num_cases) for s in summaries.values()]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    lines.append("")

    if result.pairwise_comparisons:
        lines.extend(
            [
                f"## Statistical A/B Comparison (Paired Bootstrap 95% CI & Holm–Bonferroni){table_tag}",
                "",
                "| Metric | Pipeline A | Pipeline B | n (asym miss) | Errs (A/B) | Mean A | Mean B | Diff (B-A) | d_z | 95% CI | Perm p | Holm p | Wilcoxon p | Power / Sig |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for comp in result.pairwise_comparisons:
            ci_str = f"[{comp.ci95_low:+.3f}, {comp.ci95_high:+.3f}]"
            if comp.min_attainable_p >= 1.0:
                sig_str = "NOT TESTED (no pair differs)"
            elif comp.underpowered_at_05:
                sig_str = f"UNDERPOWERED (min p={comp.min_attainable_p:.4f})"
            elif comp.significant_at_05:
                sig_str = "YES (Holm<0.05)"
            else:
                sig_str = "no"
            lines.append(
                f"| `{comp.metric}` | `{comp.pipeline_a}` | `{comp.pipeline_b}` | "
                f"{comp.n_paired}/{comp.n_shared_cases} ({comp.asymmetric_missing_count}) | "
                f"{comp.n_errors_a}/{comp.n_errors_b} | "
                f"{comp.mean_a:.3f} | {comp.mean_b:.3f} | {comp.mean_diff_b_minus_a:+.3f} | "
                f"{_fmt(comp.cohens_dz)} | {ci_str} | {comp.permutation_p_value:.4f} | "
                f"{_fmt(comp.holm_adjusted_p_value)} | {_fmt(comp.wilcoxon_p_value)} | {sig_str} |"
            )
        lines.append("")

    lines.extend(["## Judge Telemetry & Guard Warnings", ""])
    lines.append("```json")
    lines.append(json.dumps(result.judge_telemetry, indent=2))
    lines.append("```")
    lines.append("")

    all_warnings = [
        (name, w)
        for name, summary in result.pipeline_summaries.items()
        for w in summary.warnings
    ]
    if all_warnings:
        lines.append("### Warnings")
        for name, w in all_warnings:
            lines.append(f"- **`{name}`**: {w}")
        lines.append("")

    return "\n".join(lines)


def render_html_report(result: BenchmarkResult) -> str:
    """Render a standalone, dependency-free HTML side-by-side comparison report."""
    title_prefix = f"[{MOCK_WATERMARK}] " if result.contains_mock else ""
    mock_banner = (
        f'<div class="mock-banner">{html.escape(MOCK_WATERMARK)} — '
        "This run includes mock adapters or mock judges; scores are NOT real measurements.</div>"
        if result.contains_mock
        else ""
    )
    header_warning_banners = ""
    if result.manifest.get("mixed_provenance"):
        mk = html.escape(", ".join(result.manifest.get("mixed_keys") or []))
        header_warning_banners += (
            f'<div class="mock-banner">MIXED PROVENANCE — Forced resume combined records across '
            f"changed response settings ({mk}).</div>"
        )
    if result.manifest.get("evaluator_upgraded_from"):
        rs = result.manifest.get("evaluator_rescore_summary") or {}
        n_ok = int(rs.get("rescored_ok", 0))
        n_err = int(rs.get("not_rescored_error", 0))
        err_suffix = f"; {n_err} error records not re-scored" if n_err > 0 else ""
        header_warning_banners += (
            f'<div class="mock-banner">EVALUATOR UPGRADED: re-scored {n_ok} records'
            f"{html.escape(err_suffix)}</div>"
        )
    weak_keys_html = result.manifest.get("provenance_weak_keys") or []
    weak_reasons_html = result.manifest.get("provenance_weak_reasons") or {}
    for wk in weak_keys_html:
        reason = str(weak_reasons_html.get(wk, ""))
        detail = "legacy v1 match; called names not verified" if reason.startswith("v1 match") else (reason or "legacy match")
        header_warning_banners += (
            f'<div class="mock-banner">PROVENANCE WEAK: {html.escape(str(wk))} '
            f"({html.escape(detail)})</div>"
        )
    for rw in result.manifest.get("warnings") or []:
        header_warning_banners += f'<div class="mock-banner">{html.escape(str(rw))}</div>'

    rows_html: list[str] = []
    for name, summary in result.pipeline_summaries.items():
        cells = [
            f"<td><strong>{html.escape(name)}</strong></td>",
            f"<td>{summary.error_rate * 100:.1f}%</td>",
            f"<td>{summary.ingestion_coverage_pct * 100:.1f}%</td>",
            f"<td>{html.escape(_fmt(summary.latency.get('p50_ms')))}</td>",
            f"<td>{html.escape(_fmt(summary.latency.get('p95_ms')))}</td>",
        ]
        for key, _ in RANKING_METRICS:
            cell_txt = _fmt_cell(
                summary.mean_metrics.get(key),
                summary.metric_counts.get(key, 0),
                summary.num_cases,
            )
            cells.append(f"<td>{html.escape(cell_txt)}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    header_cells = ["Pipeline", "Err%", "Cov%", "p50 ms", "p95 ms"] + [lbl for _, lbl in RANKING_METRICS]
    thead = "".join(f"<th>{html.escape(h)}</th>" for h in header_cells)

    diag_head = "".join(f"<th>{html.escape(n)}</th>" for n in ["Metric", *result.pipeline_summaries])
    diag_rows = "".join(
        f"<tr><td>{html.escape(label)}</td>"
        + "".join(
            f"<td>{html.escape(_fmt_cell(s.mean_metrics.get(key), s.metric_counts.get(key, 0), s.num_cases))}</td>"
            for s in result.pipeline_summaries.values()
        )
        + "</tr>"
        for key, label in DIAGNOSTIC_METRICS
    )

    comp_rows: list[str] = []
    for comp in result.pairwise_comparisons:
        if comp.min_attainable_p >= 1.0:
            badge = "<span class='warn'>NOT TESTED (no pair differs)</span>"
        elif comp.underpowered_at_05:
            badge = f"<span class='warn'>UNDERPOWERED (min p={comp.min_attainable_p:.4f})</span>"
        elif comp.significant_at_05:
            badge = "<span class='sig'>YES</span>"
        else:
            badge = "no"
        comp_rows.append(
            "<tr>"
            f"<td><code>{html.escape(comp.metric)}</code></td>"
            f"<td>{html.escape(comp.pipeline_a)}</td>"
            f"<td>{html.escape(comp.pipeline_b)}</td>"
            f"<td>{comp.n_paired}/{comp.n_shared_cases} ({comp.asymmetric_missing_count})</td>"
            f"<td>{comp.mean_a:.3f}</td>"
            f"<td>{comp.mean_b:.3f}</td>"
            f"<td>{comp.mean_diff_b_minus_a:+.3f}</td>"
            f"<td>{html.escape(_fmt(comp.cohens_dz))}</td>"
            f"<td>[{comp.ci95_low:+.3f}, {comp.ci95_high:+.3f}]</td>"
            f"<td>{comp.permutation_p_value:.4f}</td>"
            f"<td>{html.escape(_fmt(comp.holm_adjusted_p_value))}</td>"
            f"<td>{html.escape(_fmt(comp.wilcoxon_p_value))}</td>"
            f"<td>{badge}</td>"
            "</tr>"
        )

    comp_section = ""
    if comp_rows:
        comp_section = (
            "<h2>Statistical A/B Comparison</h2>"
            "<table><thead><tr>"
            "<th>Metric</th><th>Pipeline A</th><th>Pipeline B</th><th>n (asym)</th><th>Mean A</th><th>Mean B</th>"
            "<th>Diff (B-A)</th><th>d_z</th><th>95% Bootstrap CI</th><th>Perm p</th><th>Holm p</th><th>Wilcoxon p</th><th>Power / Sig</th>"
            "</tr></thead><tbody>"
            + "".join(comp_rows)
            + "</tbody></table>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title_prefix)}rag-pipeline-benchmark — {html.escape(result.run_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #1f2937; background: #f9fafb; }}
  h1, h2 {{ color: #111827; }}
  .mock-banner {{ background: #fef2f2; border: 2px solid #dc2626; color: #991b1b; padding: 12px 16px; border-radius: 6px; font-weight: 700; margin-bottom: 16px; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; margin: 16px 0; font-size: 13px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f3f4f6; font-weight: 600; }}
  .sig {{ background: #dcfce7; color: #166534; padding: 2px 6px; border-radius: 4px; font-weight: 600; }}
  .warn {{ background: #fef3c7; color: #92400e; padding: 2px 6px; border-radius: 4px; font-weight: 600; }}
  .meta {{ font-size: 13px; color: #4b5563; margin-bottom: 16px; }}
</style>
</head>
<body>
  {mock_banner}
  {header_warning_banners}
  <h1>{html.escape(title_prefix)}rag-pipeline-benchmark Report — {html.escape(result.run_id)}</h1>
  <div class="meta">
    UTC: <code>{html.escape(result.created_at_utc)}</code> |
    Dataset SHA-256: <code>{html.escape(result.dataset_sha256 or "unverified")}</code> |
    Reference-Free: <code>{result.reference_free}</code> |
    Contains Mock: <code>{result.contains_mock}</code>
  </div>
  <h2>6-Layer Pipeline Leaderboard</h2>
  <table>
    <thead><tr>{thead}</tr></thead>
    <tbody>{"".join(rows_html)}</tbody>
  </table>
  <h2>Experimental diagnostics</h2>
  <p class="warn">{DIAGNOSTIC_NOTE}</p>
  <table>
    <thead><tr>{diag_head}</tr></thead>
    <tbody>{diag_rows}</tbody>
  </table>
  {comp_section}
</body>
</html>
"""


def write_reports(result: BenchmarkResult, output_dir: Path | str) -> dict[str, Path]:
    """Write `report.json`, `report.md`, and `report.html` to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    md_path = out / "report.md"
    html_path = out / "report.html"

    json_path.write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(result), encoding="utf-8")
    html_path.write_text(render_html_report(result), encoding="utf-8")
    return {"json": json_path, "markdown": md_path, "html": html_path}

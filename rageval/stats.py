"""Statistical comparison engine: paired bootstrap 95% CI, permutation & tie-corrected Wilcoxon,
Holm–Bonferroni multiple-comparison adjustment, paired Cohen's d_z, power warnings, and PPI++.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

from rageval.schemas import EvalRecord


@dataclass
class PairwiseMetricComparison:
    metric: str
    pipeline_a: str
    pipeline_b: str
    n_paired: int
    n_shared_cases: int
    asymmetric_missing_count: int
    n_errors_a: int
    n_errors_b: int
    mean_a: float
    mean_b: float
    mean_diff_b_minus_a: float
    cohens_dz: float | None
    ci95_low: float
    ci95_high: float
    permutation_p_value: float
    holm_adjusted_p_value: float | None
    wilcoxon_p_value: float | None
    min_attainable_p: float
    underpowered_at_05: bool
    significant_at_05: bool
    holm_family_size: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def percentile(values: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile `p` in `[0, 100]`."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 2)
    rank = (p / 100.0) * (len(s) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(s[lo], 2)
    frac = rank - lo
    return round(s[lo] + frac * (s[hi] - s[lo]), 2)


def summarize_latency(latencies_ms: list[float]) -> dict[str, float | None]:
    if not latencies_ms:
        return {"p50_ms": None, "p95_ms": None, "mean_ms": None}
    return {
        "p50_ms": percentile(latencies_ms, 50.0),
        "p95_ms": percentile(latencies_ms, 95.0),
        "mean_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
    }


def _sample_variance(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return sum((x - m) ** 2 for x in vals) / (len(vals) - 1)


def _sample_covariance(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=False)) / (len(xs) - 1)


def paired_cohens_dz(scores_a: list[float], scores_b: list[float]) -> float | None:
    """Paired standardized effect size Cohen's d_z = mean(diff) / sd(diff); `None` if undefined (sd = 0, mean != 0)."""
    if len(scores_a) != len(scores_b) or len(scores_a) < 2:
        return None
    diffs = [b - a for a, b in zip(scores_a, scores_b, strict=False)]
    sd = math.sqrt(_sample_variance(diffs))
    if math.isclose(sd, 0.0, abs_tol=1e-12):
        return 0.0 if math.isclose(sum(diffs), 0.0, abs_tol=1e-12) else None
    return round((sum(diffs) / len(diffs)) / sd, 4)


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return `(mean_diff, ci_low, ci_high)` percentile bootstrap CI for paired differences `(b - a)`."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("scores_a and scores_b must be non-empty and equal length")
    diffs = [b - a for a, b in zip(scores_a, scores_b, strict=False)]
    n = len(diffs)
    observed = sum(diffs) / n
    if n == 1:
        return (round(observed, 4), round(observed, 4), round(observed, 4))

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()
    lo_idx = max(0, math.floor((alpha / 2.0) * n_resamples))
    hi_idx = min(n_resamples - 1, math.floor((1.0 - alpha / 2.0) * n_resamples))
    return (round(observed, 4), round(boot_means[lo_idx], 4), round(boot_means[hi_idx], 4))


def _nonzero_diffs(scores_a: list[float], scores_b: list[float]) -> list[float]:
    return [
        b - a for a, b in zip(scores_a, scores_b, strict=False) if not math.isclose(b - a, 0.0, abs_tol=1e-12)
    ]


def min_attainable_pvalue(scores_a: list[float], scores_b: list[float]) -> float:
    """Smallest p the sign-flip test can return: set by the pairs that differ, not by the sample size (K2)."""
    k = len(_nonzero_diffs(scores_a, scores_b))
    if k == 0:
        return 1.0
    return 2.0 / (2**k) if k <= 12 else 1.0 / 4001.0


def paired_permutation_pvalue(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_resamples: int = 4000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation test p-value for `(b - a)`, rounded for display."""
    return round(_permutation_pvalue(scores_a, scores_b, n_resamples=n_resamples, seed=seed), 4)


def _permutation_pvalue(
    scores_a: list[float], scores_b: list[float], *, n_resamples: int = 4000, seed: int = 42
) -> float:
    """Unrounded: rounding before Holm multiplies the rounding error by the family size."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("scores_a and scores_b must be non-empty and equal length")
    # Zero differences are unaffected by sign flips: enumerate or sample only the pairs that differ
    diffs = _nonzero_diffs(scores_a, scores_b)
    if not diffs:
        return 1.0
    n = len(diffs)
    observed = abs(sum(diffs) / n)
    if math.isclose(observed, 0.0, abs_tol=1e-12):
        return 1.0

    # Exact enumeration for small n <= 12
    if n <= 12:
        total = 1 << n
        extreme = 0
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += diffs[i] if (mask & (1 << i)) else -diffs[i]
            if abs(s / n) >= observed - 1e-12:
                extreme += 1
        return extreme / total

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs)
        if abs(s / n) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (n_resamples + 1)


def wilcoxon_signed_rank_pvalue(scores_a: list[float], scores_b: list[float]) -> float | None:
    """Two-sided Wilcoxon signed-rank test p-value (uses scipy if available, else tie-corrected normal approx).

    Returns `None` when fewer than 5 non-zero pairs exist, with or without scipy (never silently substitutes
    a permutation p-value under the Wilcoxon label — P2-2).
    """
    if len(scores_a) != len(scores_b) or not scores_a:
        return None
    diffs = _nonzero_diffs(scores_a, scores_b)
    if not diffs:
        return 1.0
    if len(diffs) < 5:
        return None

    try:
        from scipy.stats import wilcoxon  # type: ignore[import-not-found]

        _, p_val = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        return round(float(p_val), 4)
    except ImportError:
        pass

    n = len(diffs)
    abs_indexed = sorted(enumerate(abs(d) for d in diffs), key=lambda x: x[1])
    ranks = [0.0] * n
    tie_correction = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and math.isclose(abs_indexed[j + 1][1], abs_indexed[i][1], abs_tol=1e-12):
            j += 1
        t = j - i + 1
        if t > 1:
            tie_correction += (t**3 - t) / 48.0
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[abs_indexed[k][0]] = avg_r
        i = j + 1

    w_pos = sum(r for d, r in zip(diffs, ranks, strict=False) if d > 0)
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) / 24.0) - tie_correction
    if var_w <= 0:
        return 1.0
    z = (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
    p_val = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return round(min(1.0, max(0.0, p_val)), 4)


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Apply Holm–Bonferroni step-down familywise error-rate correction, rounded for display."""
    return [round(p, 4) for p in _holm_adjust(p_values)]


def _holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def compare_two_pipelines(
    pipeline_a: str,
    records_a: list[EvalRecord],
    pipeline_b: str,
    records_b: list[EvalRecord],
    *,
    metrics: list[str] | None = None,
    seed: int = 42,
    clusters: dict[str, str] | None = None,
    adjust: bool = True,
) -> list[PairwiseMetricComparison]:
    """Compare two pipelines across shared case_ids with Holm–Bonferroni correction & power checks.

    `clusters` maps case_id to a group of related questions. Each group counts as one observation.
    With more than two pipelines pass `adjust=False` and call `apply_holm` once on all results.
    """
    by_case_a = {r.case_id: r for r in records_a}
    by_case_b = {r.case_id: r for r in records_b}
    shared_ids = sorted(set(by_case_a) & set(by_case_b))
    if not shared_ids:
        return []

    # Same unit as n_paired: groups of related questions when `clusters` is given
    unit = {cid: (True, clusters[cid]) if clusters and cid in clusters else (False, cid) for cid in shared_ids}
    n_shared = len(set(unit.values()))
    if metrics is None:
        metric_set: set[str] = set()
        for cid in shared_ids:
            metric_set.update(by_case_a[cid].metrics.keys())
            metric_set.update(by_case_b[cid].metrics.keys())
        metrics = sorted(metric_set)

    raw_results: list[PairwiseMetricComparison] = []
    for metric in metrics:
        grouped: dict[tuple[bool, str], list[tuple[float, float]]] = {}
        asymmetric_missing = 0
        for cid in shared_ids:
            va = by_case_a[cid].metrics.get(metric)
            vb = by_case_b[cid].metrics.get(metric)
            a_ok = isinstance(va, (int, float))
            b_ok = isinstance(vb, (int, float))
            if a_ok and b_ok:
                grouped.setdefault(unit[cid], []).append((float(va), float(vb)))
            elif a_ok != b_ok:
                asymmetric_missing += 1
        if not grouped:
            continue
        paired_a = [sum(a for a, _ in g) / len(g) for g in grouped.values()]
        paired_b = [sum(b for _, b in g) / len(g) for g in grouped.values()]

        n_p = len(paired_a)
        mean_diff, ci_lo, ci_hi = paired_bootstrap_ci(paired_a, paired_b, seed=seed)
        perm_p = _permutation_pvalue(paired_a, paired_b, seed=seed)
        wilc_p = wilcoxon_signed_rank_pvalue(paired_a, paired_b)
        min_p = min_attainable_pvalue(paired_a, paired_b)

        n_err_a = sum(1 for cid in shared_ids if by_case_a[cid].status != "ok")
        n_err_b = sum(1 for cid in shared_ids if by_case_b[cid].status != "ok")
        raw_results.append(
            PairwiseMetricComparison(
                metric=metric,
                pipeline_a=pipeline_a,
                pipeline_b=pipeline_b,
                n_paired=n_p,
                n_shared_cases=n_shared,
                asymmetric_missing_count=asymmetric_missing,
                n_errors_a=n_err_a,
                n_errors_b=n_err_b,
                mean_a=round(sum(paired_a) / n_p, 4),
                mean_b=round(sum(paired_b) / n_p, 4),
                mean_diff_b_minus_a=mean_diff,
                cohens_dz=paired_cohens_dz(paired_a, paired_b),
                ci95_low=ci_lo,
                ci95_high=ci_hi,
                permutation_p_value=perm_p,
                holm_adjusted_p_value=None,
                wilcoxon_p_value=wilc_p,
                min_attainable_p=min_p,
                underpowered_at_05=True,
                significant_at_05=False,
            )
        )

    return apply_holm(raw_results) if adjust else raw_results


def apply_holm(raw_results: list[PairwiseMetricComparison]) -> list[PairwiseMetricComparison]:
    """Correct one family of tests in place: every metric of every pipeline pair in the report."""
    # K2: A metric whose pairs never differ has p = 1 whatever happens, so it is not a test and
    # must not enlarge the Holm family (it depends only on |differences|, so this is not p-hacking).
    family = [r for r in raw_results if r.min_attainable_p < 1.0]
    family_ps = [r.permutation_p_value for r in family]
    for comp in raw_results:
        comp.holm_family_size = len(family)
    for i, (comp, hp) in enumerate(zip(family, _holm_adjust(family_ps), strict=True)):
        best_case = _holm_adjust([*family_ps[:i], comp.min_attainable_p, *family_ps[i + 1 :]])[i]
        comp.holm_adjusted_p_value = round(hp, 4)
        comp.underpowered_at_05 = best_case >= 0.05
        comp.significant_at_05 = hp < 0.05
    for comp in raw_results:  # round only after every verdict is set
        comp.permutation_p_value = round(comp.permutation_p_value, 4)
        comp.min_attainable_p = round(comp.min_attainable_p, 4)

    return raw_results


@dataclass
class PPICalibratedEstimate:
    """ARES / PPI++ power-tuned debiased aggregate mean & valid 95% confidence interval (B9).

    Validity requires the calibration set `(calib_human_scores, calib_judge_scores)` to be an
    i.i.d. random sample from the same distribution as `unlabeled_judge_scores`.
    """

    raw_judge_mean: float
    bias_rectifier: float
    power_tuning_lambda: float
    ppi_estimate: float
    ci95_low: float | None
    ci95_high: float | None
    n_calibration: int
    n_unlabeled: int
    sampling_plan: str
    small_sample_warning: bool = False
    estimate_out_of_range: bool = False
    ci_exceeds_bounds: bool = False
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ppi_calibrated_ci(
    unlabeled_judge_scores: list[float],
    calib_human_scores: list[float],
    calib_judge_scores: list[float],
    *,
    power_tuned: bool = True,
    sampling_plan: str = "unspecified (must be i.i.d. random sample for CI validity)",
    metric_bounds: tuple[float, float] = (0.0, 1.0),
    z_critical: float = 1.959964,
) -> PPICalibratedEstimate:
    """Compute PPI / PPI++ (Angelopoulos et al. 2023; ARES NAACL 2024) rectified mean & 95% CI.

    Note (C5): `small_sample_warning`, `estimate_out_of_range`, and `ci_exceeds_bounds` are
    returned fields on `PPICalibratedEstimate`, not printed warnings. Intervals are never clipped.
    """
    if len(unlabeled_judge_scores) < 2:
        raise ValueError("unlabeled_judge_scores must have at least 2 elements (n_unlab >= 2)")
    if len(calib_human_scores) != len(calib_judge_scores) or len(calib_human_scores) < 2:
        raise ValueError("calib_human_scores and calib_judge_scores must be equal length with n_calib >= 2")

    n_unlab = len(unlabeled_judge_scores)
    n_calib = len(calib_human_scores)
    raw_mean = sum(unlabeled_judge_scores) / n_unlab

    # PPI++ power tuning lambda_hat = Cov(Y, Y_hat) / ((1 + n/N) * Var(Y_hat))
    lam = 1.0
    if power_tuned and n_calib >= 2:
        var_f = _sample_variance(calib_judge_scores)
        if var_f > 1e-12:
            cov_yf = _sample_covariance(calib_human_scores, calib_judge_scores)
            lam = max(0.0, min(1.0, cov_yf / ((1.0 + n_calib / n_unlab) * var_f)))

    scaled_unlab = [lam * yj for yj in unlabeled_judge_scores]
    residuals = [yh - lam * yj for yh, yj in zip(calib_human_scores, calib_judge_scores, strict=False)]
    rectifier = sum(residuals) / n_calib
    theta_ppi = (sum(scaled_unlab) / n_unlab) + rectifier

    se_ppi = math.sqrt(
        (_sample_variance(scaled_unlab) / n_unlab)
        + (_sample_variance(residuals) / n_calib)
    )
    lo_b, hi_b = metric_bounds
    out_of_range = not (lo_b <= theta_ppi <= hi_b)
    small_sample = n_calib < 30

    if math.isclose(se_ppi, 0.0, abs_tol=1e-12):
        ci_lo: float | None = None
        ci_hi: float | None = None
        ci_exceeds = False
        warn: str | None = "degenerate_variance"
    else:
        ci_lo = round(theta_ppi - z_critical * se_ppi, 4)
        ci_hi = round(theta_ppi + z_critical * se_ppi, 4)
        ci_exceeds = (ci_lo < lo_b) or (ci_hi > hi_b)
        warn = None

    return PPICalibratedEstimate(
        raw_judge_mean=round(raw_mean, 4),
        bias_rectifier=round(rectifier, 4),
        power_tuning_lambda=round(lam, 4),
        ppi_estimate=round(theta_ppi, 4),
        ci95_low=ci_lo,
        ci95_high=ci_hi,
        n_calibration=n_calib,
        n_unlabeled=n_unlab,
        sampling_plan=sampling_plan,
        small_sample_warning=small_sample,
        estimate_out_of_range=out_of_range,
        ci_exceeds_bounds=ci_exceeds,
        warning=warn,
    )


def ppi_paired_difference_ci(
    unlabeled_judge_a: list[float],
    unlabeled_judge_b: list[float],
    calib_human_a: list[float],
    calib_human_b: list[float],
    calib_judge_a: list[float],
    calib_judge_b: list[float],
    *,
    power_tuned: bool = True,
    sampling_plan: str = "paired i.i.d. random calibration sample",
    metric_bounds: tuple[float, float] = (-1.0, 1.0),
    z_critical: float = 1.959964,
) -> PPICalibratedEstimate:
    """Paired-difference PPI++ estimator for A/B mean difference `(B - A)` (B9, C5).

    `small_sample_warning`, `estimate_out_of_range`, and `ci_exceeds_bounds` are returned fields
    on `PPICalibratedEstimate`, not printed warnings.
    """
    if len(unlabeled_judge_a) != len(unlabeled_judge_b) or len(unlabeled_judge_a) < 2:
        raise ValueError("unlabeled_judge_a and unlabeled_judge_b must have equal length >= 2")
    if not (len(calib_human_a) == len(calib_human_b) == len(calib_judge_a) == len(calib_judge_b)) or len(calib_human_a) < 2:
        raise ValueError("calibration lists must have equal length >= 2")
    return ppi_calibrated_ci(
        unlabeled_judge_scores=[b - a for a, b in zip(unlabeled_judge_a, unlabeled_judge_b, strict=False)],
        calib_human_scores=[b - a for a, b in zip(calib_human_a, calib_human_b, strict=False)],
        calib_judge_scores=[b - a for a, b in zip(calib_judge_a, calib_judge_b, strict=False)],
        power_tuned=power_tuned,
        sampling_plan=sampling_plan,
        metric_bounds=metric_bounds,
        z_critical=z_critical,
    )

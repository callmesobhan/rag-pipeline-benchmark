"""Official v1 scoring. Exact rules only: no judge model and no word-overlap proxy.

Primary score: mean over four strata of the mean per-question score.
"""

from __future__ import annotations

import itertools
import math
import re
import string
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rageval.metrics.ir import compute_ir_metrics
from rageval.schemas import EvalCase, RetrievedChunk
from rageval.stats import _holm_adjust

N_BOOT = 10_000
N_PERM = 20_000
SEED = 20261222
_NUMBER_RE = re.compile(r"(-?)\s*\$?\s*(-?)((?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?|\.\d+)\s*(%|percent)?\.?", re.IGNORECASE)


@dataclass
class Prediction:
    case_id: str
    answer: str
    answerable: bool
    retrieved: list[str] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    error: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Prediction:
        """Strict: an invalid row must never earn credit."""
        if not isinstance(d["answerable"], bool):
            raise ValueError(f"{d['case_id']}: 'answerable' must be true or false")
        if not isinstance(d["case_id"], str) or not isinstance(d["answer"], str):
            raise ValueError(f"{d['case_id']}: 'case_id' and 'answer' must be text")
        if not d["answerable"] and d["answer"].strip():
            raise ValueError(f"{d['case_id']}: 'answer' must be empty in a refusal")
        for key in ("retrieved", "cited"):
            if not isinstance(d[key], list) or not all(isinstance(x, str) for x in d[key]):
                raise ValueError(f"{d['case_id']}: {key!r} must be a list of passage IDs")
        if not isinstance(d["error"], (str, type(None))):
            raise ValueError(f"{d['case_id']}: 'error' must be text or null")
        return cls(d["case_id"], d["answer"], d["answerable"], d["retrieved"], d["cited"], d["error"])


def normalize_answer(text: str) -> str:
    """SQuAD normalisation: lower case, no punctuation, no articles, single spaces."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    return 2 * common / (len(p) + len(g))


def numeric_correct(pred: str, gold: float, printed: float, is_percent: bool) -> bool:
    """A bare number, right sign, within 1% of the exact gold value or equal to the published rounding.

    Any other text fails: "94 million" and "94 billion" cannot both be right, and the source
    datasets do not store the unit.
    """
    m = _NUMBER_RE.fullmatch(pred.replace("\u2212", "-").strip())
    if not m or (m[4] and not is_percent):
        return False
    value = float(m[3].replace(",", "")) * (-1 if m[1] or m[2] else 1)
    values = [value / 100] if m[4] else ([value, value / 100] if is_percent else [value])
    return any(abs(v - gold) <= 0.01 * abs(gold) or math.isclose(v, printed, rel_tol=1e-9, abs_tol=1e-12) for v in values)


def score_case(case: EvalCase, pred: Prediction) -> dict[str, float | None]:
    """Per-question scores. `score` is the only input to the primary score."""
    meta = case.metadata
    stratum = meta["stratum"]
    if stratum == "unanswerable":
        ok = float(not pred.answerable and pred.error is None)
        return {"score": ok, "exact": ok, "abstained": ok}
    if pred.error is not None or not pred.answerable:
        score = exact = 0.0
    elif stratum == "multihop":
        score = max(token_f1(pred.answer, a) for a in meta["answers"])
        exact = float(any(normalize_answer(pred.answer) == normalize_answer(a) for a in meta["answers"]))
    elif stratum == "yesno":
        score = exact = float(normalize_answer(pred.answer) == meta["answers"][0])
    elif stratum == "numeric":
        score = exact = float(numeric_correct(pred.answer, meta["gold_value"], meta["gold_printed"], meta["gold_is_percent"]))
    else:
        raise ValueError(f"Unknown stratum {stratum!r}")

    ranked = list(dict.fromkeys(pred.retrieved))
    ir = compute_ir_metrics([RetrievedChunk(i, d, "", None, "") for i, d in enumerate(ranked, 1)], case)
    gold, cited = set(case.qrels), set(pred.cited)
    hits = len(gold & cited)
    return {
        "score": score, "exact": exact, "abstained": float(pred.error is None and not pred.answerable),
        "recall_at_5": ir["recall_at_5"], "ndcg_at_5": ir["ndcg_at_5"],
        "evidence_precision": hits / len(cited) if cited else 0.0,
        "evidence_recall": hits / len(gold),
        "evidence_f1": 2 * hits / (len(cited) + len(gold)),
    }


def gives_withheld_answer(case: EvalCase, pred: Prediction) -> bool:
    """A system with passages gave the withheld answer: the corpus may still hold it, or the model remembered it."""
    held = case.metadata.get("withheld")
    if not held or not pred.retrieved or not pred.answerable or pred.error is not None:
        return False
    if "gold_value" in held:
        return numeric_correct(pred.answer, held["gold_value"], held["gold_printed"], held["gold_is_percent"])
    return any(a.strip() and f" {a} " in f" {normalize_answer(pred.answer)} " for a in map(normalize_answer, held["answers"]))


def score_system(cases: list[EvalCase], preds: list[Prediction], corpus: Collection[str] | None = None) -> list[dict[str, float | None]]:
    """Score one system. Every question needs exactly one prediction, failures included."""
    counts = Counter(p.case_id for p in preds)
    ids = [c.case_id for c in cases]
    if counts != Counter(ids):
        diff = sorted((set(ids) ^ set(counts)) | {i for i, n in counts.items() if n > 1})
        raise ValueError(f"Predictions must cover each question exactly once; problems: {diff[:5]} ({len(diff)} in total)")
    for p in preds:
        if not set(p.cited) <= set(p.retrieved):
            raise ValueError(f"{p.case_id}: cites a passage that was not retrieved")
        if corpus is not None and not all(d in corpus for d in p.retrieved):
            raise ValueError(f"{p.case_id}: retrieved an unknown passage ID")
    return [score_case(c, p) for c, p in zip(cases, _in_order(cases, preds), strict=True)]


class Analysis:
    """Cluster bootstrap and cluster sign-flip tests, sharing one set of random draws across systems."""

    def __init__(self, cases: list[EvalCase], n_boot: int = N_BOOT, n_perm: int = N_PERM) -> None:
        strata = sorted({c.metadata["stratum"] for c in cases})
        clusters = {k: i for i, k in enumerate(dict.fromkeys(c.metadata["cluster_id"] for c in cases))}
        self.strata = strata
        self.s = np.array([strata.index(c.metadata["stratum"]) for c in cases])
        self.k = np.array([clusters[c.metadata["cluster_id"]] for c in cases])
        self.n_clusters, self.n_perm = len(clusters), n_perm
        self.counts = self._table(np.ones(len(cases)))
        rng = np.random.default_rng(SEED)
        # Resample clusters inside groups that touch the same strata, so no stratum becomes empty
        groups: dict[tuple[bool, ...], list[int]] = {}
        for i, row in enumerate(self.counts > 0):
            groups.setdefault(tuple(row.tolist()), []).append(i)
        self.weights = np.zeros((n_boot, self.n_clusters))
        for members in groups.values():
            self.weights[:, members] = rng.multinomial(len(members), [1 / len(members)] * len(members), size=n_boot)
        self.boot_n = self.weights @ self.counts
        self.signs = rng.integers(0, 2, size=(n_perm, self.n_clusters), dtype=np.int8) * 2.0 - 1.0

    def _table(self, values: Any) -> Any:
        t = np.zeros((self.n_clusters, len(self.strata)))
        np.add.at(t, (self.k, self.s), values)
        return t

    def primary(self, values: Any) -> float:
        return float((self._table(values).sum(0) / self.counts.sum(0)).mean())

    def ci(self, values: Any) -> tuple[float, float]:
        boot = ((self.weights @ self._table(values)) / self.boot_n).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return float(lo), float(hi)

    def p_value(self, diff: Any) -> float:
        per_cluster = (self._table(diff) / self.counts.sum(0)).sum(1) / len(self.strata)
        observed = abs(per_cluster.sum())
        if not np.any(per_cluster):
            return 1.0
        extreme = int((np.abs(self.signs @ per_cluster) >= observed - 1e-12).sum())
        return (extreme + 1) / (self.n_perm + 1)


def _in_order(cases: list[EvalCase], preds: list[Prediction]) -> list[Prediction]:
    by_id = {p.case_id: p for p in preds}
    return [by_id[c.case_id] for c in cases]


def leaderboard(cases: list[EvalCase], systems: dict[str, list[Prediction]], corpus: Collection[str] | None = None, **kw: Any) -> dict[str, Any]:
    """Score all systems and test every pair on the primary score, with one Holm family."""
    analysis = Analysis(cases, **kw)
    scored = {name: score_system(cases, preds, corpus) for name, preds in sorted(systems.items())}
    strata = [c.metadata["stratum"] for c in cases]
    suspect = {c.case_id for preds in systems.values() for c, p in zip(cases, _in_order(cases, preds), strict=True) if gives_withheld_answer(c, p)}

    def primary_without_suspects(values: Any) -> float:
        kept: dict[str, list[float]] = {s: [] for s in analysis.strata}
        for c, s, v in zip(cases, strata, values, strict=True):
            if c.case_id not in suspect:
                kept[s].append(float(v))
        return round(sum(sum(v) / len(v) if v else 0.0 for v in kept.values()) / len(kept), 4)

    def mean(rows: list[dict[str, Any]], key: str, stratum: str | None = None) -> float | None:
        vals = [r[key] for r, s in zip(rows, strata, strict=True) if r.get(key) is not None and (stratum == s or (stratum is None and s != "unanswerable"))]
        return round(sum(vals) / len(vals), 4) if vals else None

    rows = []
    for name, res in scored.items():
        values = np.array([r["score"] for r in res], dtype=float)
        lo, hi = analysis.ci(values)
        rows.append({
            "system": name, "primary": round(analysis.primary(values), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "primary_without_suspects": primary_without_suspects(values),
            "strata": {s: mean(res, "score", s) for s in analysis.strata},
            "multihop_exact": mean(res, "exact", "multihop"), "over_abstention": mean(res, "abstained"),
            **{k: mean(res, k) for k in ("recall_at_5", "ndcg_at_5", "evidence_precision", "evidence_recall", "evidence_f1")},
            "errors": sum(p.error is not None for p in systems[name]),
        })
    rows.sort(key=lambda r: (-r["primary"], r["system"]))
    pairs = []
    for a, b in itertools.combinations([r["system"] for r in rows], 2):
        diff = np.array([x["score"] - y["score"] for x, y in zip(scored[a], scored[b], strict=True)], dtype=float)
        lo, hi = analysis.ci(diff)
        pairs.append({"a": a, "b": b, "diff": round(analysis.primary(diff), 4), "ci95": [round(lo, 4), round(hi, 4)], "p": analysis.p_value(diff)})
    for pair, adj in zip(pairs, _holm_adjust([p["p"] for p in pairs]), strict=True):
        pair["p_holm"], pair["significant"] = round(adj, 6), adj < 0.05
        pair["p"] = round(pair["p"], 6)
    return {"n_questions": len(cases), "n_clusters": analysis.n_clusters, "suspect_unanswerable": len(suspect), "systems": rows, "pairs": pairs}


def render_leaderboard(board: dict[str, Any]) -> str:
    strata = list(board["systems"][0]["strata"])
    head = ["System", "Primary score (95% CI)", *strata, "Recall@5", "nDCG@5", "Evidence F1", "Over-abstention", "Errors"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in board["systems"]:
        cells = [r["system"], f"{r['primary']:.3f} ({r['ci95'][0]:.3f} to {r['ci95'][1]:.3f})", *(f"{r['strata'][s]:.3f}" for s in strata)]
        cells += [f"{r[k]:.3f}" for k in ("recall_at_5", "ndcg_at_5", "evidence_f1", "over_abstention")] + [str(r["errors"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "", "The intervals below are for one pair at a time and are not corrected for the number of pairs. \"Different?\" uses the Holm-corrected p-value, "
        "so an interval can leave out 0 while the answer is \"not shown\". Both describe these saved answers on these questions, not new runs of the models.",
    ]
    lines += ["", "| Pair | Difference (95% CI) | Holm p | Different? |", "| --- | --- | --- | --- |"]
    for p in board["pairs"]:
        lines.append(f"| {p['a']} - {p['b']} | {p['diff']:+.3f} ({p['ci95'][0]:+.3f} to {p['ci95'][1]:+.3f}) | {p['p_holm']:.4f} | {'yes' if p['significant'] else 'not shown'} |")
    lines += [
        "", "## Check of the unanswerable questions", "",
        f"Systems with passages gave the withheld answer to {board['suspect_unanswerable']} unanswerable questions. "
        "The corpus may still support that answer, or the model remembered it. The table leaves these questions out. No person has checked the labels.",
        "", "| System | Primary score | Without these questions |", "| --- | --- | --- |",
    ]
    lines += [f"| {r['system']} | {r['primary']:.3f} | {r['primary_without_suspects']:.3f} |" for r in board["systems"]]
    return "\n".join(lines) + "\n"

"""Compare automatic checks with published human labels. A weak result is published, never hidden or tuned away."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np

from rageval.bench.score import token_f1
from rageval.metrics.citations import split_sentences
from rageval.metrics.entailment import LexicalOverlapProxyBackend

GATE = 0.70  # lower end of the 95% interval of balanced accuracy needed to leave "experimental"
PINS = {
    "ragtruth": ("ParticleMedia/RAGTruth", "c103204b9ce28d6bbad859304bf30de72b8ed8fe", "MIT"),
    "expertqa": ("chaitanyamalaviya/ExpertQA", "1aa7ba81bd4c083c12ef1aa2fee338f6cb60fa87", "MIT"),
    "evouna": ("wangcunxiang/QA-Eval", "90007d39d4ef0720984f80d56a586c66d6241e70", "Apache-2.0"),
}
Item = dict[str, Any]  # premise, claim, label (1 = problem present), cluster, split


def fetch(name: str, path: str) -> str:
    repo, rev, _ = PINS[name]
    with urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/{rev}/{path}", timeout=300) as r:
        return r.read().decode("utf-8")


def _half(key: str) -> str:
    return "dev" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2 else "test"


def ragtruth_items(responses: list[dict[str, Any]], sources: list[dict[str, Any]]) -> list[Item]:
    """Answer level. Label 1 = annotators marked at least one unsupported span."""
    src = {s["source_id"]: s for s in sources}
    items = []
    for r in responses:
        if r["quality"] != "good":
            continue
        info = src[r["source_id"]]["source_info"]
        premise = info if isinstance(info, str) else info.get("passages") or json.dumps(info, ensure_ascii=False)
        items.append({"premise": premise, "claim": r["response"], "label": int(bool(r["labels"])), "cluster": r["source_id"], "split": "dev" if r["split"] == "train" else "test"})
    return items


def expertqa_items(rows: list[dict[str, Any]]) -> list[Item]:
    """Claim level. Label 1 = the expert did not mark the cited passages as complete support."""
    items = []
    for r in rows:
        for answer in r["answers"].values():
            for c in answer["claims"]:
                passages = [e.split("\n", 1)[1].strip() for e in c.get("evidence") or [] if "\n" in e]
                if c.get("support") in {"Complete", "Partial", "Incomplete"} and any(passages):
                    items.append({"premise": "\n".join(passages), "claim": c["claim_string"], "label": int(c["support"] != "Complete"), "cluster": r["question"], "split": _half(r["question"])})
    return items


def evouna_items(rows: list[dict[str, Any]]) -> list[Item]:
    """Answer correctness. Label 1 = the annotator judged the answer wrong."""
    items = []
    for r in rows:
        for key in [k for k in r if k.startswith("judge_")]:
            if r["improper"] or not isinstance(r[key], bool):
                continue
            system = key.removeprefix("judge_")
            items.append({"premise": r["golden_answer"], "claim": r[f"answer_{system}"] or "", "label": int(not r[key]), "cluster": r["question"], "split": _half(r["question"]), "system": system})
    return items


def lexical_risk(premise: str, claim: str) -> float:
    backend = LexicalOverlapProxyBackend()
    sents = split_sentences(claim) or [claim]
    return 1 - sum(backend.entails(s, premise) is True for s in sents) / len(sents)


def f1_risk(gold: str, answer: str) -> float:
    return 1 - max(token_f1(answer, g) for g in gold.split("/"))


def nli_risk(model_name: str, revision: str) -> Callable[[str, str], float]:
    """Highest risk over sentences; a sentence is supported by its best 200-word window."""
    from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

    from rageval.bench.baselines import windows

    model = CrossEncoder(model_name, revision=revision)
    idx = next(int(i) for i, label in model.config.id2label.items() if "entail" in label.lower())

    def risk(premise: str, claim: str) -> float:
        wins, sents = windows(premise), split_sentences(claim) or [claim]
        logits = np.asarray(model.predict([(w, s) for s in sents for w in wins], apply_softmax=True))
        return float(1 - logits[:, idx].reshape(len(sents), len(wins)).max(1).min())

    return risk


def balanced_accuracy(y: Any, flag: Any) -> float:
    return float((flag[y == 1].mean() + (~flag[y == 0]).mean()) / 2)


def auroc(y: Any, score: Any) -> float:
    pos, neg = score[y == 1], np.sort(score[y == 0])
    below = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    return float(below.sum() / (2 * len(pos) * len(neg)))


def evaluate(items: list[Item], risk: Callable[[str, str], float], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Choose the threshold on dev, report once on test with a cluster bootstrap."""
    y = np.array([i["label"] for i in items])
    score = np.array([risk(i["premise"], i["claim"]) for i in items])
    dev = np.array([i["split"] == "dev" for i in items])
    # Midpoints keep the threshold away from observed values
    vals = np.unique(score[dev])
    if len(vals) > 200:
        vals = np.unique(np.quantile(score[dev], np.linspace(0, 1, 200)))
    cuts = (vals[1:] + vals[:-1]) / 2 if len(vals) > 1 else vals
    threshold = max(cuts.tolist(), key=lambda t: balanced_accuracy(y[dev], score[dev] > t))
    yt, st = y[~dev], score[~dev]
    flag = st > threshold
    members = defaultdict(list)
    for i, c in enumerate(i["cluster"] for i in items if i["split"] == "test"):
        members[c].append(i)
    groups = [np.array(m) for m in members.values()]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        if 0 < yt[idx].sum() < len(idx):
            boot.append(balanced_accuracy(yt[idx], flag[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    tp = int((flag & (yt == 1)).sum())
    return {
        "n_dev": int(dev.sum()), "n_test": len(yt), "n_test_clusters": len(groups), "prevalence_test": round(float(yt.mean()), 4), "threshold": float(threshold),
        "balanced_accuracy": round(balanced_accuracy(yt, flag), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "precision": round(tp / max(1, int(flag.sum())), 4), "recall": round(tp / max(1, int((yt == 1).sum())), 4), "auroc": round(auroc(yt, st), 4),
        "passes_gate": bool(lo >= GATE),
    }


def render(results: list[dict[str, Any]]) -> str:
    head = ["Task", "Method", "Test items", "Balanced accuracy (95% CI)", "Precision", "Recall", "AUROC", f"Interval above {GATE}"]
    table = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in results:
        acc = f"{r['balanced_accuracy']:.3f} ({r['ci95'][0]:.3f} to {r['ci95'][1]:.3f})"
        cells = [r["task"], r["method"], r["n_test"], acc, r["precision"], r["recall"], r["auroc"], "yes" if r["passes_gate"] else "no"]
        table.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(table) + "\n"

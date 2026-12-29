"""Build the v1 dataset and corpus from pinned public sources. Text is rebuilt locally, never committed."""

from __future__ import annotations

import hashlib
import json
import random
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rageval.datasets.loader import compute_file_sha256, load_dataset, save_frozen_dataset
from rageval.schemas import EvalCase

SEED = 20261222
SOURCES = {
    "musique": {"repo": "dgslibisey/MuSiQue", "config": None, "splits": ["validation"], "revision": "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321", "license": "CC-BY-4.0"},
    "pubmedqa": {"repo": "qiaojin/PubMedQA", "config": "pqa_labeled", "splits": ["train"], "revision": "9001f2853fb87cab8d220904e0de81ac6973b318", "license": "MIT"},
    "finqa": {"repo": "G4KMU/t2-ragbench", "config": "FinQA", "splits": ["test", "dev", "train"], "revision": "adf7fe1541ac37351ce1142544d8e3b43010ed92", "license": "CC-BY-4.0"},
}
# stratum -> source -> {split: questions}
SIZES = {
    "multihop": {"musique": {"test": 250, "dev": 50}},
    "yesno": {"pubmedqa": {"test": 200, "dev": 40}},
    "numeric": {"finqa": {"test": 200, "dev": 40}},
    "unanswerable": {"musique": {"test": 90, "dev": 18}, "finqa": {"test": 60, "dev": 12}},
}
STRATA = tuple(SIZES)
MAX_PER_COMPANY = 4  # unanswerable questions about one withheld company
MAX_LEAKS = 3  # other passages that may contain the answer text of a withheld question
_PRINTED_RE = re.compile(r"(-?)\$?\s*(-?)(\d[\d,]*(?:\.\d+)?|\.\d+)\s*(%?)")


def printed_value(text: str | None) -> tuple[float, float, bool] | None:
    """Parse a printed gold number into `(value, size of its last digit, is_percent)`."""
    m = _PRINTED_RE.fullmatch((text or "").strip())
    if not m:
        return None
    digits = m.group(3).replace(",", "")
    scale = 0.01 if m.group(4) else 1.0
    step = 10.0 ** -len(digits.partition(".")[2]) * scale
    value = float(digits) * scale * (-1 if m.group(1) or m.group(2) else 1)
    return value, step, bool(m.group(4))


def _case_id(stratum: str, source: str, source_id: str) -> str:
    """Opaque: a readable ID would tell a system which questions have no answer."""
    return "v1-" + hashlib.sha256(f"{SEED}:{stratum}:{source}:{source_id}".encode()).hexdigest()[:16]


def _doc_id(source: str, text: str) -> str:
    return f"{source}-{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def _candidates(rows: dict[str, Iterable[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Turn raw rows into uniform candidates and a text store `{doc_id: text}`."""
    docs: dict[str, str] = {}
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def add(source: str, text: str) -> str:
        did = _doc_id(source, text)
        docs[did] = text
        return did

    for r in rows["musique"]:
        paras = [(p, add("musique", f"{p['title']}\n{p['paragraph_text']}")) for p in r["paragraphs"]]
        gold = sorted({d for p, d in paras if p["is_supporting"]})
        if not r["answerable"] or len(gold) < 2:
            continue
        out["musique"].append({
            "id": r["id"], "question": r["question"], "answers": [r["answer"], *r["answer_aliases"]],
            "gold": gold, "docs": sorted({d for _, d in paras}),
            # single-hop question IDs are shared between MuSiQue questions, so they also mark relatedness
            "keys": {*gold, *(f"hop:{h}" for h in r["id"].split("__")[-1].split("_"))}, "extra": {},
        })
    for r in rows["pubmedqa"]:
        did = add("pubmedqa", "\n".join(r["context"]["contexts"]))
        out["pubmedqa"].append({
            "id": str(r["pubid"]), "question": r["question"], "answers": [r["final_decision"]],
            "gold": [did], "docs": [did], "keys": {did}, "extra": {},
        })
    for r in rows["finqa"]:
        did = add("finqa", "\n".join([
            f"{r['company_name']} ({r['company_symbol']}), annual report {r['report_year']}, page {r['page_number']}",
            r["pre_text"], r["table"], r["post_text"],
        ]))
        base = {"id": r["id"], "question": r["question"], "gold": [did], "docs": [did], "keys": {did}}
        printed = printed_value(r["original_answer"])
        try:
            exact = float(r["program_answer"])
        except (TypeError, ValueError):
            exact = None
        # Drop yes/no items and items whose two published answers disagree (e.g. 705.25 against 704.25)
        # and percentage questions whose gold answer has no percent sign, because the unit is unclear
        usable = printed is not None and (printed[2] or "percent" not in r["question"].lower()) and exact is not None and abs(exact - printed[0]) <= printed[1]
        out["finqa"].append({
            **base, "answers": [r["original_answer"]] if usable else [],
            "extra": {"gold_value": exact, "gold_printed": printed[0], "gold_is_percent": printed[2]} if usable else {},
            "company": f"company:{r['company_symbol']}",
        })
    for source in out:
        out[source].sort(key=lambda c: c["id"])
        random.Random(f"{SEED}:{source}").shuffle(out[source])
    # Whole companies are withheld, so their questions sit together
    first = {}
    for i, c in enumerate(out["finqa"]):
        first.setdefault(c["company"], i)
    docs_of_company: dict[str, set[str]] = defaultdict(set)
    for c in out["finqa"]:
        docs_of_company[c["company"]].update(c["gold"])
    for c in out["finqa"]:
        c["order"], c["withhold"] = first[c["company"]], docs_of_company[c["company"]]
    return dict(out), docs


def _clusters(chosen: list[dict[str, Any]]) -> None:
    """Union questions that share a gold document or a single-hop question."""
    parent = list(range(len(chosen)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[str, int] = {}
    for i, c in enumerate(chosen):
        for key in sorted(c["keys"]):
            parent[find(i)] = find(owner.setdefault(key, i))
    for i, c in enumerate(chosen):
        c["cluster"] = chosen[find(i)]["id"]


def build_cases(
    rows: dict[str, Iterable[dict[str, Any]]], sizes: dict[str, Any] = SIZES
) -> tuple[list[EvalCase], dict[str, str], dict[str, Any]]:
    """Return `(cases, corpus, stats)`. The same rows always give the same result."""
    pool, docs = _candidates(rows)
    used_ids: set[str] = set()
    split_of_key: dict[str, str] = {}
    withheld: set[str] = set()
    needed: set[str] = set()
    chosen: list[dict[str, Any]] = []
    per_company: dict[str, int] = defaultdict(int)
    corpus_ids: set[str] = {d for s in ("pubmedqa", "finqa") for c in pool[s] for d in c["docs"]}
    musique_lower = {d: t.lower() for d, t in docs.items() if d.startswith("musique")}

    def evidence(c: dict[str, Any], source: str) -> set[str] | None:
        """Every passage to withhold so that the question has no answer, or `None` if there are too many."""
        if source == "finqa":  # later reports repeat earlier figures, so the whole company goes
            return c["withhold"]
        answers = [a.lower() for a in c["answers"]]
        leaks = {d for d, t in musique_lower.items() if any(a in t for a in answers)}
        return leaks | set(c["gold"]) if len(leaks - set(c["gold"])) <= MAX_LEAKS else None

    def take(stratum: str, source: str, split: str, want: int) -> None:
        got = 0
        # First pass: only questions unrelated to any chosen one. Second pass: related ones, same split only.
        whole_company = stratum == "unanswerable" and source == "finqa"
        order = sorted(pool[source], key=lambda c: c["order"]) if whole_company else pool[source]
        for related_ok in (True,) if whole_company else (False, True):
            for c in order:
                if got == want:
                    return
                gold = set(c["gold"])
                if c["id"] in used_ids or not c["answers"]:
                    continue
                keys = {*c["keys"], c["company"]} if whole_company else c["keys"]
                if whole_company and per_company[c["company"]] == MAX_PER_COMPANY:
                    continue
                seen = {split_of_key[k] for k in keys if k in split_of_key}
                if seen and (not related_ok or seen != {split}):
                    continue
                if stratum == "unanswerable":
                    remove = evidence(c, source)
                    if remove is None or remove & needed:
                        continue
                    withheld.update(remove)
                elif gold & withheld:
                    continue
                else:
                    needed.update(gold)
                if whole_company:
                    per_company[c["company"]] += 1
                used_ids.add(c["id"])
                split_of_key.update(dict.fromkeys(keys, split))
                chosen.append({**c, "keys": keys, "stratum": stratum, "source": source, "split": split})
                got += 1
        if got == want:
            return
        raise ValueError(f"{stratum}/{source}/{split}: only {got} of {want} questions available")

    # Unanswerable first: they have the strictest conditions
    for stratum in sorted(sizes, key=lambda s: s != "unanswerable"):
        for source, splits in sizes[stratum].items():
            for split, want in splits.items():
                take(stratum, source, split, want)
    for c in chosen:
        corpus_ids.update(c["docs"])
    corpus = {d: docs[d] for d in sorted(corpus_ids - withheld)}

    _clusters(chosen)
    cases = []
    for c in sorted(chosen, key=lambda c: (c["split"], c["stratum"], c["id"])):
        unanswerable = c["stratum"] == "unanswerable"
        cases.append(EvalCase(
            case_id=_case_id(c["stratum"], c["source"], c["id"]), question=c["question"],
            track="negative_rejection" if unanswerable else "standard",
            reference_answer=None if unanswerable else c["answers"][0],
            qrels={} if unanswerable else dict.fromkeys(c["gold"], 1.0),
            metadata={
                "stratum": c["stratum"], "split": c["split"], "source": c["source"], "source_id": c["id"],
                "cluster_id": c["cluster"], "unanswerable": unanswerable,
                "answers": [] if unanswerable else c["answers"],
                **({"withheld": {"answers": c["answers"], **c["extra"]}} if unanswerable else c["extra"]),
            },
        ))
    cases.sort(key=lambda c: (c.metadata["split"], c.case_id))  # file order must not reveal the stratum either
    per_cluster = defaultdict(int)
    for c in cases:
        per_cluster[c.metadata["cluster_id"]] += 1
    stats = {
        "cases": len(cases), "corpus_docs": len(corpus), "clusters": len(per_cluster),
        "largest_cluster": max(per_cluster.values()), "withheld_docs": len(withheld),
    }
    return cases, corpus, stats


def fetch_rows() -> dict[str, list[dict[str, Any]]]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    return {
        name: [dict(r) for split in s["splits"] for r in load_dataset(s["repo"], s["config"], split=split, revision=s["revision"])]
        for name, s in SOURCES.items()
    }


def write_build(cases: list[EvalCase], corpus: dict[str, str], stats: dict[str, Any], data_dir: Path, bench_dir: Path) -> dict[str, Any]:
    """Write text to `data_dir` (git-ignored) and the text-free manifest to `bench_dir` (committed)."""
    bench_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = bench_dir / "manifest.json"
    with tempfile.TemporaryDirectory(dir=data_dir) as tmp_name:  # nothing is replaced until the hashes agree
        tmp = Path(tmp_name)
        digests = {}
        for split in ("dev", "test"):
            _, digests[f"{split}.jsonl"] = save_frozen_dataset([c for c in cases if c.metadata["split"] == split], tmp / f"{split}.jsonl")
            questions = tmp / f"questions_{split}.jsonl"  # the only question file a system may read
            questions.write_bytes("".join(json.dumps({"case_id": c.case_id, "question": c.question}, ensure_ascii=False) + "\n" for c in cases if c.metadata["split"] == split).encode())
            digests[questions.name] = compute_file_sha256(questions)
        with open(tmp / "corpus.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps({"doc_id": d, "text": t}, ensure_ascii=False) + "\n" for d, t in sorted(corpus.items()))
        digests["corpus.jsonl"] = compute_file_sha256(tmp / "corpus.jsonl")
        if path.exists() and (old := json.loads(path.read_text(encoding="utf-8")))["sha256"] != digests:
            raise ValueError(f"Rebuilt data differs from the frozen manifest: {old['sha256']} != {digests}")
        for file in tmp.iterdir():
            file.replace(data_dir / file.name)
    manifest = {
        "version": "1.0", "seed": SEED, "sources": SOURCES, "stats": stats, "sha256": digests,
        "counts": {f"{st}/{sp}": sum(c.metadata["stratum"] == st and c.metadata["split"] == sp for c in cases) for st in STRATA for sp in ("test", "dev")},
        "case_ids": {sp: [c.case_id for c in cases if c.metadata["split"] == sp] for sp in ("test", "dev")},
    }
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def load_frozen(data_dir: Path, bench_dir: Path, split: str) -> tuple[list[EvalCase], dict[str, str]]:
    """Load one split and the corpus, both checked against the committed manifest."""
    want = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))["sha256"]
    cases, _ = load_dataset(data_dir / f"{split}.jsonl", expected_sha256=want[f"{split}.jsonl"])
    if compute_file_sha256(data_dir / "corpus.jsonl") != want["corpus.jsonl"]:
        raise ValueError("corpus.jsonl differs from the frozen manifest. Run `python -m rageval.bench build`.")
    return cases, load_corpus(data_dir)


def load_corpus(data_dir: Path) -> dict[str, str]:
    with open(data_dir / "corpus.jsonl", encoding="utf-8") as f:
        return {d["doc_id"]: d["text"] for d in map(json.loads, f)}

"""Reference systems for v1. Every system uses the same prompt, passages and answer format."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rageval.judges.base import extract_json_object
from rageval.schemas import EvalCase

TOP_K = 5  # passages shown to the generator
DEPTH = 10  # passages reported for scoring
POOL = 50  # candidates kept for fusion and reranking
MODELS = {
    "dense": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    "rerank": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
    "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "mistral-7b": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71"),
    "qwen3-32b-awq": ("Qwen/Qwen3-32B-AWQ", "0499c3ac83fdef8810b907a23894ba91e95eddd8"),  # 4-bit
}
RETRIEVERS = ("closed_book", "bm25", "dense", "hybrid", "hybrid_rerank", "oracle")
GENERATORS = ("qwen3-8b", "mistral-7b")
OPTIONAL_GENERATORS = ("qwen3-32b-awq",)  # needs more than an L4; the release does not wait for it
SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "maxLength": 1500}, "answerable": {"type": "boolean"},
        "answer": {"type": "string", "maxLength": 200}, "citations": {"type": "array", "items": {"type": "integer"}, "maxItems": 10},
    },
    "required": ["reasoning", "answerable", "answer", "citations"],
}
FORMAT_RULES = """Reply with JSON: {"reasoning": "...", "answerable": true or false, "answer": "...", "citations": [passage numbers]}.
Rules for "answer":
- Give only the short answer: a name, a date, one number, or yes, no or maybe. No sentence.
- For a yes/no research question, answer yes, no or maybe.
- For a calculation, give digits only, in the unit the question asks for, or else the unit of the source table.
  Do not write words such as "million". Use % for percentages and a minus sign for decreases."""
RAG_RULES = """Answer the question using only the numbered passages.
If the passages do not contain the answer, set "answerable" to false and "answer" to "".
List in "citations" every passage you used."""
CLOSED_RULES = """Answer the question from your own knowledge. Leave "citations" empty.
If you do not know the answer, set "answerable" to false and "answer" to ""."""


def build_prompt(question: str, passages: list[str], closed_book: bool = False) -> str:
    if closed_book:
        return f"{CLOSED_RULES}\n{FORMAT_RULES}\n\nQuestion: {question}"
    block = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1)) or "(none found)"
    return f"{RAG_RULES}\n{FORMAT_RULES}\n\nPassages:\n{block}\n\nQuestion: {question}"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def windows(text: str, size: int = 200, stride: int = 160) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - size + stride), stride)]


class Index:
    """200-word windows. A document scores as its best window."""

    def __init__(self, corpus: dict[str, str]) -> None:
        self.corpus = corpus
        self.owner, self.texts = [], []
        for did, text in corpus.items():
            for w in windows(text):
                self.owner.append(did)
                self.texts.append(w)
        self._embeddings: Any = None
        self._lock = threading.Lock()

    def _best(self, scores: dict[int, float]) -> list[str]:
        best: dict[str, float] = {}
        for i, s in scores.items():
            best[self.owner[i]] = max(s, best.get(self.owner[i], -math.inf))
        return sorted(best, key=lambda d: (-best[d], d))[:POOL]

    def bm25(self, query: str, k1: float = 0.9, b: float = 0.4) -> list[str]:
        if not hasattr(self, "_postings"):
            self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
            self._lengths = []
            for i, t in enumerate(self.texts):
                toks = tokenize(t)
                self._lengths.append(len(toks))
                for term, n in Counter(toks).items():
                    self._postings[term].append((i, n))
            self._avg = sum(self._lengths) / len(self._lengths)
        scores: dict[int, float] = defaultdict(float)
        for term in sorted(set(tokenize(query))):  # fixed order, so rounding cannot change near-ties
            posts = self._postings.get(term, [])
            idf = math.log(1 + (len(self.texts) - len(posts) + 0.5) / (len(posts) + 0.5))
            for i, n in posts:
                scores[i] += idf * n * (k1 + 1) / (n + k1 * (1 - b + b * self._lengths[i] / self._avg))
        return self._best(scores)

    def dense(self, query: str) -> list[str]:
        if self._embeddings is None:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            name, rev = MODELS["dense"]
            self._encoder = SentenceTransformer(name, revision=rev)
            self._embeddings = self._encoder.encode(self.texts, normalize_embeddings=True, batch_size=128, show_progress_bar=True)
        q = self._encoder.encode("Represent this sentence for searching relevant passages: " + query, normalize_embeddings=True)
        return self._best(dict(enumerate((self._embeddings @ q).tolist())))

    def hybrid(self, query: str) -> list[str]:
        fused: dict[str, float] = defaultdict(float)
        for ranking in (self.bm25(query), self.dense(query)):
            for rank, did in enumerate(ranking, 1):
                fused[did] += 1 / (60 + rank)
        return sorted(fused, key=lambda d: (-fused[d], d))[:POOL]

    def hybrid_rerank(self, query: str) -> list[str]:
        if not hasattr(self, "_reranker"):
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

            name, rev = MODELS["rerank"]
            self._reranker = CrossEncoder(name, revision=rev)
        pairs = [(did, w) for did in self.hybrid(query) for w in windows(self.corpus[did])]
        best: dict[str, float] = {}
        for (did, _), s in zip(pairs, self._reranker.predict([(query, w) for _, w in pairs]), strict=True):
            best[did] = max(float(s), best.get(did, -math.inf))
        return sorted(best, key=lambda d: (-best[d], d))

    def search(self, retriever: str, case: EvalCase) -> list[str]:
        if retriever == "closed_book":
            return []
        with self._lock:  # indexes load lazily and the models are not thread-safe
            ranked = getattr(self, "bm25" if retriever == "oracle" else retriever)(case.question)
        if retriever == "oracle":  # gold passages first; an unanswerable question has none
            gold = sorted(case.qrels)
            ranked = gold + [d for d in ranked if d not in case.qrels]
        return ranked[:DEPTH]


def http_generator(base_url: str, model: str, extra: dict[str, Any] | None = None) -> Callable[[str], str]:
    """Any OpenAI-compatible server with `response_format: json_schema` (vLLM, Ollama)."""

    def generate(prompt: str) -> str:
        payload = {
            "model": model, "temperature": 0, "seed": 0, "max_tokens": 1024, "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": SCHEMA}}, **(extra or {}),
        }
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            return str(json.load(resp)["choices"][0]["message"]["content"])

    return generate


def answer_case(case: EvalCase, index: Index, retriever: str, generate: Callable[[str], str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    retrieved = index.search(retriever, case)
    t1 = time.perf_counter()
    shown = retrieved[:TOP_K]
    row: dict[str, Any] = {"case_id": case.case_id, "answer": "", "answerable": False, "retrieved": retrieved, "cited": [], "error": None}
    for attempt in range(2):
        try:
            data = extract_json_object(generate(build_prompt(case.question, [index.corpus[d] for d in shown], retriever == "closed_book")))
            if not isinstance(data["answerable"], bool):
                raise ValueError("'answerable' is not true or false")
            if not isinstance(data["answer"], str) or not isinstance(data["citations"], list):
                raise ValueError("'answer' is not text or 'citations' is not a list")
            cited = [shown[i - 1] for i in dict.fromkeys(data["citations"]) if isinstance(i, int) and 1 <= i <= len(shown)]
            row.update(answer=data["answer"] if data["answerable"] else "", answerable=data["answerable"], cited=cited, error=None)
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 400:  # server trouble must stop the run, not become a wrong answer
                raise
            row["error"] = "HTTP 400 (for example, prompt too long)"
        except (ValueError, KeyError, TypeError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:200] + f" (attempt {attempt + 1})"
    row["retrieval_ms"], row["generation_ms"] = round((t1 - t0) * 1000, 1), round((time.perf_counter() - t1) * 1000, 1)
    return row


def run_system(name: str, cases: list[EvalCase], index: Index, retriever: str, generate: Callable[[str], str], out_dir: Path, info: dict[str, Any], workers: int = 16) -> Path:
    """Write `predictions.jsonl` (no source text) and `system.json`. Resumes after an interruption."""
    out = out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "predictions.jsonl"
    config, config_path = json.dumps({"system": name, "retriever": retriever, **info}, indent=1) + "\n", out / "system.json"
    if path.exists() and (not config_path.exists() or config_path.read_text(encoding="utf-8") != config):
        raise ValueError(f"{out} holds answers from another configuration. Finish it with the same settings or move it away.")
    config_path.write_text(config, encoding="utf-8")
    done = {json.loads(line)["case_id"] for line in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    todo = [c for c in cases if c.case_id not in done]
    with open(path, "a", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(workers) as pool:
        for row in pool.map(lambda c: answer_case(c, index, retriever, generate), todo):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    return path


def always_abstain(cases: list[EvalCase], out_dir: Path) -> Path:
    """Floor for the primary score: 0.25 by construction."""
    out = out_dir / "always_abstain"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "predictions.jsonl"
    path.write_text("".join(json.dumps({"case_id": c.case_id, "answer": "", "answerable": False, "retrieved": [], "cited": [], "error": None}) + "\n" for c in cases), encoding="utf-8")
    (out / "system.json").write_text(json.dumps({"system": "always_abstain", "retriever": None, "generator": None}, indent=1) + "\n", encoding="utf-8")
    return path

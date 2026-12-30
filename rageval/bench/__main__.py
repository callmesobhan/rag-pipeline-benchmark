"""`python -m rageval.bench build | run | validate | score | speed`."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from rageval.bench import baselines, build, speed, validate
from rageval.bench.score import Prediction, leaderboard, render_leaderboard
from rageval.metrics.entailment import NLI_MODEL, NLI_REVISION

DATA = Path("benchmark/data")  # git-ignored: third-party text
BENCH = Path("benchmark/v1")  # committed: IDs, hashes, predictions and scores


def load_predictions(root: Path) -> dict[str, list[Prediction]]:
    return {
        p.parent.name: [Prediction.from_dict(json.loads(line)) for line in p.read_text(encoding="utf-8").splitlines()]
        for p in sorted(root.glob("*/predictions.jsonl"))
    }


def _run(args: argparse.Namespace) -> None:
    gpu = speed.reference_gpu()
    cases, corpus = build.load_frozen(DATA, BENCH, args.split)
    out = BENCH / "results" if args.split == "test" else DATA / "dev_results"
    baselines.always_abstain(cases, out)
    index = baselines.Index(corpus)
    model, revision = baselines.MODELS[args.generator]
    generate = _generator(args)
    prompt_sha = hashlib.sha256(baselines.build_prompt("Q", ["P"]).encode()).hexdigest()
    for r in args.retrievers:
        info = {
            "generator": model, "generator_revision": revision, "prompt_sha256": prompt_sha, "top_k": baselines.TOP_K,
            "retrieval_models": {k: baselines.MODELS[k] for k in ("dense", "rerank")}, "served_name": args.served_name or model, "server": args.server, "hardware": args.hardware, "gpu": gpu, "workers": 16,
        }
        print(baselines.run_system(f"{r}__{args.generator}", cases, index, r, generate, out, info))


def _validate(_: argparse.Namespace) -> None:
    def lines(name: str, path: str) -> list[dict]:
        return [json.loads(x) for x in validate.fetch(name, path).splitlines()]

    rag = validate.ragtruth_items(lines("ragtruth", "dataset/response.jsonl"), lines("ragtruth", "dataset/source_info.jsonl"))
    dev = sorted((i for i in rag if i["split"] == "dev"), key=lambda i: hashlib.sha256(i["claim"].encode()).hexdigest())
    rag = dev[:1000] + [i for i in rag if i["split"] == "test"]
    expert = validate.expertqa_items(lines("expertqa", "data/r2_compiled_anon.jsonl"))
    evouna = [i for f in ("NQ", "TQ") for i in validate.evouna_items(json.loads(validate.fetch("evouna", f"EVOUNA/{f}.json")))]
    nli_model = (NLI_MODEL, NLI_REVISION)
    nli = validate.nli_risk(*nli_model)
    jobs: list[tuple[str, list, str, Callable[[str, str], float]]] = [
        ("faithfulness_ragtruth", rag, "lexical_overlap", validate.lexical_risk),
        ("faithfulness_ragtruth", rag, "nli_deberta_v3_base", nli),
        ("citation_support_expertqa", expert, "lexical_overlap", validate.lexical_risk),
        ("citation_support_expertqa", expert, "nli_deberta_v3_base", nli),
        ("correctness_evouna_all", evouna, "token_f1", validate.f1_risk),
        ("correctness_evouna_short", [i for i in evouna if i["system"] == "fid"], "token_f1", validate.f1_risk),
    ]
    results = [{"task": task, "method": name, **validate.evaluate(items, fn)} for task, items, name, fn in jobs]
    out = {"pins": validate.PINS, "models": {"nli_deberta_v3_base": nli_model}, "gate": validate.GATE, "results": results}
    (BENCH / "validation.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    (BENCH / "VALIDATION.md").write_text(validate.render(results), encoding="utf-8")
    print(validate.render(results))


def _generator(args: argparse.Namespace) -> Callable[[str], str]:
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.generator.startswith("qwen3") else {}
    return baselines.http_generator(args.base_url, args.served_name or baselines.MODELS[args.generator][0], extra)


def _speed(args: argparse.Namespace) -> None:
    gpu = speed.reference_gpu() if args.generator else None
    cases, corpus = build.load_frozen(DATA, BENCH, "dev")
    rows = speed.measure_generation(cases, corpus, _generator(args)) if args.generator else speed.measure_retrieval(cases, corpus)
    out = BENCH / "speed"
    out.mkdir(parents=True, exist_ok=True)
    data = {"hardware": args.hardware, "server": args.server, "gpu": gpu, "rows": rows}
    if not args.generator:
        data["sampling"] = "id_hash"
    (out / f"{args.generator or 'retrieval'}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    (BENCH / "SPEED.md").write_text(speed.render(out), encoding="utf-8")
    print(speed.render(out))


def _score(args: argparse.Namespace) -> None:
    cases, corpus = build.load_frozen(DATA, BENCH, args.split)
    root = BENCH if args.split == "test" else DATA
    board = leaderboard(cases, load_predictions(root / ("results" if args.split == "test" else "dev_results")), corpus)
    (root / "leaderboard.json").write_text(json.dumps(board, indent=1) + "\n", encoding="utf-8")
    (root / "LEADERBOARD.md").write_text(render_leaderboard(board), encoding="utf-8")
    print(render_leaderboard(board))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rageval.bench", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(fn=lambda _: print(json.dumps(build.write_build(*build.build_cases(build.fetch_rows()), DATA, BENCH)["stats"])))
    run = sub.add_parser("run")
    run.add_argument("--split", choices=["dev", "test"], default="dev")
    run.add_argument("--generator", choices=baselines.GENERATORS + baselines.OPTIONAL_GENERATORS, required=True)
    run.add_argument("--retrievers", nargs="+", choices=baselines.RETRIEVERS, default=list(baselines.RETRIEVERS))
    run.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run.add_argument("--served-name")
    run.add_argument("--server", required=True, help="for example 'vllm 0.12.0'")
    run.add_argument("--hardware", required=True, help="for example 'NVIDIA L4 24 GB'")
    run.set_defaults(fn=_run)
    fast = sub.add_parser("speed", help="with --generator: the model server; without: retrieval")
    fast.add_argument("--generator", choices=baselines.GENERATORS + baselines.OPTIONAL_GENERATORS)
    fast.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    fast.add_argument("--served-name")
    fast.add_argument("--server", default="none")
    fast.add_argument("--hardware", required=True)
    fast.set_defaults(fn=_speed)
    sub.add_parser("validate").set_defaults(fn=_validate)
    score = sub.add_parser("score")
    score.add_argument("--split", choices=["dev", "test"], default="test")
    score.set_defaults(fn=_score)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

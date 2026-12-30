"""Gate for v1. Prints every open problem at once.

Without options it checks the local files. `--published` also checks CI on main and the public release.
It cannot rerun the models: answers, validation numbers and timings are checked for completeness and consistency.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rageval.bench import baselines, build, speed, validate  # noqa: E402
from rageval.bench.__main__ import load_predictions  # noqa: E402
from rageval.bench.score import leaderboard, render_leaderboard  # noqa: E402

BENCH, DATA = ROOT / "benchmark/v1", ROOT / "benchmark/data"
HIGH_ERROR_RATE = 0.05
VERSION = "1.0.2"  # the software release. The benchmark data and scores stay version 1
problems: list[str] = []
notices: list[str] = []  # valid but surprising results: publish them with an explanation


def generators() -> tuple[str, ...]:
    """The required generators, and each optional one with test or speed files. Those must then be complete."""
    started = {p.name.partition("__")[2] for p in (BENCH / "results").glob("*__*")} | {p.stem for p in (BENCH / "speed").glob("*.json")}
    return baselines.GENERATORS + tuple(g for g in baselines.OPTIONAL_GENERATORS if g in started)


def need(ok: object, message: str) -> None:
    if not ok:
        problems.append(message)


def step(name: str, fn: Callable[[], None]) -> None:
    before = len(problems)
    try:
        fn()
    except Exception as exc:  # one broken part must not hide the others
        problems.append(f"{name}: {type(exc).__name__}: {exc}")
    print(f"{'ok  ' if len(problems) == before else 'FAIL'} {name}", flush=True)


def command(*cmd: str) -> None:
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    need(run.returncode == 0, f"`{' '.join(cmd[1:])}` failed:\n{(run.stdout + run.stderr)[-600:]}")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def kit() -> None:
    for line in (ROOT / "tools/KIT.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        actual = hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        need(actual == digest, f"{name} differs from the frozen kit")


def data() -> None:
    manifest = json.loads((BENCH / "manifest.json").read_text(encoding="utf-8"))
    need(manifest["sources"] == build.SOURCES, "manifest: source pins differ")
    want = {f"{s}/{split}": sum(src.get(split, 0) for src in srcs.values()) for s, srcs in build.SIZES.items() for split in ("test", "dev")}
    need(manifest["counts"] == want, f"manifest: question counts {manifest['counts']}, expected {want}")
    for name, digest in manifest["sha256"].items():
        path = DATA / name
        need(path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"benchmark/data/{name} is missing or differs from the manifest")


def results() -> None:
    cases, corpus = build.load_frozen(DATA, BENCH, "test")
    systems = load_predictions(BENCH / "results")
    expected = {"always_abstain", *(f"{r}__{g}" for r in baselines.RETRIEVERS for g in generators())}
    need(set(systems) >= expected, f"results: missing systems {sorted(expected - set(systems))}")
    notices.extend(f"This release has no results for the optional model {g}" for g in baselines.OPTIONAL_GENERATORS if g not in generators())
    for name, preds in systems.items():
        info = json.loads((BENCH / "results" / name / "system.json").read_text(encoding="utf-8"))
        errors = sum(p.error is not None for p in preds)
        if errors > HIGH_ERROR_RATE * len(cases):
            notices.append(f"{name}: {errors} failed answers. They score 0")
        if name in expected - {"always_abstain"}:
            need((info["generator"], info["generator_revision"]) == baselines.MODELS[name.split("__")[1]], f"{name}: wrong model or revision")
            need(info.get("hardware") and info.get("server"), f"{name}: hardware or server is missing")
            need(speed.gpu_type(info.get("gpu")), f"{name}: made on {info.get('gpu')}, not on one of {speed.GPUS}")
    board = leaderboard(cases, systems, corpus)
    need(json.loads((BENCH / "leaderboard.json").read_text(encoding="utf-8")) == json.loads(json.dumps(board)), "leaderboard.json is not what the predictions give")
    table = render_leaderboard(board)
    need((BENCH / "LEADERBOARD.md").read_text(encoding="utf-8") == table, "LEADERBOARD.md is out of date")
    if board["suspect_unanswerable"]:
        notices.append(f"{board['suspect_unanswerable']} unanswerable questions may have an answer in the corpus. See the last table of LEADERBOARD.md")
    row = {r["system"]: r for r in board["systems"]}
    need(row["always_abstain"]["primary"] == 0.25, "always_abstain must score 0.25")
    for g in generators():
        oracle, closed = row[f"oracle__{g}"], row[f"closed_book__{g}"]
        need(oracle["recall_at_5"] == 1.0 and closed["recall_at_5"] == 0.0, f"{g}: oracle recall must be 1 and closed-book recall 0")
        if oracle["primary"] <= closed["primary"]:
            notices.append(f"{g}: the right passages did not raise the primary score above closed book")


def validation() -> None:
    v = json.loads((BENCH / "validation.json").read_text(encoding="utf-8"))
    need(v["pins"] == json.loads(json.dumps(validate.PINS)), "validation: source pins differ")
    done = {(r["task"], r["method"]) for r in v["results"]}
    want = {(t, m) for t in ("faithfulness_ragtruth", "citation_support_expertqa") for m in ("lexical_overlap", "nli_deberta_v3_base")}
    want |= {("correctness_evouna_all", "token_f1"), ("correctness_evouna_short", "token_f1")}
    need(done >= want, f"validation: missing {sorted(want - done)}")
    for r in v["results"]:  # a weak result is fine; a wrong or missing one is not
        need(r["passes_gate"] == (r["ci95"][0] >= validate.GATE), f"validation: gate flag is wrong for {r['task']}/{r['method']}")
        need(r["n_test"] >= 200 and r["n_dev"] >= 200, f"validation: too few items for {r['task']}/{r['method']}")
    need((BENCH / "VALIDATION.md").read_text(encoding="utf-8") == validate.render(v["results"]), "VALIDATION.md does not match validation.json")


def speeds() -> None:
    folder = BENCH / "speed"
    rows = json.loads((folder / "retrieval.json").read_text(encoding="utf-8"))["rows"]
    total = json.loads((BENCH / "manifest.json").read_text(encoding="utf-8"))["stats"]["corpus_docs"]
    grid = [(s, round(total * f)) for f in speed.FRACTIONS for s in speed.SEARCHERS]
    need([(r["retriever"], r["documents"]) for r in rows] == grid, "speed: retrieval measurements are incomplete")
    used: set[str] = set()
    for g in generators():
        info = json.loads((folder / f"{g}.json").read_text(encoding="utf-8"))
        rows = info["rows"]
        need(speed.gpu_type(info.get("gpu")), f"speed: {g} was measured on {info.get('gpu')}, not on one of {speed.GPUS}")
        runs = [json.loads((BENCH / "results" / f"{x}__{g}" / "system.json").read_text(encoding="utf-8")).get("gpu") for x in baselines.RETRIEVERS]
        types = {str(x) for x in [info.get("gpu"), *runs]}  # full names: an A100 has 40 or 80 GB
        need(len(types) == 1, f"{g}: answers and speed come from different GPUs {sorted(types)}")
        used |= types
        need([(r["parallel_requests"], r["answers"]) for r in rows] == [(w, speed.N_QUERIES) for w in speed.WORKERS], f"speed: {g} measurements are incomplete")
    if len(used) > 1:
        notices.append(f"GPUs used: {sorted(used)}. Do not compare generation speeds between them")
    need((BENCH / "SPEED.md").read_text(encoding="utf-8") == speed.render(folder), "SPEED.md does not match the measurements")


def gh(*args: str) -> object:
    return json.loads(subprocess.run(["gh", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout)


def zenodo_record(number: str) -> str:
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{number}", timeout=30) as reply:
        return reply.read().decode()


def published() -> None:
    git("fetch", "--tags", "origin", "main")
    head = git("rev-parse", "HEAD").strip()
    need(git("rev-parse", "origin/main").strip() == head, "this checkout is not the public main")
    runs = gh("run", "list", "--workflow", "ci.yml", "--branch", "main", "--commit", head, "--json", "status,conclusion")
    need(runs and runs[0]["conclusion"] == "success", "CI has not passed on this commit of main")
    release = gh("release", "view", f"v{VERSION}", "--json", "isDraft,isPrerelease")
    need(not release["isDraft"] and not release["isPrerelease"], f"release v{VERSION} is a draft or pre-release")
    tag = git("rev-list", "-n", "1", f"v{VERSION}").strip()
    need(git("merge-base", tag, head).strip() == tag, f"tag v{VERSION} is not on main")
    # Zenodo gives the DOI after the release, so these two files may be newer than the tag
    later = set(git("diff", "--name-only", tag, head).split()) - {"README.md", "CITATION.cff"}
    need(not later, f"changed since v{VERSION}: {sorted(later)}")
    repo = gh("repo", "view", "--json", "visibility,nameWithOwner")
    need(repo["visibility"] == "PUBLIC", "the repository is not public")
    dois = [set(re.findall(r"10\.5281/zenodo\.(\d+)", (ROOT / f).read_text(encoding="utf-8"))) for f in ("README.md", "CITATION.cff")]
    need(dois[0] and dois[0] == dois[1], "README.md and CITATION.cff must give the same Zenodo DOI")
    for number in sorted(dois[0] | dois[1]):
        need(f"{repo['nameWithOwner']}/tree/v{VERSION}" in zenodo_record(number), f"Zenodo record {number} is not release v{VERSION} of this repository")


def documents() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for link in ("docs/BENCHMARK_V1.md", "docs/DATA_CARD_V1.md", "benchmark/v1/LEADERBOARD.md", "benchmark/v1/VALIDATION.md", "benchmark/v1/SPEED.md"):
        need(link in readme, f"README does not link {link}")
        need((ROOT / link).exists(), f"{link} is missing")
    need("not peer reviewed" in readme, "README must say 'not peer reviewed' until a paper is accepted")
    version = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    cited = re.search(r'^version: "?([^"\n]+)', (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M)
    need(version and cited and version[1] == cited[1] == VERSION, f"pyproject.toml and CITATION.cff must both say {VERSION}")


def repository() -> None:
    need(not git("ls-files", "benchmark/data"), "benchmark/data must not be committed")
    need(not git("status", "--porcelain"), "there are uncommitted changes")


def main() -> int:
    py = sys.executable
    step("frozen kit", kit)
    step("lint", lambda: command(py, "-m", "ruff", "check", "rageval", "tests", "tools"))
    step("tests", lambda: command(py, "-m", "pytest", "-q"))
    step("planted bugs", lambda: command(py, "tools/mutation_check.py"))
    step("data", data)
    step("baseline results", results)
    step("validation against human labels", validation)
    step("speed", speeds)
    step("documents", documents)
    step("repository", repository)
    is_public = "--published" in sys.argv[1:]
    if is_public:
        step("publication", published)
    if notices:
        print("\nPut these results in the release notes:\n" + "\n".join(f"- {n}" for n in notices))
    if problems:
        print(f"\nBENCHMARK STATUS: NOT READY ({len(problems)} open)")
        print("\n".join(f"{i}. {p}" for i, p in enumerate(problems, 1)))
        return 1
    print("\nBENCHMARK STATUS: " + ("PUBLISHED" if is_public else "LOCAL CHECKS PASSED, READY TO PUBLISH"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Command line entry point.

    python -m eval.cli run     --models sarvam/sarvam-105b,sarvam/glm5.3
    python -m eval.cli run     --models mock            # no API key needed
    python -m eval.cli score   --runs results/runs.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .report import render
from .runner import load_runs, run_matrix, save_runs
from .scoring import aggregate, score_run
from .tasks import LANGUAGES, load_tasks


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def cmd_run(args: argparse.Namespace) -> int:
    _load_dotenv()
    tasks = load_tasks(args.tasks)

    languages = args.languages.split(",") if args.languages else list(LANGUAGES)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    completion_fn = None
    if models == ["mock"]:
        from .mock import MockModel

        completion_fn = MockModel(args.tasks)
    elif not os.environ.get("SARVAM_API_KEY"):
        print(
            "SARVAM_API_KEY is not set. Put it in .env or export it, or run "
            "with --models mock.",
            file=sys.stderr,
        )
        return 2

    if args.limit:
        tasks = tasks[: args.limit]

    total = len(tasks) * len(languages) * len(models)
    print(
        f"{len(tasks)} tasks x {len(languages)} languages x {len(models)} models "
        f"= {total} runs",
        file=sys.stderr,
    )

    records = run_matrix(
        tasks,
        languages,
        models,
        thinking=args.thinking,
        completion_fn=completion_fn,
        workers=args.workers,
        api_base=args.api_base,
        requests_per_minute=args.rpm,
        max_retries=args.max_retries,
    )
    save_runs(records, args.out)
    print(f"wrote {len(records)} runs to {args.out}", file=sys.stderr)

    failed = [r for r in records if r.api_error]
    if failed:
        print(
            f"\n{len(failed)} of {len(records)} runs failed with an API error.",
            file=sys.stderr,
        )
        # One line per distinct error beats scrolling through LiteLLM's
        # traceback for every single failed call.
        seen: set[str] = set()
        for record in failed:
            short = (record.api_error or "").splitlines()[0][:300]
            if short not in seen:
                seen.add(short)
                print(f"  - {short}", file=sys.stderr)
        if len(failed) == len(records):
            print(
                "\nEvery run failed, so the report below is empty. Fix the error "
                "above and re-run; nothing was charged for failed calls.",
                file=sys.stderr,
            )

    return cmd_score(
        argparse.Namespace(
            runs=args.out, out=args.report, json_out=args.json_out, thinking=args.thinking
        )
    )


def cmd_score(args: argparse.Namespace) -> int:
    runs = load_runs(args.runs)

    # Each run carries the expectation that was in force when it ran. When an
    # expectation turns out to be wrong, re-reading the task file lets the
    # saved transcripts be re-scored against the corrected one, for free. The
    # whole reason scoring is a pure function over transcripts.
    if getattr(args, "tasks", None):
        tasks = {t["id"]: t for t in load_tasks(args.tasks)}
        changed = 0
        for run in runs:
            task = tasks.get(run["task_id"])
            if task is None:
                continue
            if task.get("expect", {}) != run.get("expected_args"):
                changed += 1
            run["expected_args"] = task.get("expect", {})
            run["expected_tool"] = task["tool"]
        print(
            f"re-scored against {args.tasks}; {changed} runs had a changed "
            f"expectation",
            file=sys.stderr,
        )

    scored = [score_run(r) for r in runs]
    agg = aggregate(scored)

    meta = {
        "runs": len(runs),
        "thinking mode": "on" if getattr(args, "thinking", False) else "off",
    }
    markdown = render(agg, meta)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(markdown)
    print(f"wrote report to {args.out}", file=sys.stderr)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"aggregate": agg, "runs": scored}, fh, indent=2, ensure_ascii=False)
        print(f"wrote scores to {args.json_out}", file=sys.stderr)

    print(markdown)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Print raw transcripts, so a surprising number can be checked by eye.

    A metric is only worth reporting if you have looked at the runs behind
    it. In particular, a high "no tool call" rate can mean the model
    declined, or it can mean the harness failed to parse a call that was
    actually there.
    """
    runs = load_runs(args.runs)

    if args.model:
        runs = [r for r in runs if r["model"] == args.model]
    if args.language:
        runs = [r for r in runs if r["language"] == args.language]

    if args.filter == "no-call":
        runs = [r for r in runs if not r["tool_calls"] and not r["api_error"]]
    elif args.filter == "wrong-tool":
        runs = [
            r
            for r in runs
            if r["tool_calls"] and r["tool_calls"][0]["name"] != r["expected_tool"]
        ]
    elif args.filter == "bad-args":
        runs = [
            r
            for r in runs
            if r["tool_calls"]
            and not score_run(r)["args_correct"]
            and score_run(r)["tool_selected"]
        ]
    elif args.filter == "errors":
        runs = [r for r in runs if r["api_error"]]

    if not runs:
        print("no runs matched", file=sys.stderr)
        return 0

    print(f"{len(runs)} matching runs; showing {min(args.n, len(runs))}\n")
    for run in runs[: args.n]:
        print("=" * 72)
        print(f"{run['task_id']}  [{run['language']}]  {run['model']}")
        print(f"expected : {run['expected_tool']}({json.dumps(run['expected_args'], ensure_ascii=False)})")
        print(f"prompt   : {run['prompt']}")
        if run["api_error"]:
            print(f"API ERROR: {run['api_error']}")
        for call in run["tool_calls"]:
            print(f"called   : {call['name']}({call['raw_arguments']})")
            print(f"  result : {json.dumps(call['result'], ensure_ascii=False)[:200]}")
        if not run["tool_calls"]:
            print("called   : (no tool call)")
        if run["final_text"]:
            print(f"said     : {run['final_text'][:600]}")
        print()
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Per-task failure report across one or more runs files."""
    from .compare import render as render_comparison

    runs: list[dict] = []
    for path in args.runs:
        runs.extend(load_runs(path))

    tasks = load_tasks(args.tasks)
    markdown = render_comparison(runs, tasks, title=args.title)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(markdown)
    print(f"wrote {args.out} from {len(runs)} runs", file=sys.stderr)
    print(markdown)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the matrix and score it")
    run.add_argument(
        "--models",
        default="sarvam/sarvam-105b",
        help="comma separated LiteLLM model ids, or 'mock'",
    )
    run.add_argument("--languages", default="", help="default: en,hi,hi_latn")
    run.add_argument("--tasks", default="data/tasks.yaml")
    run.add_argument("--out", default="results/runs.jsonl")
    run.add_argument("--report", default="results/RESULTS.md")
    run.add_argument("--json-out", dest="json_out", default="results/scores.json")
    run.add_argument("--workers", type=int, default=3)
    run.add_argument(
        "--rpm",
        type=int,
        default=40,
        help=(
            "requests per minute ceiling. Sarvam's free plan allows 60 and "
            "penalises bursts, so the default leaves headroom."
        ),
    )
    run.add_argument(
        "--max-retries",
        dest="max_retries",
        type=int,
        default=5,
        help="retries with backoff on a 429 before giving up on a run",
    )
    run.add_argument(
        "--limit",
        type=int,
        default=0,
        help="only run the first N tasks, for a cheap pilot",
    )
    run.add_argument(
        "--api-base",
        dest="api_base",
        default=None,
        help=(
            "override the Sarvam base URL, e.g. https://api.sarvam.ai/v1 . "
            "By default sarvam-105b uses /v1 and the open-weight models /v2."
        ),
    )
    run.add_argument(
        "--thinking",
        action="store_true",
        help="enable reasoning_effort, Sarvam's hybrid thinking mode",
    )
    run.set_defaults(func=cmd_run)

    score = sub.add_parser("score", help="re-score an existing runs file")
    score.add_argument("--runs", default="results/runs.jsonl")
    score.add_argument("--out", default="results/RESULTS.md")
    score.add_argument("--json-out", dest="json_out", default="results/scores.json")
    score.add_argument(
        "--tasks",
        default="",
        help=(
            "re-read expectations from this task file instead of using the "
            "ones recorded in the runs. Use after correcting an expectation."
        ),
    )
    score.set_defaults(func=cmd_score, thinking=False)

    inspect = sub.add_parser("inspect", help="print raw transcripts for eyeballing")
    inspect.add_argument("--runs", default="results/runs.jsonl")
    inspect.add_argument("--model", default="", help="e.g. sarvam/sarvam-105b")
    inspect.add_argument("--language", default="", help="en, hi or hi_latn")
    inspect.add_argument(
        "--filter",
        default="no-call",
        choices=["no-call", "wrong-tool", "bad-args", "errors", "all"],
    )
    inspect.add_argument("-n", type=int, default=3, help="how many to print")
    inspect.set_defaults(func=cmd_inspect)

    compare = sub.add_parser(
        "compare", help="per-task failure report across models"
    )
    compare.add_argument("--runs", nargs="+", required=True)
    compare.add_argument("--tasks", default="data/tasks_hard.yaml")
    compare.add_argument("--out", default="results/FAILURE_REPORT.md")
    compare.add_argument("--title", default="Failure report")
    compare.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

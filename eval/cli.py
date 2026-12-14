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
    run.add_argument("--workers", type=int, default=4)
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
    score.set_defaults(func=cmd_score, thinking=False)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

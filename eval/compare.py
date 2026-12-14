"""Cross-model failure report.

The aggregate tables say how often each model was right. This says which
tasks each one got wrong, in which language, and exactly which argument
came back different — which is the only form in which a result is useful
to someone who might fix it.

Pure function over saved transcripts. No API calls.
"""

from __future__ import annotations

from typing import Any

from .scoring import arg_diffs, score_run

LANG_ORDER = ("en", "hi", "hi_latn")
LANG_SHORT = {"en": "en", "hi": "hi", "hi_latn": "hi-latn"}


def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, str):
        return value
    return str(value)


def build(
    runs: list[dict[str, Any]], tasks: list[dict[str, Any]]
) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
    """Index every run by (task, language, model) with its score and diffs."""
    models = sorted({r["model"] for r in runs})
    index: dict[str, dict[str, dict[str, Any]]] = {}

    task_by_id = {t["id"]: t for t in tasks}

    for run in runs:
        scored = score_run(run)
        calls = run.get("tool_calls") or []
        target = next(
            (c for c in calls if c["name"] == run["expected_tool"]), None
        )
        actual = (target or {}).get("arguments") or {}

        diffs: list[dict[str, Any]] = []
        if not scored["args_correct"] and not run.get("api_error"):
            if target is None:
                diffs = [
                    {
                        "path": "(tool)",
                        "expected": run["expected_tool"],
                        "actual": calls[0]["name"] if calls else "(no call)",
                    }
                ]
            else:
                diffs = arg_diffs(run.get("expected_args") or {}, actual)

        index.setdefault(run["task_id"], {}).setdefault(run["model"], {})[
            run["language"]
        ] = {
            "ok": scored["args_correct"] and scored["tool_selected"],
            "api_error": run.get("api_error"),
            "diffs": diffs,
            "prompt": run["prompt"],
            "task": task_by_id.get(run["task_id"]),
        }

    return models, index


def render(
    runs: list[dict[str, Any]], tasks: list[dict[str, Any]], title: str = "Failure report"
) -> str:
    models, index = build(runs, tasks)
    task_ids = [t["id"] for t in tasks if t["id"] in index]

    out: list[str] = [f"# {title}", ""]
    out.append(
        "Per-task results and every mismatched argument. `✓` means the right "
        "tool with every expected argument correct. Generated from saved "
        "transcripts; no API calls."
    )
    out.append("")

    # ------------------------------------------------------------- grid ---
    out.extend(["## Pass / fail by task", ""])
    header = "| Task |" + "".join(
        f" {m.split('/')[-1]} {LANG_SHORT[l]} |" for m in models for l in LANG_ORDER
    )
    sep = "| --- |" + " :---: |" * (len(models) * len(LANG_ORDER))
    out.extend([header, sep])

    for tid in task_ids:
        cells = []
        for model in models:
            for lang in LANG_ORDER:
                cell = index[tid].get(model, {}).get(lang)
                if cell is None:
                    cells.append("·")
                elif cell["api_error"]:
                    cells.append("!")
                else:
                    cells.append("✓" if cell["ok"] else "**✗**")
        out.append(f"| `{tid}` |" + "".join(f" {c} |" for c in cells))
    out.append("")

    # --------------------------------------------------------- failures ---
    out.extend(["## Every failure in detail", ""])

    any_failure = False
    for tid in task_ids:
        rows = []
        for model in models:
            for lang in LANG_ORDER:
                cell = index[tid].get(model, {}).get(lang)
                if cell and not cell["ok"]:
                    rows.append((model, lang, cell))
        if not rows:
            continue
        any_failure = True

        task = rows[0][2]["task"]
        out.append(f"### `{tid}`")
        out.append("")
        if task:
            out.append(f"**Hindi prompt:** {task['prompts']['hi']}")
            out.append("")
            out.append(f"**Hinglish prompt:** {task['prompts']['hi_latn']}")
            out.append("")
        out.append("| Model | Language | Field | Expected | Model returned |")
        out.append("| --- | --- | --- | --- | --- |")
        for model, lang, cell in rows:
            if cell["api_error"]:
                out.append(
                    f"| `{model.split('/')[-1]}` | {LANG_SHORT[lang]} | — | — | "
                    f"API error |"
                )
                continue
            for d in cell["diffs"] or [{"path": "?", "expected": "?", "actual": "?"}]:
                out.append(
                    f"| `{model.split('/')[-1]}` | {LANG_SHORT[lang]} | "
                    f"`{d['path']}` | `{_fmt(d['expected'])}` | "
                    f"**`{_fmt(d['actual'])}`** |"
                )
        out.append("")

    if not any_failure:
        out.append("_No failures._")
        out.append("")

    # ---------------------------------------------------------- summary ---
    out.extend(["## Failures by language", ""])
    out.append("| Model | " + " | ".join(LANG_SHORT[l] for l in LANG_ORDER) + " | total |")
    out.append("| --- |" + " ---: |" * (len(LANG_ORDER) + 1))
    for model in models:
        counts = []
        for lang in LANG_ORDER:
            n = sum(
                1
                for tid in task_ids
                if (c := index[tid].get(model, {}).get(lang)) and not c["ok"]
            )
            counts.append(n)
        out.append(
            f"| `{model.split('/')[-1]}` | "
            + " | ".join(str(c) for c in counts)
            + f" | {sum(counts)} |"
        )
    out.append("")

    return "\n".join(out)

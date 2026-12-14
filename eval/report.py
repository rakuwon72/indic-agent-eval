"""Markdown report generation.

One table per thing worth knowing, and nothing else. The headline table is
model x language, because the whole question this harness exists to answer is
whether tool calling degrades when the user stops writing in English.
"""

from __future__ import annotations

from typing import Any

LANG_LABELS = {
    "en": "English",
    "hi": "Hindi (Devanagari)",
    "hi_latn": "Hinglish (romanised)",
}

METRIC_LABELS = {
    "tool_selected": "Tool selected",
    "args_correct": "Args correct",
    "schema_valid": "Schema valid",
    "recovered": "Error recovery",
    "looped": "Hit turn cap",
    "no_call": "No tool call",
}


def _cell(value: float | None) -> str:
    return "–" if value is None else f"{value:.1f}%"


def _overall_table(agg: dict[str, Any]) -> list[str]:
    lines = [
        "| Model | n | API errors | Tool selected | Args correct | Schema valid | Error recovery | Hit turn cap | No tool call |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in agg["models"]:
        s = agg["by_model"][model]
        lines.append(
            f"| `{model}` | {s['n']} | {s['api_errors']} | {_cell(s['tool_selected'])} | "
            f"{_cell(s['args_correct'])} | {_cell(s['schema_valid'])} | "
            f"{_cell(s['recovered'])} | {_cell(s['looped'])} | {_cell(s['no_call'])} |"
        )
    return lines


def _error_warning(agg: dict[str, Any]) -> list[str]:
    """Shout about API errors. A failed call is not a model result."""
    noisy = [
        (m, agg["by_model"][m]["api_errors"], agg["by_model"][m]["n"])
        for m in agg["models"]
        if agg["by_model"][m]["api_errors"]
    ]
    if not noisy:
        return []

    lines = ["> **These numbers are not usable as they stand.**", ">"]
    for model, errors, n in noisy:
        pct = 100.0 * errors / n if n else 0.0
        lines.append(f"> - `{model}`: {errors} of {n} runs ({pct:.1f}%) failed with an API error.")
    lines.extend(
        [
            ">",
            "> A failed call is not a model result. Failed runs score zero on every "
            "metric and inflate the 'No tool call' rate, so any model with errors "
            "here is being understated by an unknown amount. Find out why with:",
            ">",
            "> ```",
            "> python -m eval.cli inspect --runs results/runs.jsonl --filter errors -n 3",
            "> ```",
            "",
        ]
    )
    return lines


def _language_tables(agg: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for metric in ("tool_selected", "args_correct", "schema_valid"):
        lines.append(f"**{METRIC_LABELS[metric]}, by language**")
        lines.append("")
        header = "| Model | " + " | ".join(
            LANG_LABELS.get(l, l) for l in agg["languages"]
        ) + " |"
        sep = "| --- |" + " ---: |" * len(agg["languages"])
        lines.extend([header, sep])
        for model in agg["models"]:
            cells = [
                _cell(agg["by_model_language"][model][lang][metric])
                for lang in agg["languages"]
            ]
            lines.append(f"| `{model}` | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def _arg_shape_table(agg: dict[str, Any]) -> list[str]:
    lines = [
        "| Model | Flat args, correct | Nested args, correct | Drop |",
        "| --- | ---: | ---: | ---: |",
    ]
    for model in agg["models"]:
        flat = agg["by_arg_shape"][model]["flat"]["args_correct"]
        nested = agg["by_arg_shape"][model]["nested"]["args_correct"]
        if flat is None or nested is None:
            drop = "–"
        else:
            drop = f"{flat - nested:+.1f} pts"
        lines.append(f"| `{model}` | {_cell(flat)} | {_cell(nested)} | {drop} |")
    return lines


def _token_table(agg: dict[str, Any]) -> list[str]:
    lines = [
        "| Model | Input tokens | Output tokens | of which reasoning | Tokens per run |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for model in agg["models"]:
        s = agg["by_model"][model]
        total = s["prompt_tokens"] + s["completion_tokens"]
        per_run = total / s["n"] if s["n"] else 0
        lines.append(
            f"| `{model}` | {s['prompt_tokens']:,} | {s['completion_tokens']:,} | "
            f"{s['reasoning_tokens']:,} | {per_run:,.0f} |"
        )
    return lines


def render(agg: dict[str, Any], meta: dict[str, Any] | None = None) -> str:
    meta = meta or {}
    out: list[str] = ["# Results", ""]

    if meta:
        bits = ", ".join(f"{k}: {v}" for k, v in meta.items())
        out.extend([f"_{bits}_", ""])

    out.extend(_error_warning(agg))

    out.extend(["## Overall", ""])
    out.extend(_overall_table(agg))
    out.append("")

    out.extend(["## By language", ""])
    out.extend(_language_tables(agg))

    has_tokens = any(
        agg["by_model"][m]["prompt_tokens"] or agg["by_model"][m]["completion_tokens"]
        for m in agg["models"]
    )
    out.extend(["## Token usage", ""])
    if has_tokens:
        out.append(
            "Reasoning tokens are billed as output tokens, so a "
            "visible-reasoning model can cost several times what its input "
            "size suggests."
        )
        out.append("")
        out.extend(_token_table(agg))
    else:
        out.append(
            "_Not recorded for these runs._ Token usage was added after they "
            "were collected; re-run to populate it."
        )
    out.append("")

    out.extend(["## By argument shape", ""])
    out.append(
        "Nested-argument tools are `search_scheme` and `book_appointment`. "
        "A large drop here means the model handles the request fine but "
        "cannot hold the object structure together."
    )
    out.append("")
    out.extend(_arg_shape_table(agg))
    out.append("")

    return "\n".join(out)

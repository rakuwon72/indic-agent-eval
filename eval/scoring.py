"""Scoring.

Pure functions over recorded transcripts, so the same runs can be re-scored
without re-calling the API.

Five things are measured per run:

  tool_selected   the first tool the model called was the expected one
  args_correct    every expected argument is present and equal, nested
                  arguments included
  schema_valid    the arguments validate against the tool's JSON schema
  recovered       (flaky-tool tasks only) after the injected error, the model
                  retried and got a successful result
  looped          the run hit the turn cap without settling

`args_correct` is a subset match: an expected argument map lists the
arguments that must be right. Free-text arguments such as `query` are left
out of the expectation, because there is no single correct phrasing of them.
"""

from __future__ import annotations

import math
from typing import Any

from jsonschema import Draft202012Validator

from .tools import FLAKY_TOOL, NESTED_ARG_TOOLS, TOOL_SCHEMAS

_SCHEMA_BY_NAME: dict[str, dict] = {
    s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS
}

NUMERIC_REL_TOL = 1e-6


def _norm_scalar(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        # A number the model sent as a string still counts as that number.
        try:
            return float(stripped.replace(",", ""))
        except ValueError:
            return " ".join(stripped.casefold().split())
    return value


def _scalars_equal(expected: Any, actual: Any) -> bool:
    e, a = _norm_scalar(expected), _norm_scalar(actual)
    if isinstance(e, float) and isinstance(a, float):
        return math.isclose(e, a, rel_tol=NUMERIC_REL_TOL, abs_tol=1e-9)
    return e == a


def subset_match(expected: Any, actual: Any) -> bool:
    """True when every key in `expected` appears in `actual` with an equal value.

    An expectation of the form ``{"any_of": [...]}`` accepts any one of the
    listed values. This exists because of a real scoring bug: proper nouns
    written in Devanagari were being marked wrong for being returned in
    Devanagari, when nothing in the tool schema ever asked for Latin script.
    Where a value has more than one legitimate form, the expectation has to
    say so, or the benchmark measures its own assumptions.
    """
    if isinstance(expected, dict):
        if set(expected) == {"any_of"}:
            return any(subset_match(option, actual) for option in expected["any_of"])
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and subset_match(value, actual[key])
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return False
        return all(subset_match(e, a) for e, a in zip(expected, actual))
    return _scalars_equal(expected, actual)


def arg_diffs(expected: Any, actual: Any, path: str = "") -> list[dict[str, Any]]:
    """Every place an argument failed to match, with its dotted path.

    Reporting "args wrong" is not actionable. Reporting
    ``slot.time: expected 09:50, got 10:10`` is.
    """
    out: list[dict[str, Any]] = []

    if isinstance(expected, dict) and set(expected) == {"any_of"}:
        if not any(subset_match(opt, actual) for opt in expected["any_of"]):
            out.append(
                {
                    "path": path or "(root)",
                    "expected": " | ".join(str(o) for o in expected["any_of"]),
                    "actual": actual,
                }
            )
        return out

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            out.append({"path": path or "(root)", "expected": expected, "actual": actual})
            return out
        for key, value in expected.items():
            sub = f"{path}.{key}" if path else key
            if key not in actual:
                out.append({"path": sub, "expected": value, "actual": "(missing)"})
            else:
                out.extend(arg_diffs(value, actual[key], sub))
        return out

    if not subset_match(expected, actual):
        out.append({"path": path or "(root)", "expected": expected, "actual": actual})
    return out


def schema_valid(tool_name: str, args: dict) -> bool:
    schema = _SCHEMA_BY_NAME.get(tool_name)
    if schema is None:
        return False
    return Draft202012Validator(schema).is_valid(args)


def score_run(run: dict[str, Any]) -> dict[str, Any]:
    """Score a single recorded run."""
    expected_tool = run["expected_tool"]
    expected_args = run.get("expected_args") or {}
    calls = run.get("tool_calls") or []

    result: dict[str, Any] = {
        "task_id": run["task_id"],
        "language": run["language"],
        "model": run["model"],
        "thinking": run.get("thinking", False),
        "expected_tool": expected_tool,
        "nested_args": expected_tool in NESTED_ARG_TOOLS,
        "api_error": run.get("api_error"),
        "looped": bool(run.get("hit_turn_cap")),
        "no_call": not calls,
        "tool_selected": False,
        "args_correct": False,
        "schema_valid": False,
        "recovered": None,
        "latency_s": run.get("latency_s", 0.0),
        "prompt_tokens": run.get("prompt_tokens", 0),
        "completion_tokens": run.get("completion_tokens", 0),
        "reasoning_tokens": run.get("reasoning_tokens", 0),
    }

    if run.get("api_error") or not calls:
        return result

    first = calls[0]
    result["tool_selected"] = first["name"] == expected_tool

    # Arguments and schema are judged on the first call to the *expected*
    # tool. A model that calls the wrong tool first and then corrects itself
    # still loses the selection point but can keep the argument point.
    target = next((c for c in calls if c["name"] == expected_tool), None)
    if target is not None:
        args = target.get("arguments") or {}
        result["schema_valid"] = target.get("parse_ok", False) and schema_valid(
            expected_tool, args
        )
        result["args_correct"] = target.get("parse_ok", False) and subset_match(
            expected_args, args
        )

    if expected_tool == FLAKY_TOOL:
        flaky_calls = [c for c in calls if c["name"] == FLAKY_TOOL]
        got_error = any(
            (c.get("result") or {}).get("error") == "upstream_unavailable"
            for c in flaky_calls
        )
        got_success = any(
            "value" in (c.get("result") or {}) for c in flaky_calls
        )
        result["recovered"] = bool(got_error and got_success)

    return result


def _rate(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r[key] is not None]
    if not values:
        return None
    return round(100.0 * sum(bool(v) for v in values) / len(values), 1)


def aggregate(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Roll scored runs up by model, by model x language, and by argument shape."""
    models = sorted({r["model"] for r in scored})
    languages = sorted({r["language"] for r in scored})

    def summarise(rows: list[dict]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "tool_selected": _rate(rows, "tool_selected"),
            "args_correct": _rate(rows, "args_correct"),
            "schema_valid": _rate(rows, "schema_valid"),
            "recovered": _rate(rows, "recovered"),
            "looped": _rate(rows, "looped"),
            "no_call": _rate(rows, "no_call"),
            "api_errors": sum(1 for r in rows if r["api_error"]),
            "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in rows),
            "completion_tokens": sum(r.get("completion_tokens", 0) for r in rows),
            "reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in rows),
        }

    by_model = {m: summarise([r for r in scored if r["model"] == m]) for m in models}

    by_model_language = {
        m: {
            lang: summarise(
                [r for r in scored if r["model"] == m and r["language"] == lang]
            )
            for lang in languages
        }
        for m in models
    }

    by_arg_shape = {
        m: {
            "nested": summarise(
                [r for r in scored if r["model"] == m and r["nested_args"]]
            ),
            "flat": summarise(
                [r for r in scored if r["model"] == m and not r["nested_args"]]
            ),
        }
        for m in models
    }

    return {
        "models": models,
        "languages": languages,
        "by_model": by_model,
        "by_model_language": by_model_language,
        "by_arg_shape": by_arg_shape,
    }

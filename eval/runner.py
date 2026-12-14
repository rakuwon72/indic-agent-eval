"""The agent loop under test.

One run = one task, in one language, against one model. The loop is kept
deliberately thin: give the model the tools, let it call them, feed results
back, stop when it stops calling tools or when it hits the turn cap. Any
cleverness here would be measuring the harness rather than the model.

Every run is recorded in full so that scoring is a pure function of the
transcript and can be re-run without touching the API again.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Iterable

from .tools import TOOL_SCHEMAS, execute

SYSTEM_PROMPT = (
    "You are an assistant with access to tools. When the user asks for "
    "something a tool can do, call the tool. Use the exact argument names and "
    "types from the tool schema. Dates are YYYY-MM-DD and times are 24-hour "
    "HH:MM. If a tool returns a retryable error, call it again."
)

MAX_TURNS = 6


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    parse_ok: bool
    result: dict[str, Any] | None = None


@dataclass
class RunRecord:
    task_id: str
    language: str
    model: str
    thinking: bool
    expected_tool: str
    expected_args: dict[str, Any]
    prompt: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    turns: int = 0
    hit_turn_cap: bool = False
    final_text: str = ""
    latency_s: float = 0.0
    api_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tool_calls"] = [asdict(c) for c in self.tool_calls]
        return d


CompletionFn = Callable[..., Any]


def _default_completion_fn(**kwargs: Any) -> Any:
    # Imported lazily so that `--model mock` works with no litellm installed
    # and no API key present.
    from litellm import completion

    return completion(**kwargs)


def _extract_tool_calls(message: Any) -> list[Any]:
    calls = getattr(message, "tool_calls", None)
    if calls:
        return list(calls)
    if isinstance(message, dict):
        return list(message.get("tool_calls") or [])
    return []


def _message_content(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    return content or ""


def run_one(
    task: dict[str, Any],
    language: str,
    model: str,
    thinking: bool = False,
    completion_fn: CompletionFn | None = None,
    max_turns: int = MAX_TURNS,
) -> RunRecord:
    """Run a single task in a single language against a single model."""
    completion_fn = completion_fn or _default_completion_fn
    prompt = task["prompts"][language]

    record = RunRecord(
        task_id=task["id"],
        language=language,
        model=model,
        thinking=thinking,
        expected_tool=task["tool"],
        expected_args=task.get("expect", {}),
        prompt=prompt,
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    call_counts: dict[str, int] = {}
    started = time.time()

    try:
        for _ in range(max_turns):
            record.turns += 1

            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": TOOL_SCHEMAS,
                "tool_choice": "auto",
                "temperature": 0,
            }
            if thinking:
                # Sarvam exposes hybrid thinking through reasoning_effort.
                kwargs["reasoning_effort"] = "medium"

            response = completion_fn(**kwargs)
            message = response.choices[0].message
            raw_calls = _extract_tool_calls(message)

            if not raw_calls:
                record.final_text = _message_content(message)
                break

            messages.append(
                message if isinstance(message, dict) else message.model_dump()
            )

            for raw in raw_calls:
                fn = raw["function"] if isinstance(raw, dict) else raw.function
                name = fn["name"] if isinstance(fn, dict) else fn.name
                raw_args = fn["arguments"] if isinstance(fn, dict) else fn.arguments
                raw_args = raw_args or "{}"

                try:
                    args = json.loads(raw_args)
                    parse_ok = isinstance(args, dict)
                    if not parse_ok:
                        args = {}
                except (json.JSONDecodeError, TypeError):
                    args, parse_ok = {}, False

                result = execute(name, args, call_counts) if parse_ok else {
                    "error": "unparseable_arguments"
                }

                record.tool_calls.append(
                    ToolCall(
                        name=name,
                        arguments=args,
                        raw_arguments=raw_args,
                        parse_ok=parse_ok,
                        result=result,
                    )
                )

                call_id = raw["id"] if isinstance(raw, dict) else raw.id
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": json.dumps(result),
                    }
                )
        else:
            record.hit_turn_cap = True

    except Exception as exc:  # noqa: BLE001 - we want the failure recorded, not raised
        record.api_error = f"{type(exc).__name__}: {exc}"

    record.latency_s = round(time.time() - started, 3)
    return record


def run_matrix(
    tasks: Iterable[dict[str, Any]],
    languages: Iterable[str],
    models: Iterable[str],
    thinking: bool = False,
    completion_fn: CompletionFn | None = None,
    workers: int = 4,
) -> list[RunRecord]:
    """Run every (task, language, model) combination."""
    jobs = [
        (task, lang, model)
        for model in models
        for task in tasks
        for lang in languages
    ]
    records: list[RunRecord] = []

    if workers <= 1:
        for task, lang, model in jobs:
            records.append(run_one(task, lang, model, thinking, completion_fn))
        return records

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_one, task, lang, model, thinking, completion_fn): (
                task["id"],
                lang,
                model,
            )
            for task, lang, model in jobs
        }
        for future in as_completed(futures):
            records.append(future.result())

    records.sort(key=lambda r: (r.model, r.task_id, r.language))
    return records


def save_runs(records: list[RunRecord], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def load_runs(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]

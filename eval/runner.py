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
import random
import re
import threading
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
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    api_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tool_calls"] = [asdict(c) for c in self.tool_calls]
        return d


CompletionFn = Callable[..., Any]


# Sarvam serves an OpenAI-compatible API. Older LiteLLM builds have no
# built-in `sarvam/` provider and reject the model string outright, so we
# route through the generic OpenAI provider with an explicit base URL. That
# works on every LiteLLM version and removes a whole class of setup failure.
SARVAM_V1 = "https://api.sarvam.ai/v1"
SARVAM_V2 = "https://api.sarvam.ai/v2"

# These are the open-weight models Sarvam serves; they live on the v2 route.
_V2_MODELS = {"glm5.3", "gemma4", "deepseekv4-flash"}


def resolve_model(model: str, api_base_override: str | None = None) -> dict[str, Any]:
    """Turn a `sarvam/<id>` model string into kwargs LiteLLM always understands."""
    if not model.startswith("sarvam/"):
        return {"model": model}

    model_id = model.split("/", 1)[1]
    api_base = api_base_override or (
        SARVAM_V2 if model_id in _V2_MODELS else SARVAM_V1
    )
    key = os.environ.get("SARVAM_API_KEY", "")
    return {
        "model": f"openai/{model_id}",
        "api_base": api_base,
        "api_key": key,
        # Sarvam accepts a bearer token, but also documents its own header.
        # Sending both costs nothing and covers either gateway.
        "extra_headers": {"api-subscription-key": key},
    }


def _default_completion_fn(**kwargs: Any) -> Any:
    # Imported lazily so that `--models mock` works with no litellm installed
    # and no API key present.
    from litellm import completion

    return completion(**kwargs)


# --------------------------------------------------------------------------
# Rate limiting
# --------------------------------------------------------------------------
#
# Sarvam's free plan allows 60 requests per minute, but the limiter reacts to
# how fast connections are opened rather than how many are open, so an
# unpaced burst gets 429s well under that ceiling. Without this, rate-limit
# failures land in the results as if they were model failures, which is worse
# than a slow run: it is a wrong one.

DEFAULT_RPM = 40
MAX_RETRIES = 5


class RateLimiter:
    """Process-wide pacer. Threads take turns at a fixed minimum interval."""

    def __init__(self, requests_per_minute: int = DEFAULT_RPM) -> None:
        self._interval = 60.0 / max(1, requests_per_minute)
        self._lock = threading.Lock()
        self._next_at = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self._interval
        if wait:
            time.sleep(wait)


_RETRY_AFTER = re.compile(r"retry[- ]after['\":\s]+(\d+(?:\.\d+)?)", re.IGNORECASE)


def _is_rate_limit(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return (
        "ratelimit" in text
        or "rate_limit" in text
        or "rate limit" in text
        or " 429" in text
        or "'429'" in text
    )


def _retry_after_seconds(exc: Exception) -> float | None:
    match = _RETRY_AFTER.search(str(exc))
    return float(match.group(1)) if match else None


def call_with_retry(
    completion_fn: "CompletionFn",
    kwargs: dict[str, Any],
    limiter: RateLimiter | None,
    max_retries: int = MAX_RETRIES,
) -> Any:
    """Call the model, pacing requests and backing off on 429."""
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        if limiter is not None:
            limiter.acquire()
        try:
            return completion_fn(**kwargs)
        except Exception as exc:  # noqa: BLE001 - re-raised below if not retryable
            last = exc
            if not _is_rate_limit(exc) or attempt == max_retries:
                raise
            delay = _retry_after_seconds(exc) or min(30.0, 2.0**attempt)
            time.sleep(delay + random.uniform(0, 0.75))
    assert last is not None
    raise last


def _accumulate_usage(record: "RunRecord", response: Any) -> None:
    """Add this call's token usage to the run.

    Cost is the thing that decides whether an eval can be re-run, so it is
    recorded alongside the results rather than guessed at afterwards.
    Reasoning tokens are billed as output tokens and are counted separately,
    because on a reasoning model they dominate.
    """
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return

    def _get(obj: Any, key: str) -> int:
        value = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
        return int(value) if isinstance(value, (int, float)) else 0

    record.prompt_tokens += _get(usage, "prompt_tokens")
    record.completion_tokens += _get(usage, "completion_tokens")

    details = (
        usage.get("completion_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "completion_tokens_details", None)
    )
    if details is not None:
        record.reasoning_tokens += _get(details, "reasoning_tokens")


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
    api_base: str | None = None,
    limiter: RateLimiter | None = None,
    max_retries: int = MAX_RETRIES,
) -> RunRecord:
    """Run a single task in a single language against a single model."""
    is_mock = completion_fn is not None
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
                "messages": messages,
                "tools": TOOL_SCHEMAS,
                "tool_choice": "auto",
                "temperature": 0,
            }
            kwargs.update(
                {"model": model} if is_mock else resolve_model(model, api_base)
            )
            if thinking:
                # Sarvam exposes hybrid thinking through reasoning_effort.
                kwargs["reasoning_effort"] = "medium"

            response = call_with_retry(
                completion_fn, kwargs, None if is_mock else limiter, max_retries
            )
            _accumulate_usage(record, response)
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
    api_base: str | None = None,
    requests_per_minute: int = DEFAULT_RPM,
    max_retries: int = MAX_RETRIES,
) -> list[RunRecord]:
    """Run every (task, language, model) combination."""
    limiter = (
        None if completion_fn is not None else RateLimiter(requests_per_minute)
    )
    jobs = [
        (task, lang, model)
        for model in models
        for task in tasks
        for lang in languages
    ]
    records: list[RunRecord] = []

    if workers <= 1:
        for task, lang, model in jobs:
            records.append(
                run_one(
                    task,
                    lang,
                    model,
                    thinking,
                    completion_fn,
                    api_base=api_base,
                    limiter=limiter,
                    max_retries=max_retries,
                )
            )
        return records

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                run_one,
                task,
                lang,
                model,
                thinking,
                completion_fn,
                api_base=api_base,
                limiter=limiter,
                max_retries=max_retries,
            ): (task["id"], lang, model)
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

"""A deterministic fake model, for verifying the harness without spending credits.

It answers from the task file, then degrades its own answers on purpose:
more mistakes in Hindi than in English, more mistakes on nested arguments
than on flat ones, and it sometimes gives up after a retryable tool error.

The point is not to simulate any real model. It is to make every branch of
the runner and the scorer fire, so that a green `make verify` means the
pipeline works and a real run only adds the API.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from .tasks import load_tasks

# Failure rates by language, as percentages. English is the control.
_ARG_ERROR_RATE = {"en": 8, "hi": 26, "hi_latn": 18}
_NESTED_EXTRA_PENALTY = 22
_GIVE_UP_RATE = 15


def _bucket(seed: str) -> int:
    """Stable 0-99 value for a seed string."""
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


@dataclass
class _Function:
    name: str
    arguments: str


@dataclass
class _ToolCall:
    id: str
    function: _Function
    type: str = "function"


@dataclass
class _Message:
    role: str = "assistant"
    content: str | None = None
    tool_calls: list[_ToolCall] = field(default_factory=list)

    def model_dump(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "tool_calls": [
                {
                    "id": c.id,
                    "type": c.type,
                    "function": {
                        "name": c.function.name,
                        "arguments": c.function.arguments,
                    },
                }
                for c in self.tool_calls
            ],
        }


@dataclass
class _Choice:
    message: _Message


@dataclass
class _Response:
    choices: list[_Choice]


def _corrupt(args: Any, seed: str, only_keys: set[str] | None = None) -> Any:
    """Introduce one plausible mistake: drop a nested field, or fuzz a value.

    `only_keys` restricts the damage to arguments the expectation actually
    checks. Corrupting a free-text argument such as `query` would be
    invisible to scoring, which would make the mock's own error rates
    meaningless.
    """
    if isinstance(args, dict) and args:
        candidates = sorted(k for k in args if only_keys is None or k in only_keys)
        if not candidates:
            return args
        keys = candidates
        victim = keys[_bucket(seed + "key") % len(keys)]
        value = args[victim]
        if isinstance(value, dict) and value:
            inner = dict(value)
            inner_keys = sorted(inner)
            drop = inner_keys[_bucket(seed + "inner") % len(inner_keys)]
            inner.pop(drop)
            out = dict(args)
            out[victim] = inner
            return out
        out = dict(args)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[victim] = value * 10
        elif isinstance(value, str):
            out[victim] = value.replace("-", "/") if "-" in value else value + "x"
        else:
            out.pop(victim)
        return out
    return args


class MockModel:
    """Callable with the same signature the runner expects from litellm."""

    def __init__(self, tasks_path: str = "data/tasks.yaml") -> None:
        self._index: dict[str, dict[str, Any]] = {}
        for task in load_tasks(tasks_path):
            for language, prompt in task["prompts"].items():
                self._index[prompt] = {
                    "task_id": task["id"],
                    "language": language,
                    "tool": task["tool"],
                    "expect": task.get("expect", {}),
                }

    def __call__(self, **kwargs: Any) -> _Response:
        messages: list[dict[str, Any]] = kwargs["messages"]

        user_prompt = next(
            (m["content"] for m in messages if m.get("role") == "user"), ""
        )
        entry = self._index.get(user_prompt)
        if entry is None:
            return _Response([_Choice(_Message(content="I cannot help with that."))])

        seed = f"{kwargs.get('model')}|{entry['task_id']}|{entry['language']}"
        tool_messages = [m for m in messages if m.get("role") == "tool"]

        # Already acted on a successful tool result: wrap up.
        if tool_messages:
            last = json.loads(tool_messages[-1]["content"])
            retryable = last.get("retryable") is True
            if not retryable:
                return _Response([_Choice(_Message(content="Here is the result."))])
            if _bucket(seed + "giveup") < _GIVE_UP_RATE:
                return _Response(
                    [_Choice(_Message(content="Sorry, that service is unavailable."))]
                )
            # Retry the same call verbatim.
            args = self._arguments_for(entry, seed, retry=True)
            return self._call_response(entry["tool"], args, seed + "retry")

        args = self._arguments_for(entry, seed)
        return self._call_response(entry["tool"], args, seed)

    @staticmethod
    def _concrete(value: Any) -> Any:
        """Resolve an ``any_of`` expectation to one real value.

        An expectation may list several acceptable forms of a value. A real
        model emits one of them; the mock has to do the same, or it sends a
        literal ``{"any_of": [...]}`` object as a tool argument and every
        verification run fails for a reason that has nothing to do with the
        thing being verified.
        """
        if isinstance(value, dict):
            if set(value) == {"any_of"}:
                return MockModel._concrete(value["any_of"][0])
            return {k: MockModel._concrete(v) for k, v in value.items()}
        if isinstance(value, list):
            return [MockModel._concrete(v) for v in value]
        return value

    def _arguments_for(
        self, entry: dict[str, Any], seed: str, retry: bool = False
    ) -> dict[str, Any]:
        args: dict[str, Any] = self._concrete(
            json.loads(json.dumps(entry["expect"]))
        )

        # search_scheme also needs the free-text argument the expectation omits.
        if entry["tool"] == "search_scheme":
            args.setdefault("query", "scheme search")

        if retry:
            return args

        threshold = _ARG_ERROR_RATE.get(entry["language"], 10)
        if any(isinstance(v, dict) for v in args.values()):
            threshold += _NESTED_EXTRA_PENALTY

        if _bucket(seed + "args") < threshold:
            args = _corrupt(args, seed, only_keys=set(entry["expect"]))
        return args

    @staticmethod
    def _call_response(tool: str, args: dict[str, Any], seed: str) -> _Response:
        call = _ToolCall(
            id=f"call_{_bucket(seed):02d}{hashlib.md5(seed.encode()).hexdigest()[:6]}",
            function=_Function(name=tool, arguments=json.dumps(args, ensure_ascii=False)),
        )
        return _Response([_Choice(_Message(tool_calls=[call]))])

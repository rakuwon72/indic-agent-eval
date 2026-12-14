"""Loading and validating the task set."""

from __future__ import annotations

from typing import Any

import yaml

from .tools import TOOL_NAMES

LANGUAGES = ("en", "hi", "hi_latn")


def load_tasks(path: str = "data/tasks.yaml") -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        tasks = yaml.safe_load(fh)

    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{path} should contain a non-empty list of tasks")

    seen: set[str] = set()
    for task in tasks:
        task_id = task.get("id")
        if not task_id:
            raise ValueError("every task needs an id")
        if task_id in seen:
            raise ValueError(f"duplicate task id: {task_id}")
        seen.add(task_id)

        if task.get("tool") not in TOOL_NAMES:
            raise ValueError(f"{task_id}: unknown tool {task.get('tool')!r}")

        prompts = task.get("prompts") or {}
        missing = [lang for lang in LANGUAGES if not prompts.get(lang)]
        if missing:
            raise ValueError(f"{task_id}: missing prompts for {', '.join(missing)}")

    return tasks

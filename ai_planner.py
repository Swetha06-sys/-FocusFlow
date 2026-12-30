"""OpenAI task planning integration and response validation."""

from __future__ import annotations

from datetime import date
import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OPENAI_CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
REQUEST_TIMEOUT_SECONDS = 30


class OpenAIPlannerError(Exception):
    """A provider or response error that can safely fall back to offline planning."""


class PlanValidationError(OpenAIPlannerError):
    """The provider returned a plan that does not match the application contract."""


_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "objective": {"type": "string"},
        "domain": {"type": "string"},
        "context": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "detail": {"type": "string"},
                    "priority": {"type": "string", "enum": ["High", "Medium", "Low"]},
                    "priority_reason": {"type": "string"},
                    "minutes": {"type": "integer"},
                },
                "required": ["title", "detail", "priority", "priority_reason", "minutes"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["objective", "domain", "context", "steps"],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = """You are FocusFlow, a practical task-planning assistant.
Understand the user's intended outcome and the domain-specific context before
planning. Return 3 to 8 distinct, concrete actions in dependency order. Tailor
every action to the request; do not pad the plan with generic repeated steps
such as "review progress" unless that review is genuinely part of the task.
Estimate focused work time in minutes, not elapsed calendar time. Consider the
deadline and daily availability when assigning priorities and estimating effort,
but never shrink estimates just to make an impossible deadline appear feasible.
Give a concise, task-specific reason for each High, Medium, or Low priority.
Do not create a calendar schedule; the application schedules these actions.
Return only the JSON object matching the requested schema."""


def validate_plan(data: Any, task: str) -> dict:
    """Validate and normalize provider output before it reaches the UI."""
    if not isinstance(data, dict):
        raise PlanValidationError("OpenAI returned a plan in an invalid format.")

    text_fields = ("objective", "domain", "context")
    normalized_text: dict[str, str] = {}
    for field in text_fields:
        value = data.get(field)
        if not isinstance(value, str) or not value.strip():
            raise PlanValidationError(f"OpenAI returned a plan without {field}.")
        normalized_text[field] = " ".join(value.split())[:600]

    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list) or not 3 <= len(raw_steps) <= 8:
        raise PlanValidationError("OpenAI must return between 3 and 8 actionable steps.")

    steps = []
    seen_titles = set()
    for raw_step in raw_steps:
        if not isinstance(raw_step, dict):
            raise PlanValidationError("OpenAI returned a malformed task step.")
        values = {}
        for field, max_length in (("title", 160), ("detail", 500), ("priority_reason", 300)):
            value = raw_step.get(field)
            if not isinstance(value, str) or not value.strip():
                raise PlanValidationError(f"OpenAI returned a step without {field.replace('_', ' ')}.")
            values[field] = " ".join(value.split())[:max_length]
        title_key = values["title"].casefold()
        if title_key in seen_titles:
            raise PlanValidationError("OpenAI returned duplicate task steps.")
        seen_titles.add(title_key)

        priority = raw_step.get("priority")
        if priority not in {"High", "Medium", "Low"}:
            raise PlanValidationError("OpenAI returned an invalid task priority.")
        minutes = raw_step.get("minutes")
        if type(minutes) is not int or not 5 <= minutes <= 1440:
            raise PlanValidationError("OpenAI returned an invalid time estimate.")
        steps.append(
            {
                **values,
                "priority": priority,
                "minutes": minutes,
                "completed": False,
            }
        )

    clean_task = " ".join(task.split()).strip()
    if not clean_task:
        raise PlanValidationError("Task description cannot be empty.")
    return {
        "task": clean_task,
        **normalized_text,
        "category": normalized_text["domain"],
        "steps": steps,
        "total_minutes": sum(step["minutes"] for step in steps),
    }


def _build_messages(task: str, deadline: date | None, available_minutes_per_day: int) -> list[dict]:
    request_context = {
        "task": task,
        "deadline": deadline.isoformat() if deadline else None,
        "available_minutes_per_day": available_minutes_per_day,
    }
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(request_context, ensure_ascii=False)},
    ]


def generate_openai_plan(
    task: str,
    deadline: date | None,
    available_minutes_per_day: int,
    api_key: str,
    model: str = DEFAULT_OPENAI_MODEL,
) -> dict:
    """Request a structured plan from OpenAI and validate its complete shape."""
    if not api_key.strip():
        raise OpenAIPlannerError("OpenAI credentials are not configured.")

    request_body = {
        "model": model,
        "messages": _build_messages(task, deadline, available_minutes_per_day),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "focusflow_task_plan",
                "strict": True,
                "schema": _PLAN_SCHEMA,
            },
        },
    }
    request = Request(
        OPENAI_CHAT_COMPLETIONS_URL,
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            response_body = response.read()
    except HTTPError as error:
        if error.code == 401:
            message = "OpenAI rejected the configured API credentials."
        elif error.code == 429:
            message = "OpenAI is rate-limited or the configured quota is unavailable."
        else:
            message = f"OpenAI returned an HTTP {error.code} response."
        raise OpenAIPlannerError(message) from error
    except TimeoutError as error:
        raise OpenAIPlannerError("The OpenAI request timed out.") from error
    except URLError as error:
        raise OpenAIPlannerError("OpenAI could not be reached.") from error

    try:
        envelope = json.loads(response_body.decode("utf-8"))
        content = envelope["choices"][0]["message"]["content"]
        result = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
        raise OpenAIPlannerError("OpenAI returned an unreadable planning response.") from error

    return validate_plan(result, task)

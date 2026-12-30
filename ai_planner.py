"""Google Gemini task planning integration and response validation."""

from __future__ import annotations

from datetime import date
import json
import re
from typing import Any

from google import genai
from google.genai.errors import APIError
from google.genai import types

try:
    from httpx2 import TimeoutException as GeminiTransportTimeout
    from httpx2 import TransportError as GeminiTransportError
except ImportError:
    from httpx import TimeoutException as GeminiTransportTimeout
    from httpx import TransportError as GeminiTransportError


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class GeminiPlannerError(Exception):
    """A provider or response error that can safely fall back to offline planning."""


class PlanValidationError(GeminiPlannerError):
    """The provider returned a plan that does not match the application contract."""


_PLAN_SCHEMA = types.Schema.model_validate({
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
})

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
        raise PlanValidationError("Gemini returned a plan in an invalid format.")

    text_fields = ("objective", "domain", "context")
    normalized_text: dict[str, str] = {}
    for field in text_fields:
        value = data.get(field)
        if not isinstance(value, str) or not value.strip():
            raise PlanValidationError(f"Gemini returned a plan without {field}.")
        normalized_text[field] = " ".join(value.split())[:600]

    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list) or not 3 <= len(raw_steps) <= 8:
        raise PlanValidationError("Gemini must return between 3 and 8 actionable steps.")

    steps = []
    seen_titles = set()
    for raw_step in raw_steps:
        if not isinstance(raw_step, dict):
            raise PlanValidationError("Gemini returned a malformed task step.")
        values = {}
        for field, max_length in (("title", 160), ("detail", 500), ("priority_reason", 300)):
            value = raw_step.get(field)
            if not isinstance(value, str) or not value.strip():
                raise PlanValidationError(f"Gemini returned a step without {field.replace('_', ' ')}.")
            values[field] = " ".join(value.split())[:max_length]
        title_key = values["title"].casefold()
        if title_key in seen_titles:
            raise PlanValidationError("Gemini returned duplicate task steps.")
        seen_titles.add(title_key)

        priority = raw_step.get("priority")
        if priority not in {"High", "Medium", "Low"}:
            raise PlanValidationError("Gemini returned an invalid task priority.")
        minutes = raw_step.get("minutes")
        if type(minutes) is not int or not 5 <= minutes <= 1440:
            raise PlanValidationError("Gemini returned an invalid time estimate.")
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


def _build_request_context(task: str, deadline: date | None, available_minutes_per_day: int) -> str:
    return json.dumps(
        {
            "task": task,
            "deadline": deadline.isoformat() if deadline else None,
            "available_minutes_per_day": available_minutes_per_day,
        },
        ensure_ascii=False,
    )


def _safe_api_error(error: APIError, api_key: str) -> GeminiPlannerError:
    status_code = getattr(error, "code", None)
    if status_code in (401, 403):
        message = "Gemini rejected the configured API key."
    elif status_code == 429:
        message = "Gemini quota or rate limit was reached."
    else:
        message = f"Gemini API request failed (HTTP {status_code})."

    detail = getattr(error, "message", None)
    if isinstance(detail, str) and detail:
        detail = detail.replace(api_key, "[REDACTED]")
        detail = re.sub(r"\bAIza[0-9A-Za-z_-]{20,}\b", "[REDACTED]", detail)
        detail = re.sub(
            r"(?i)\b(api[\s_-]?key|x-goog-api-key)(\s*[:=]\s*)[^\s,;]+",
            r"\1\2[REDACTED]",
            detail,
        )
        detail = " ".join(detail.split())[:400]
        if detail:
            message = f"{message} Provider detail: {detail}"
    return GeminiPlannerError(message)


def _generate_gemini_text(
    api_key: str,
    model: str,
    contents: str,
    config: types.GenerateContentConfig | None = None,
) -> str:
    if not api_key.strip():
        raise GeminiPlannerError("Gemini credentials are not configured.")

    request: dict[str, Any] = {"model": model, "contents": contents}
    if config is not None:
        request["config"] = config

    try:
        response = genai.Client(api_key=api_key.strip()).models.generate_content(**request)
    except APIError as error:
        raise _safe_api_error(error, api_key.strip()) from None
    except (TimeoutError, GeminiTransportTimeout):
        raise GeminiPlannerError("The Gemini API request timed out.") from None
    except (ConnectionError, GeminiTransportError):
        raise GeminiPlannerError("Gemini could not be reached. Check the network connection and try again.") from None

    if not response.text:
        raise GeminiPlannerError("Gemini returned an empty planning response.")
    return response.text


def generate_gemini_diagnostic(api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> str:
    """Make a minimal plain-text request to check model availability and connectivity."""
    return _generate_gemini_text(
        api_key=api_key,
        model=model,
        contents="Reply with exactly: OK.",
    )


def generate_gemini_plan(
    task: str,
    deadline: date | None,
    available_minutes_per_day: int,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict:
    """Request a structured plan from Gemini and validate its complete shape."""
    config = types.GenerateContentConfig(
        system_instruction=_SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=_PLAN_SCHEMA,
    )
    response_text = _generate_gemini_text(
        api_key=api_key,
        model=model,
        contents=_build_request_context(task, deadline, available_minutes_per_day),
        config=config,
    )
    try:
        result = json.loads(response_text)
    except (json.JSONDecodeError, TypeError) as error:
        raise GeminiPlannerError("Gemini returned an unreadable planning response.") from error

    return validate_plan(result, task)

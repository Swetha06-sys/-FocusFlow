"""Select the online planner when configured, with a transparent offline fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import os
from typing import Mapping

from ai_planner import (
    DEFAULT_GEMINI_MODEL,
    GeminiPlannerError,
    generate_gemini_plan,
)
from planner import build_plan


_DOMAIN_LABELS = {
    "genai_interview": "GenAI / ML interview preparation",
    "business_launch": "Business launch",
    "software_development": "Software development",
    "personal_productivity": "Personal productivity",
    "create": "Writing and creation",
    "research": "Research and learning",
    "organize": "Organization",
    "plan": "Planning and preparation",
    "generic": "General task",
}
_OFFLINE_PRIORITY_REASONS = {
    "High": "This step defines the outcome or clears an important dependency.",
    "Medium": "This is the core work and follows the initial preparation.",
    "Low": "This is a useful finishing step after the main work is complete.",
}


@dataclass(frozen=True)
class PlanningResult:
    plan: dict
    source: str
    notice: str | None


def load_gemini_api_key(secrets: Mapping | None = None) -> str | None:
    """Read the Streamlit secret first, with an environment fallback for local use."""
    if secrets is not None:
        try:
            secret_key = secrets["GEMINI_API_KEY"]
        except (FileNotFoundError, KeyError):
            secret_key = None
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()

    environment_key = os.environ.get("GEMINI_API_KEY", "").strip()
    return environment_key or None


def enrich_legacy_plan(plan: dict) -> dict:
    """Add current presentation metadata to plans retained by an older session."""
    plan = dict(plan)
    category = plan.get("category", "generic")
    plan.setdefault("objective", plan.get("task", ""))
    plan.setdefault("domain", _DOMAIN_LABELS.get(category, "General task"))
    plan.setdefault(
        "context",
        "This plan was generated locally from task patterns. "
        "Add a Gemini API key for request-specific context and subtasks.",
    )
    plan["steps"] = [dict(step) for step in plan["steps"]]
    for step in plan["steps"]:
        step.setdefault("completed", False)
        step.setdefault(
            "priority_reason",
            _OFFLINE_PRIORITY_REASONS.get(
                step.get("priority"),
                "This step contributes to completing the task.",
            ),
        )
    plan.setdefault("total_minutes", sum(step["minutes"] for step in plan["steps"]))
    return plan


def _offline_plan(task: str) -> dict:
    return enrich_legacy_plan(build_plan(task))


def create_task_plan(
    task: str,
    deadline: date | None,
    available_minutes_per_day: int,
    api_key: str | None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> PlanningResult:
    """Create an LLM plan when possible; clearly fall back to the existing planner."""
    if api_key:
        try:
            plan = generate_gemini_plan(
                task=task,
                deadline=deadline,
                available_minutes_per_day=available_minutes_per_day,
                api_key=api_key,
                model=model,
            )
            return PlanningResult(plan=plan, source="gemini", notice=None)
        except GeminiPlannerError as error:
            return PlanningResult(
                plan=_offline_plan(task),
                source="offline",
                notice=f"Gemini planning was unavailable ({error}). Showing the offline starter plan instead.",
            )

    return PlanningResult(
        plan=_offline_plan(task),
        source="offline",
        notice=(
            "Gemini is not configured. Showing the offline starter plan; add "
            "GEMINI_API_KEY to Streamlit secrets to enable tailored AI plans."
        ),
    )

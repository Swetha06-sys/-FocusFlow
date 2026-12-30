"""Deterministic day-by-day allocation of estimated task work."""

from __future__ import annotations

from datetime import date, timedelta
import math


def build_daily_schedule(
    steps: list[dict],
    available_minutes_per_day: int,
    deadline: date | None = None,
    start_date: date | None = None,
) -> dict:
    """Allocate incomplete steps into daily time slots without exceeding capacity."""
    if type(available_minutes_per_day) is not int or available_minutes_per_day < 1:
        raise ValueError("Daily availability must be a positive number of minutes.")

    start = start_date or date.today()
    if deadline is not None and deadline < start:
        raise ValueError("Deadline cannot be earlier than the schedule start date.")

    pending = []
    for index, step in enumerate(steps):
        if step.get("completed"):
            continue
        minutes = step.get("minutes")
        if type(minutes) is not int or minutes < 1:
            raise ValueError("Every scheduled step must have a positive integer estimate.")
        pending.append(
            {
                "step_index": index,
                "title": step["title"],
                "priority": step["priority"],
                "remaining": minutes,
            }
        )

    total_minutes = sum(item["remaining"] for item in pending)
    if not pending:
        last_day = start - timedelta(days=1)
    elif deadline is not None:
        last_day = deadline
    else:
        day_count = math.ceil(total_minutes / available_minutes_per_day)
        last_day = start + timedelta(days=day_count - 1)

    days = []
    scheduled_minutes = 0
    current_day = start
    pending_index = 0
    while pending_index < len(pending) and current_day <= last_day:
        day_entries = []
        remaining_capacity = available_minutes_per_day
        while remaining_capacity and pending_index < len(pending):
            item = pending[pending_index]
            allocated = min(item["remaining"], remaining_capacity)
            day_entries.append(
                {
                    "step_index": item["step_index"],
                    "title": item["title"],
                    "priority": item["priority"],
                    "minutes": allocated,
                }
            )
            item["remaining"] -= allocated
            remaining_capacity -= allocated
            scheduled_minutes += allocated
            if item["remaining"] == 0:
                pending_index += 1

        days.append(
            {
                "date": current_day.isoformat(),
                "label": f"{current_day.strftime('%a, %b')} {current_day.day}",
                "entries": day_entries,
                "minutes": sum(entry["minutes"] for entry in day_entries),
            }
        )
        current_day += timedelta(days=1)

    unscheduled = [
        {
            "step_index": item["step_index"],
            "title": item["title"],
            "priority": item["priority"],
            "minutes": item["remaining"],
        }
        for item in pending[pending_index:]
        if item["remaining"] > 0
    ]
    return {
        "days": days,
        "total_minutes": total_minutes,
        "scheduled_minutes": scheduled_minutes,
        "unscheduled_minutes": sum(item["minutes"] for item in unscheduled),
        "unscheduled": unscheduled,
        "deadline": deadline.isoformat() if deadline else None,
        "available_minutes_per_day": available_minutes_per_day,
    }

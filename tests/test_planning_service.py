import os
import unittest
from datetime import date
from unittest.mock import patch

from ai_planner import GeminiPlannerError
from planning_service import (
    create_task_plan,
    enrich_legacy_plan,
    load_gemini_api_key,
)
from planner import build_plan


class PlanningServiceTests(unittest.TestCase):
    def test_uses_existing_planner_when_no_api_key_is_available(self):
        result = create_task_plan(
            "Research affordable heat pumps",
            deadline=date(2027, 1, 12),
            available_minutes_per_day=90,
            api_key=None,
        )

        self.assertEqual(result.source, "offline")
        self.assertIn("not configured", result.notice)
        self.assertEqual(result.plan["category"], "research")
        self.assertEqual(len(result.plan["steps"]), 4)
        self.assertTrue(all(step["priority_reason"] for step in result.plan["steps"]))

    def test_falls_back_when_gemini_is_unavailable(self):
        with patch(
            "planning_service.generate_gemini_plan",
            side_effect=GeminiPlannerError("Gemini could not be reached."),
        ):
            result = create_task_plan(
                "Organize a community garden workday",
                deadline=None,
                available_minutes_per_day=120,
                api_key="unit-test-key",
            )

        self.assertEqual(result.source, "offline")
        self.assertIn("could not be reached", result.notice)
        self.assertEqual(result.plan["category"], "organize")

    def test_preserves_existing_progress_when_upgrading_a_legacy_plan(self):
        legacy = build_plan("Create a portfolio website")
        legacy["steps"][0]["completed"] = True

        upgraded = enrich_legacy_plan(legacy)

        self.assertTrue(upgraded["steps"][0]["completed"])
        self.assertIn("objective", upgraded)
        self.assertIn("domain", upgraded)
        self.assertIn("priority_reason", upgraded["steps"][0])

    def test_reads_gemini_api_key_from_secrets_or_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_gemini_api_key({"GEMINI_API_KEY": "secret-key"}), "secret-key")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "environment-key"}):
            self.assertEqual(
                load_gemini_api_key({"GEMINI_API_KEY": "secret-key"}),
                "secret-key",
            )
            self.assertEqual(load_gemini_api_key({}), "environment-key")
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(load_gemini_api_key({}))


if __name__ == "__main__":
    unittest.main()

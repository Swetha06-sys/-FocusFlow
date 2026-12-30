import os
from datetime import date
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class AppBehaviorTests(unittest.TestCase):
    def test_offline_plan_is_labeled_and_keeps_domain_specific_steps(self):
        task = "I want to organise my daily work schedule"
        with patch.dict(os.environ, {}, clear=True):
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=20,
            ).run()
            app.text_area[0].set_value(task)
            app.button[0].click().run()

        self.assertFalse(app.exception)
        self.assertTrue(any("Gemini is not configured" in item.value for item in app.info))
        self.assertEqual(len(app.checkbox), 4)
        self.assertTrue(
            any("personal productivity" in item.value.lower() for item in app.markdown)
        )

    def test_plan_generation_checkbox_completion_and_progress(self):
        task = "Prepare a concise product manager interview plan"
        llm_plan = {
            "task": task,
            "objective": task,
            "domain": "Interview preparation",
            "context": "A concise interview practice plan.",
            "steps": [
                {
                    "title": f"Practice interview story {number}",
                    "detail": "Prepare a specific example relevant to the role.",
                    "priority": "High" if number == 1 else "Medium",
                    "priority_reason": "Practice will directly support the interview.",
                    "minutes": 20,
                }
                for number in range(1, 4)
            ],
        }
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}),
            patch("planning_service.generate_gemini_plan", return_value=llm_plan),
        ):
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=20,
            ).run()
            app.text_area[0].set_value(task)
            app.date_input[0].set_value(date.today())
            app.number_input[0].set_value(0.5)
            app.button[0].click().run()

            self.assertFalse(app.exception)
            self.assertEqual(len(app.checkbox), 3)
            self.assertTrue(any("AI-powered plan generated with Gemini" in item.value for item in app.success))
            self.assertTrue(any("0 of 3 steps complete" in item.value for item in app.markdown))
            self.assertTrue(any("does not fit before the deadline" in item.value for item in app.warning))

            app.checkbox[0].check().run()

            self.assertTrue(app.session_state[app.checkbox[0].key])
            self.assertTrue(any("1 of 3 steps complete" in item.value for item in app.markdown))
            self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()

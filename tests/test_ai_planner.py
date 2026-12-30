import json
import unittest
from datetime import date
from unittest.mock import patch

from ai_planner import (
    OpenAIPlannerError,
    PlanValidationError,
    generate_openai_plan,
    validate_plan,
)


def sample_plan(objective, domain):
    return {
        "objective": objective,
        "domain": domain,
        "context": f"Context tailored to {domain.lower()}.",
        "steps": [
            {
                "title": f"First specific action for {domain}",
                "detail": "Complete the prerequisite that unlocks the rest of the work.",
                "priority": "High",
                "priority_reason": "This removes the main dependency.",
                "minutes": 25,
            },
            {
                "title": f"Create the main {domain} deliverable",
                "detail": "Produce the central outcome requested by the user.",
                "priority": "High",
                "priority_reason": "This is the most important result.",
                "minutes": 50,
            },
            {
                "title": f"Complete the final {domain} handoff",
                "detail": "Finish the final action needed for the requested outcome.",
                "priority": "Medium",
                "priority_reason": "This follows the core deliverable.",
                "minutes": 20,
            },
        ],
    }


class ValidatePlanTests(unittest.TestCase):
    def test_normalizes_simple_and_complex_domain_specific_plans(self):
        examples = (
            ("Write a thank-you email to my interviewer", "Career communication"),
            (
                "Launch a pop-up bakery stall for a local festival in three weeks",
                "Small business launch",
            ),
        )
        for task, domain in examples:
            with self.subTest(domain=domain):
                plan = validate_plan(sample_plan(task, domain), task)
                self.assertEqual(plan["task"], task)
                self.assertEqual(plan["domain"], domain)
                self.assertEqual(len(plan["steps"]), 3)
                self.assertTrue(all(step["priority_reason"] for step in plan["steps"]))

    def test_rejects_repeated_or_malformed_steps(self):
        data = sample_plan("Plan a team workshop", "Facilitation")
        data["steps"][1]["title"] = data["steps"][0]["title"]
        with self.assertRaises(PlanValidationError):
            validate_plan(data, "Plan a team workshop")

        data = sample_plan("Plan a team workshop", "Facilitation")
        data["steps"][0]["minutes"] = True
        with self.assertRaises(PlanValidationError):
            validate_plan(data, "Plan a team workshop")

    def test_sends_deadline_availability_and_strict_schema_to_openai(self):
        task = "Prepare a two-week launch for a neighborhood bakery"
        plan = sample_plan(task, "Bakery launch")
        envelope = {
            "choices": [
                {"message": {"content": json.dumps(plan)}},
            ]
        }

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps(envelope).encode("utf-8")

        deadline = date(2027, 1, 14)
        with patch("ai_planner.urlopen", return_value=FakeResponse()) as urlopen_mock:
            result = generate_openai_plan(
                task=task,
                deadline=deadline,
                available_minutes_per_day=90,
                api_key="unit-test-key",
            )

        self.assertEqual(result["domain"], "Bakery launch")
        request = urlopen_mock.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer unit-test-key")
        request_body = json.loads(request.data)
        user_input = json.loads(request_body["messages"][1]["content"])
        self.assertEqual(user_input["deadline"], deadline.isoformat())
        self.assertEqual(user_input["available_minutes_per_day"], 90)
        self.assertEqual(request_body["response_format"]["json_schema"]["strict"], True)
        self.assertIn("generic repeated steps", request_body["messages"][0]["content"])

    def test_translates_provider_errors_without_exposing_credentials(self):
        with patch("ai_planner.urlopen", side_effect=TimeoutError()):
            with self.assertRaisesRegex(OpenAIPlannerError, "timed out") as caught:
                generate_openai_plan(
                    "Prepare a presentation",
                    None,
                    120,
                    "unit-test-secret",
                )
        self.assertNotIn("unit-test-secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()

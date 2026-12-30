import json
import os
import unittest
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

from ai_planner import (
    DEFAULT_GEMINI_MODEL,
    GeminiTransportError,
    GeminiTransportTimeout,
    GeminiPlannerError,
    PlanValidationError,
    generate_gemini_diagnostic,
    generate_gemini_plan,
    validate_plan,
)
from google.genai.errors import APIError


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

    def test_sends_deadline_availability_and_structured_schema_to_gemini(self):
        task = "Prepare a two-week launch for a neighborhood bakery"
        plan = sample_plan(task, "Bakery launch")
        generated_response = SimpleNamespace(text=json.dumps(plan))

        deadline = date(2027, 1, 14)
        with patch("ai_planner.genai.Client") as client_factory:
            client_factory.return_value.models.generate_content.return_value = generated_response
            result = generate_gemini_plan(
                task=task,
                deadline=deadline,
                available_minutes_per_day=90,
                api_key="unit-test-key",
            )

        self.assertEqual(result["domain"], "Bakery launch")
        client_factory.assert_called_once_with(api_key="unit-test-key")
        generate_content = client_factory.return_value.models.generate_content
        self.assertEqual(generate_content.call_args.kwargs["model"], DEFAULT_GEMINI_MODEL)
        user_input = json.loads(generate_content.call_args.kwargs["contents"])
        self.assertEqual(user_input["deadline"], deadline.isoformat())
        self.assertEqual(user_input["available_minutes_per_day"], 90)
        config = generate_content.call_args.kwargs["config"]
        self.assertEqual(config.response_mime_type, "application/json")
        serialized_config = config.model_dump(mode="json", by_alias=True, exclude_none=True)
        self.assertEqual(serialized_config["responseSchema"]["type"], "OBJECT")
        self.assertEqual(
            serialized_config["responseSchema"]["properties"]["steps"]["items"]["type"],
            "OBJECT",
        )
        self.assertIn("generic repeated steps", config.system_instruction)

    def test_minimal_plain_text_diagnostic_omits_generation_config(self):
        with patch("ai_planner.genai.Client") as client_factory:
            client_factory.return_value.models.generate_content.return_value = SimpleNamespace(
                text="OK"
            )
            result = generate_gemini_diagnostic("unit-test-key")

        self.assertEqual(result, "OK")
        request = client_factory.return_value.models.generate_content.call_args.kwargs
        self.assertEqual(
            request,
            {"model": DEFAULT_GEMINI_MODEL, "contents": "Reply with exactly: OK."},
        )

    def test_translates_provider_errors_without_exposing_credentials(self):
        with patch("ai_planner.genai.Client", side_effect=TimeoutError()):
            with self.assertRaisesRegex(GeminiPlannerError, "timed out") as caught:
                generate_gemini_plan("Prepare a presentation", None, 120, "unit-test-secret")
        self.assertNotIn("unit-test-secret", str(caught.exception))

    def test_reports_authentication_quota_and_request_errors_safely(self):
        cases = (
            (401, "rejected the configured API key"),
            (403, "rejected the configured API key"),
            (429, "quota or rate limit"),
            (500, "Gemini API request failed (HTTP 500)"),
        )
        for status_code, expected_message in cases:
            with self.subTest(status_code=status_code):
                with patch(
                    "ai_planner.genai.Client",
                    side_effect=APIError(code=status_code, response_json={"error": {"message": "provider details"}}),
                ):
                    with self.assertRaises(GeminiPlannerError) as caught:
                        generate_gemini_plan("Plan a workshop", None, 90, "unit-test-secret")
                self.assertIn(expected_message, str(caught.exception))

    def test_includes_provider_diagnostic_without_exposing_credentials(self):
        api_key = "unit-test-secret"
        api_error = APIError(
            code=400,
            response_json={
                "error": {
                    "message": f"Invalid schema type 'object'; api_key={api_key}",
                }
            },
        )
        with patch("ai_planner.genai.Client", side_effect=api_error):
            with self.assertRaises(GeminiPlannerError) as caught:
                generate_gemini_diagnostic(api_key)

        self.assertIn("Invalid schema type 'object'", str(caught.exception))
        self.assertNotIn(api_key, str(caught.exception))

    def test_reports_connectivity_and_timeout_errors_without_credentials(self):
        failures = (
            (GeminiTransportTimeout("request timed out"), "timed out"),
            (GeminiTransportError("connection failed"), "could not be reached"),
        )
        for error, expected_message in failures:
            with self.subTest(expected_message=expected_message):
                with patch("ai_planner.genai.Client", side_effect=error):
                    with self.assertRaises(GeminiPlannerError) as caught:
                        generate_gemini_plan("Plan a workshop", None, 90, "unit-test-secret")
                self.assertIn(expected_message, str(caught.exception))
                self.assertNotIn("unit-test-secret", str(caught.exception))

    def test_rejects_empty_response(self):
        with patch("ai_planner.genai.Client") as client_factory:
            client_factory.return_value.models.generate_content.return_value = SimpleNamespace(
                text=None
            )
            with self.assertRaisesRegex(GeminiPlannerError, "empty planning response"):
                generate_gemini_plan("Plan a workshop", None, 90, "unit-test-key")


@unittest.skipUnless(
    os.environ.get("FOCUSFLOW_RUN_GEMINI_DIAGNOSTIC") == "1",
    "Set FOCUSFLOW_RUN_GEMINI_DIAGNOSTIC=1 to run the live Gemini diagnostic.",
)
class GeminiLiveDiagnosticTests(unittest.TestCase):
    def test_plain_text_request_checks_live_model_and_connectivity(self):
        import streamlit as st

        from planning_service import load_gemini_api_key

        api_key = load_gemini_api_key(st.secrets)
        if not api_key:
            self.skipTest("GEMINI_API_KEY is not configured in this workspace.")
        model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()

        self.assertTrue(generate_gemini_diagnostic(api_key, model).strip())


if __name__ == "__main__":
    unittest.main()

import unittest

from datetime import date

from planner import build_plan, format_duration, infer_deadline


class BuildPlanTests(unittest.TestCase):
    def test_builds_actionable_steps_with_priorities_and_estimates(self):
        plan = build_plan("Create a landing page for my bakery")

        self.assertEqual(plan["category"], "create")
        self.assertEqual(len(plan["steps"]), 4)
        self.assertIn("Create a landing page", plan["steps"][2]["title"])
        self.assertEqual(
            [step["priority"] for step in plan["steps"]],
            ["High", "High", "Medium", "Low"],
        )
        self.assertTrue(all(step["minutes"] > 0 for step in plan["steps"]))
        self.assertEqual(plan["total_minutes"], sum(s["minutes"] for s in plan["steps"]))

    def test_selects_research_plan_and_scales_complex_tasks(self):
        short = build_plan("Research solar panels")
        long = build_plan("Research a comprehensive comparison of solar panels for a new home")

        self.assertEqual(short["category"], "research")
        self.assertGreater(long["total_minutes"], short["total_minutes"])

    def test_rejects_empty_task(self):
        with self.assertRaises(ValueError):
            build_plan("  \n ")

    def test_formats_durations(self):
        self.assertEqual(format_duration(45), "45 min")
        self.assertEqual(format_duration(60), "1 hr")
        self.assertEqual(format_duration(95), "1 hr 35 min")

    def test_builds_genai_interview_plan_covering_requested_topics(self):
        plan = build_plan("Prepare for a GenAI Engineer interview in 7 days")
        content = " ".join(
            f"{step['title']} {step['detail']}" for step in plan["steps"]
        ).lower()

        self.assertEqual(plan["category"], "genai_interview")
        for topic in (
            "python",
            "machine-learning",
            "llm",
            "rag",
            "vector database",
            "langchain",
            "langgraph",
            "mlops",
            "deployment",
            "mock interview",
        ):
            with self.subTest(topic=topic):
                self.assertIn(topic, content)
        self.assertTrue(all(step["priority_reason"] for step in plan["steps"]))

    def test_builds_business_launch_plan_with_distinct_actions(self):
        plan = build_plan("Launch an online clothing store in 30 days")
        content = " ".join(
            f"{step['title']} {step['detail']}" for step in plan["steps"]
        ).lower()

        self.assertEqual(plan["category"], "business_launch")
        for topic in ("market", "business plan", "branding", "inventory", "website", "marketing"):
            with self.subTest(topic=topic):
                self.assertIn(topic, content)
        self.assertGreaterEqual(len({step["title"] for step in plan["steps"]}), 6)

    def test_builds_software_development_plan(self):
        plan = build_plan("Develop a website for my tutoring business")
        content = " ".join(
            f"{step['title']} {step['detail']}" for step in plan["steps"]
        ).lower()

        self.assertEqual(plan["category"], "software_development")
        for topic in ("acceptance criteria", "architecture", "implement", "testing", "deploy"):
            with self.subTest(topic=topic):
                self.assertIn(topic, content)

    def test_builds_personal_productivity_plan(self):
        plan = build_plan("I want to organise my daily work schedule")
        content = " ".join(
            f"{step['title']} {step['detail']}" for step in plan["steps"]
        ).lower()

        self.assertEqual(plan["category"], "personal_productivity")
        for topic in ("outcomes", "priorit", "schedule", "track progress"):
            with self.subTest(topic=topic):
                self.assertIn(topic, content)

    def test_infers_deadlines_from_relative_natural_language(self):
        start = date(2026, 12, 30)

        self.assertEqual(
            infer_deadline("Prepare for an interview in 7 days", start),
            date(2027, 1, 6),
        )
        self.assertEqual(
            infer_deadline("Launch a store within 30 days", start),
            date(2027, 1, 29),
        )
        self.assertIsNone(infer_deadline("Prepare for a useful interview", start))
        self.assertIsNone(infer_deadline("Finish in 999 days", start))


if __name__ == "__main__":
    unittest.main()

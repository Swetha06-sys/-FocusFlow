import unittest
from datetime import date, timedelta

from scheduler import build_daily_schedule


class DailyScheduleTests(unittest.TestCase):
    def setUp(self):
        self.start = date(2026, 12, 30)
        self.steps = [
            {"title": "Confirm venue", "priority": "High", "minutes": 90, "completed": False},
            {"title": "Prepare materials", "priority": "Medium", "minutes": 45, "completed": False},
            {"title": "Send follow-up", "priority": "Low", "minutes": 50, "completed": False},
        ]

    def test_distributes_work_without_exceeding_daily_capacity(self):
        schedule = build_daily_schedule(
            self.steps,
            available_minutes_per_day=120,
            deadline=self.start + timedelta(days=1),
            start_date=self.start,
        )

        self.assertEqual([day["minutes"] for day in schedule["days"]], [120, 65])
        self.assertTrue(all(day["minutes"] <= 120 for day in schedule["days"]))
        self.assertEqual(schedule["scheduled_minutes"], 185)
        self.assertEqual(schedule["unscheduled_minutes"], 0)

    def test_reports_work_that_cannot_fit_before_deadline(self):
        schedule = build_daily_schedule(
            self.steps,
            available_minutes_per_day=60,
            deadline=self.start,
            start_date=self.start,
        )

        self.assertEqual(schedule["scheduled_minutes"], 60)
        self.assertEqual(schedule["unscheduled_minutes"], 125)
        self.assertEqual(schedule["unscheduled"][0]["title"], "Confirm venue")

    def test_excludes_completed_steps_and_schedules_without_a_deadline(self):
        steps = [dict(step) for step in self.steps]
        steps[0]["completed"] = True

        schedule = build_daily_schedule(
            steps,
            available_minutes_per_day=60,
            deadline=None,
            start_date=self.start,
        )

        self.assertEqual(schedule["total_minutes"], 95)
        self.assertEqual([day["minutes"] for day in schedule["days"]], [60, 35])
        self.assertNotIn("Confirm venue", [entry["title"] for day in schedule["days"] for entry in day["entries"]])

    def test_rejects_invalid_availability_and_past_deadlines(self):
        with self.assertRaises(ValueError):
            build_daily_schedule(self.steps, 0, start_date=self.start)
        with self.assertRaises(ValueError):
            build_daily_schedule(
                self.steps,
                60,
                deadline=self.start - timedelta(days=1),
                start_date=self.start,
            )


if __name__ == "__main__":
    unittest.main()

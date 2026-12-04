import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from banking_support.database import (
    complete_support_run,
    create_ticket,
    get_evaluation_cases,
    get_recent_evaluations,
    get_recent_support_runs,
    get_recent_tickets,
    get_recent_ticket_actions,
    get_support_metrics,
    get_ticket,
    initialize_database,
    record_support_step,
    save_evaluation_results,
    set_run_rating,
    start_support_run,
    update_ticket_status,
)


class TicketDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = str(Path(self.temp_dir.name) / "support.db")
        initialize_database(self.database_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_create_and_update_ticket(self) -> None:
        ticket_number = create_ticket(
            self.database_path, "Alex", "Debit card replacement is delayed"
        )

        self.assertEqual(len(ticket_number), 6)
        self.assertTrue(ticket_number.isdigit())
        self.assertEqual(get_ticket(self.database_path, ticket_number)["status"], "Open")

        update_ticket_status(self.database_path, ticket_number, "Resolved")

        self.assertEqual(
            get_ticket(self.database_path, ticket_number)["status"], "Resolved"
        )
        self.assertEqual(
            get_recent_tickets(self.database_path)[0]["ticket_number"], ticket_number
        )

    def test_reject_invalid_status(self) -> None:
        ticket_number = create_ticket(self.database_path, "Alex", "A support issue")

        with self.assertRaises(ValueError):
            update_ticket_status(self.database_path, ticket_number, "Unknown")

    def test_update_missing_ticket(self) -> None:
        with self.assertRaises(LookupError):
            update_ticket_status(self.database_path, "123456", "Resolved")

    def test_run_trace_rating_metrics_and_redaction(self) -> None:
        run_id = "run-1"
        start_support_run(self.database_path, run_id)
        record_support_step(
            self.database_path, run_id, 0, "classifier", "success", 12
        )
        complete_support_run(
            self.database_path,
            run_id,
            category="query",
            route="query_handler",
            node_trace=["classifier", "query_handler"],
            ticket_number="123456",
            ticket_action="status_checked",
            outcome="success",
            duration_ms=20,
        )
        set_run_rating(self.database_path, run_id, "positive")
        failed_run_id = "run-2"
        start_support_run(self.database_path, failed_run_id)
        record_support_step(
            self.database_path,
            failed_run_id,
            0,
            "classifier",
            "failure",
            8,
            "OpenAIError",
        )
        complete_support_run(
            self.database_path,
            failed_run_id,
            category=None,
            route=None,
            node_trace=["classifier"],
            ticket_number=None,
            ticket_action=None,
            outcome="failure",
            duration_ms=8,
            error_type="OpenAIError",
        )

        metrics = get_support_metrics(self.database_path)
        successful_run = next(
            row
            for row in get_recent_support_runs(self.database_path)
            if row["run_id"] == run_id
        )
        self.assertEqual(successful_run["node_trace"], ["classifier", "query_handler"])
        self.assertEqual(successful_run["rating"], "positive")
        self.assertEqual(metrics["successful"], 1)
        self.assertEqual(metrics["failed"], 1)
        self.assertEqual(metrics["agents"][0]["node_name"], "classifier")
        self.assertEqual(metrics["agents"][0]["failed"], 1)

        with closing(sqlite3.connect(self.database_path)) as connection:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(support_runs)")
            }
        self.assertFalse({"message", "prompt", "response"} & columns)

    def test_ticket_actions_are_audited(self) -> None:
        run_id = "ticket-run"
        start_support_run(self.database_path, run_id)
        ticket_number = create_ticket(
            self.database_path, "Alex", "Replacement card delayed", run_id=run_id
        )
        update_ticket_status(self.database_path, ticket_number, "Resolved")

        actions = get_recent_ticket_actions(self.database_path)
        self.assertEqual(
            [action["action"] for action in actions],
            ["status_changed", "ticket_created"],
        )
        self.assertEqual(actions[1]["run_id"], run_id)
        self.assertEqual(actions[0]["old_status"], "Open")
        self.assertEqual(actions[0]["new_status"], "Resolved")

    def test_evaluation_summary_and_case_are_persisted_without_text(self) -> None:
        report = {
            "evaluation_id": "evaluation-1",
            "created_at": "2026-01-01T00:00:00+00:00",
            "model": "openrouter/free",
            "total_cases": 1,
            "completed_cases": 1,
            "classification_accuracy": 100.0,
            "routing_accuracy": 100.0,
            "average_accuracy": 4.0,
            "average_empathy": 5.0,
            "average_clarity": 4.0,
            "judge_failures": 0,
        }
        case = {
            "case_id": "positive",
            "expected_category": "positive_feedback",
            "actual_category": "positive_feedback",
            "expected_route": "positive_feedback_handler",
            "actual_route": "positive_feedback_handler",
            "classification_correct": True,
            "routing_correct": True,
            "accuracy_score": 4,
            "empathy_score": 5,
            "clarity_score": 4,
            "judge_error_type": None,
            "agent_error_type": None,
        }
        save_evaluation_results(self.database_path, report, [case])

        self.assertEqual(
            get_recent_evaluations(self.database_path)[0]["model"], "openrouter/free"
        )
        persisted_case = get_evaluation_cases(
            self.database_path, "evaluation-1"
        )[0]
        self.assertEqual(persisted_case["accuracy_score"], 4)
        self.assertNotIn("response", persisted_case)
        self.assertNotIn("message", persisted_case)


if __name__ == "__main__":
    unittest.main()

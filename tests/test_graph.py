import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from banking_support.database import (
    create_ticket,
    get_recent_ticket_actions,
    initialize_database,
    start_support_run,
    update_ticket_status,
)
from banking_support.graph import build_support_graph, invoke_support_graph
from banking_support.settings import Settings


class FakeModel:
    def with_structured_output(self, _schema):
        return FakeClassifier()

    def invoke(self, _messages):
        return SimpleNamespace(content="Thanks for getting in touch.")


class FakeClassifier:
    def invoke(self, messages):
        message = messages[-1][1]
        text = message if isinstance(message, str) else str(message)
        if "thanks" in text.lower():
            category = "positive_feedback"
        elif "has not arrived" in text.lower():
            category = "negative_feedback"
        else:
            category = "query"
        return SimpleNamespace(category=category)


class SupportGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = str(Path(self.temp_dir.name) / "support.db")
        initialize_database(self.database_path)
        self.settings = Settings(
            openrouter_api_key="test-key-value-not-used",
            openrouter_model="openrouter/free",
            openrouter_base_url="https://openrouter.ai/api/v1",
            database_path=self.database_path,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _run(self, run_id: str, message: str):
        start_support_run(self.database_path, run_id)
        with patch("banking_support.graph.create_chat_model", return_value=FakeModel()):
            graph = build_support_graph(self.settings)
            return invoke_support_graph(
                graph,
                {
                    "run_id": run_id,
                    "customer_name": "QA Customer",
                    "message": message,
                },
            )

    def test_routes_and_records_feedback_ticket_actions(self) -> None:
        positive = self._run("positive-run", "Thanks for helping.")
        negative = self._run(
            "negative-run", "My debit card has not arrived."
        )

        self.assertEqual(positive["route"], "positive_feedback_handler")
        self.assertEqual(negative["route"], "negative_feedback_handler")
        self.assertEqual(negative["ticket_action"], "ticket_created")
        self.assertIn("classifier", positive["trace"])
        self.assertEqual(
            get_recent_ticket_actions(self.database_path)[0]["action"],
            "ticket_created",
        )

    def test_query_route_records_status_lookup(self) -> None:
        ticket_number = create_ticket(
            self.database_path, "QA fixture", "Synthetic ticket"
        )
        update_ticket_status(self.database_path, ticket_number, "Resolved")

        result = self._run(
            "query-run", f"Could you check ticket {ticket_number}?"
        )

        self.assertEqual(result["route"], "query_handler")
        self.assertEqual(result["ticket_status"], "Resolved")
        self.assertEqual(result["ticket_action"], "status_checked")


if __name__ == "__main__":
    unittest.main()

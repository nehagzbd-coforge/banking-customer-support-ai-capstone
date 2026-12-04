import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from banking_support.database import (
    get_recent_evaluations,
    get_recent_tickets,
    initialize_database,
)
from banking_support.evaluation import (
    QA_CASES,
    ResponseQualityScore,
    calculate_evaluation_metrics,
    run_evaluation,
)
from banking_support.settings import Settings


class FakeEvaluationGraph:
    def stream(self, state, stream_mode):
        if stream_mode != "updates":
            raise AssertionError("Evaluation should collect node updates.")
        if "thanks" in state["message"].lower():
            category = "positive_feedback"
        elif "replacement debit card" in state["message"].lower():
            category = "negative_feedback"
        else:
            category = "query"
        route = {
            "positive_feedback": "positive_feedback_handler",
            "negative_feedback": "negative_feedback_handler",
            "query": "query_handler",
        }[category]
        yield {
            "classifier": {
                "category": category,
                "route": route,
                "trace": ["classifier"],
            }
        }
        yield {
            route: {
                "response": "A concise and helpful synthetic response.",
                "trace": ["classifier", route],
            }
        }


class FakeJudgeModel:
    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        return ResponseQualityScore(
            accuracy=4,
            empathy=4,
            clarity=5,
            rationale="Relevant, considerate, and clear.",
        )


class EvaluationMetricsTests(unittest.TestCase):
    def test_metrics_cover_classification_routing_and_judge_scores(self) -> None:
        cases = [
            {
                "classification_correct": True,
                "routing_correct": True,
                "accuracy_score": 4,
                "empathy_score": 5,
                "clarity_score": 3,
            },
            {
                "classification_correct": False,
                "routing_correct": True,
                "accuracy_score": None,
                "empathy_score": None,
                "clarity_score": None,
            },
        ]

        metrics = calculate_evaluation_metrics(cases)

        self.assertEqual(metrics["classification_accuracy"], 50.0)
        self.assertEqual(metrics["routing_accuracy"], 100.0)
        self.assertEqual(metrics["average_accuracy"], 4.0)
        self.assertEqual(metrics["average_empathy"], 5.0)
        self.assertEqual(metrics["average_clarity"], 3.0)

    def test_qa_scenarios_cover_each_message_category(self) -> None:
        categories = {case["category"] for case in QA_CASES}

        self.assertEqual(
            categories,
            {"positive_feedback", "negative_feedback", "query"},
        )

    def test_evaluation_persists_scores_without_live_ticket_changes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            database_path = str(Path(folder) / "support.db")
            initialize_database(database_path)
            settings = Settings(
                openrouter_api_key="test-key-value-not-used",
                openrouter_model="openrouter/free",
                openrouter_base_url="https://openrouter.ai/api/v1",
                database_path=database_path,
            )
            tickets_before = get_recent_tickets(database_path)

            with (
                patch(
                    "banking_support.evaluation.build_support_graph",
                    return_value=FakeEvaluationGraph(),
                ),
                patch(
                    "banking_support.evaluation.create_chat_model",
                    return_value=FakeJudgeModel(),
                ),
            ):
                report = run_evaluation(settings)

            self.assertEqual(report["completed_cases"], 3)
            self.assertEqual(report["classification_accuracy"], 100.0)
            self.assertEqual(report["routing_accuracy"], 100.0)
            self.assertEqual(report["judge_failures"], 0)
            self.assertEqual(get_recent_evaluations(database_path)[0]["total_cases"], 3)
            self.assertEqual(get_recent_tickets(database_path), tickets_before)


if __name__ == "__main__":
    unittest.main()

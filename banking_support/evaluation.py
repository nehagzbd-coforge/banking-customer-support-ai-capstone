import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from banking_support.database import (
    complete_support_run,
    create_ticket,
    initialize_database,
    save_evaluation_results,
    start_support_run,
    update_ticket_status,
)
from banking_support.graph import (
    build_support_graph,
    create_chat_model,
    invoke_support_graph,
)
from banking_support.settings import Settings


EXPECTED_ROUTES = {
    "positive_feedback": "positive_feedback_handler",
    "negative_feedback": "negative_feedback_handler",
    "query": "query_handler",
}

QA_CASES = (
    {
        "case_id": "positive-feedback",
        "label": "Positive feedback",
        "category": "positive_feedback",
        "message": "Thanks for helping me access mobile banking again.",
    },
    {
        "case_id": "negative-feedback",
        "label": "Negative feedback",
        "category": "negative_feedback",
        "message": "My replacement debit card still has not arrived.",
    },
    {
        "case_id": "ticket-query",
        "label": "Ticket status query",
        "category": "query",
        "message": "Could you check the status of ticket {ticket_number}?",
    },
)


class ResponseQualityScore(BaseModel):
    accuracy: int = Field(ge=1, le=5, description="Factual and task accuracy")
    empathy: int = Field(ge=1, le=5, description="Appropriate empathy and tone")
    clarity: int = Field(ge=1, le=5, description="Clarity and usefulness")
    rationale: str = Field(max_length=280, description="Brief scoring explanation")


def _percentage(correct: int, total: int) -> float:
    return round(correct * 100.0 / total, 2) if total else 0.0


def _average(cases: list[dict[str, Any]], field: str) -> float | None:
    scores = [case[field] for case in cases if case[field] is not None]
    return round(sum(scores) / len(scores), 2) if scores else None


def calculate_evaluation_metrics(
    cases: list[dict[str, Any]],
) -> dict[str, float | None]:
    total = len(cases)
    return {
        "classification_accuracy": _percentage(
            sum(bool(case["classification_correct"]) for case in cases), total
        ),
        "routing_accuracy": _percentage(
            sum(bool(case["routing_correct"]) for case in cases), total
        ),
        "average_accuracy": _average(cases, "accuracy_score"),
        "average_empathy": _average(cases, "empathy_score"),
        "average_clarity": _average(cases, "clarity_score"),
    }


def _judge_response(
    model: Any,
    category: str,
    response: str,
) -> ResponseQualityScore:
    judge = model.with_structured_output(ResponseQualityScore)
    return judge.invoke(
        [
            (
                "system",
                "Act as a quality reviewer for a banking customer-support response. "
                "Score accuracy, empathy, and clarity from 1 to 5. Accuracy means "
                "the response matches the task and does not invent facts; empathy "
                "means an appropriate tone; clarity means it is concise and useful. "
                "Return a short rationale without quoting the response.",
            ),
            (
                "human",
                f"Expected task category: {category}\nGenerated response: {response}",
            ),
        ]
    )


def run_evaluation(settings: Settings) -> dict[str, Any]:
    evaluation_id = uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cases: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="banking-support-eval-") as folder:
        test_database = str(Path(folder) / "evaluation.db")
        initialize_database(test_database)
        test_settings = replace(settings, database_path=test_database)
        fixture_ticket = create_ticket(
            test_database, "QA fixture", "Synthetic evaluation ticket"
        )
        update_ticket_status(test_database, fixture_ticket, "Resolved")

        graph = build_support_graph(test_settings)
        judge_model = create_chat_model(settings)
        for scenario in QA_CASES:
            message = scenario["message"].format(ticket_number=fixture_ticket)
            run_id = f"{evaluation_id}-{scenario['case_id']}"
            start_support_run(test_database, run_id)
            trace: list[str] = []
            observed: dict[str, Any] = {}
            input_state = {
                "run_id": run_id,
                "customer_name": "QA Customer",
                "message": message,
            }
            started_at = time.perf_counter()

            def on_node_update(
                node_name: str, values: dict[str, Any]
            ) -> None:
                trace.append(node_name)
                for field in ("category", "route", "ticket_number", "ticket_action"):
                    if field in values:
                        observed[field] = values[field]

            try:
                result = invoke_support_graph(graph, input_state, on_node_update)
            except Exception as exc:
                actual_category = observed.get("category")
                actual_route = observed.get("route")
                expected_category = scenario["category"]
                expected_route = EXPECTED_ROUTES[expected_category]
                complete_support_run(
                    test_database,
                    run_id,
                    category=observed.get("category"),
                    route=observed.get("route"),
                    node_trace=trace,
                    ticket_number=observed.get("ticket_number"),
                    ticket_action=observed.get("ticket_action"),
                    outcome="failure",
                    duration_ms=int((time.perf_counter() - started_at) * 1000),
                    error_type=type(exc).__name__,
                )
                cases.append(
                    {
                        "case_id": scenario["case_id"],
                        "label": scenario["label"],
                        "message": message,
                        "expected_category": expected_category,
                        "actual_category": actual_category,
                        "expected_route": expected_route,
                        "actual_route": actual_route,
                        "classification_correct": actual_category
                        == expected_category,
                        "routing_correct": actual_route == expected_route,
                        "response": None,
                        "accuracy_score": None,
                        "empathy_score": None,
                        "clarity_score": None,
                        "judge_rationale": None,
                        "judge_error_type": None,
                        "agent_error_type": type(exc).__name__,
                        "trace": trace,
                    }
                )
                continue

            actual_category = result.get("category")
            actual_route = result.get("route")
            case_result: dict[str, Any] = {
                "case_id": scenario["case_id"],
                "label": scenario["label"],
                "message": message,
                "expected_category": scenario["category"],
                "actual_category": actual_category,
                "expected_route": EXPECTED_ROUTES[scenario["category"]],
                "actual_route": actual_route,
                "classification_correct": actual_category == scenario["category"],
                "routing_correct": actual_route
                == EXPECTED_ROUTES[scenario["category"]],
                "response": result.get("response"),
                "accuracy_score": None,
                "empathy_score": None,
                "clarity_score": None,
                "judge_rationale": None,
                "judge_error_type": None,
                "agent_error_type": None,
                "trace": result.get("trace", trace),
            }

            try:
                score = _judge_response(
                    judge_model,
                    scenario["category"],
                    result["response"],
                )
            except Exception as exc:
                case_result["judge_error_type"] = type(exc).__name__
            else:
                case_result["accuracy_score"] = score.accuracy
                case_result["empathy_score"] = score.empathy
                case_result["clarity_score"] = score.clarity
                case_result["judge_rationale"] = score.rationale

            complete_support_run(
                test_database,
                run_id,
                category=actual_category,
                route=actual_route,
                node_trace=result.get("trace", trace),
                ticket_number=result.get("ticket_number"),
                ticket_action=result.get("ticket_action"),
                outcome="success",
                duration_ms=int((time.perf_counter() - started_at) * 1000),
            )
            cases.append(case_result)

    metrics = calculate_evaluation_metrics(cases)
    report: dict[str, Any] = {
        "evaluation_id": evaluation_id,
        "created_at": created_at,
        "model": settings.openrouter_model,
        "total_cases": len(cases),
        "completed_cases": sum(case["agent_error_type"] is None for case in cases),
        **metrics,
        "judge_failures": sum(case["judge_error_type"] is not None for case in cases),
        "cases": cases,
    }
    save_evaluation_results(settings.database_path, report, cases)
    return report

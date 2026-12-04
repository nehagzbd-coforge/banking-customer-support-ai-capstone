import re
import time
from collections.abc import Callable
from typing import Any, Literal, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from banking_support.database import (
    create_ticket,
    get_ticket,
    log_ticket_action,
    record_support_step,
)
from banking_support.settings import Settings


class SupportState(TypedDict, total=False):
    run_id: str
    customer_name: str
    message: str
    category: str
    route: str
    ticket_number: str
    ticket_status: str
    ticket_action: str
    response: str
    trace: list[str]


PROMPT_TEMPLATES = {
    "classifier": {
        "system": (
            "Classify the banking customer's message. Complaints and reports of "
            "unresolved problems are negative_feedback. Requests for information, "
            "including ticket status, are query. Praise or thanks without a new "
            "problem are positive_feedback."
        ),
        "input": "<customer message supplied at runtime>",
    },
    "positive_feedback_handler": {
        "system": (
            "Write one warm, concise thank-you sentence to a banking customer. "
            "Personalize it using their name, and do not invent details or make promises."
        ),
        "input": (
            "Customer name: <customer name>\n"
            "Customer feedback: <customer message supplied at runtime>"
        ),
    },
    "negative_feedback_handler": {
        "system": (
            "Write a brief, empathetic banking support response. Apologize for the "
            "inconvenience and include the exact provided ticket number. Say the team "
            "will follow up shortly. Do not change the number or invent additional details."
        ),
        "input": (
            "Customer name: <customer name>\n"
            "Ticket number: <ticket number>\n"
            "Issue: <customer message supplied at runtime>"
        ),
    },
}


class Classification(BaseModel):
    category: Literal["positive_feedback", "negative_feedback", "query"] = Field(
        description=(
            "positive_feedback for praise or thanks; negative_feedback for a "
            "complaint or dissatisfaction; query for a question or information request"
        )
    )


def create_chat_model(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        model=settings.openrouter_model,
        temperature=0,
    )


def invoke_support_graph(
    graph: Any,
    state: SupportState,
    on_node_update: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = dict(state)
    for update in graph.stream(state, stream_mode="updates"):
        for node_name, values in update.items():
            if on_node_update is not None:
                on_node_update(node_name, values)
            result.update(values)
    return result


def build_support_graph(settings: Settings):
    model = create_chat_model(settings)
    classifier = model.with_structured_output(Classification)

    def classify(state: SupportState) -> dict[str, str]:
        result = classifier.invoke(
            [
                (
                    "system",
                    PROMPT_TEMPLATES["classifier"]["system"],
                ),
                ("human", state["message"]),
            ]
        )
        route = {
            "positive_feedback": "positive_feedback_handler",
            "negative_feedback": "negative_feedback_handler",
            "query": "query_handler",
        }[result.category]
        return {"category": result.category, "route": route}

    def route(state: SupportState) -> str:
        return state["category"]

    def handle_positive_feedback(state: SupportState) -> dict[str, str]:
        name = state["customer_name"]
        response = model.invoke(
            [
                (
                    "system",
                    PROMPT_TEMPLATES["positive_feedback_handler"]["system"],
                ),
                (
                    "human",
                    f"Customer name: {name}\nCustomer feedback: {state['message']}",
                ),
            ]
        )
        return {"response": response.content}

    def handle_negative_feedback(state: SupportState) -> dict[str, str]:
        ticket_number = create_ticket(
            settings.database_path,
            state["customer_name"],
            state["message"],
            run_id=state["run_id"],
        )
        response = model.invoke(
            [
                (
                    "system",
                    PROMPT_TEMPLATES["negative_feedback_handler"]["system"],
                ),
                (
                    "human",
                    f"Customer name: {state['customer_name']}\n"
                    f"Ticket number: {ticket_number}\n"
                    f"Issue: {state['message']}",
                ),
            ]
        )
        return {
            "ticket_number": ticket_number,
            "ticket_action": "ticket_created",
            "response": response.content,
        }

    def handle_query(state: SupportState) -> dict[str, str]:
        match = re.search(r"(?<!\d)(\d{6})(?!\d)", state["message"])
        if not match:
            return {
                "response": "Please include your 6-digit ticket number so I can check its status."
            }

        ticket_number = match.group(1)
        ticket = get_ticket(settings.database_path, ticket_number)
        if ticket is None:
            log_ticket_action(
                settings.database_path,
                ticket_number,
                "ticket_not_found",
                run_id=state["run_id"],
            )
        else:
            log_ticket_action(
                settings.database_path,
                ticket_number,
                "status_checked",
                run_id=state["run_id"],
                new_status=ticket["status"],
            )
        if ticket is None:
            return {
                "ticket_number": ticket_number,
                "ticket_action": "ticket_not_found",
                "response": (
                    f"I couldn't find ticket #{ticket_number}. Please check the "
                    "number and try again."
                ),
            }
        return {
            "ticket_number": ticket_number,
            "ticket_status": ticket["status"],
            "ticket_action": "status_checked",
            "response": (
                f"Your ticket #{ticket_number} is currently marked as: "
                f"{ticket['status']}."
            ),
        }

    workflow = StateGraph(SupportState)
    handlers = {
        "classifier": classify,
        "positive_feedback_handler": handle_positive_feedback,
        "negative_feedback_handler": handle_negative_feedback,
        "query_handler": handle_query,
    }

    def instrument(node_name: str, handler: Callable[[SupportState], dict[str, Any]]):
        def execute(state: SupportState) -> dict[str, Any]:
            run_id = state.get("run_id")
            if not run_id:
                raise ValueError("A support run ID is required for graph execution.")
            started_at = time.perf_counter()
            sequence = len(state.get("trace", []))
            try:
                update = handler(state)
            except Exception as exc:
                record_support_step(
                    settings.database_path,
                    run_id,
                    sequence,
                    node_name,
                    "failure",
                    int((time.perf_counter() - started_at) * 1000),
                    type(exc).__name__,
                )
                raise
            record_support_step(
                settings.database_path,
                run_id,
                sequence,
                node_name,
                "success",
                int((time.perf_counter() - started_at) * 1000),
            )
            return {**update, "trace": [*state.get("trace", []), node_name]}

        return execute

    workflow.add_node("classifier", instrument("classifier", handlers["classifier"]))
    workflow.add_node(
        "positive_feedback_handler",
        instrument(
            "positive_feedback_handler", handlers["positive_feedback_handler"]
        ),
    )
    workflow.add_node(
        "negative_feedback_handler",
        instrument(
            "negative_feedback_handler", handlers["negative_feedback_handler"]
        ),
    )
    workflow.add_node(
        "query_handler", instrument("query_handler", handlers["query_handler"])
    )
    workflow.add_edge(START, "classifier")
    workflow.add_conditional_edges(
        "classifier",
        route,
        {
            "positive_feedback": "positive_feedback_handler",
            "negative_feedback": "negative_feedback_handler",
            "query": "query_handler",
        },
    )
    workflow.add_edge("positive_feedback_handler", END)
    workflow.add_edge("negative_feedback_handler", END)
    workflow.add_edge("query_handler", END)
    return workflow.compile()

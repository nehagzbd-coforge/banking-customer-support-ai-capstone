import sqlite3
import time
import uuid

import streamlit as st

from banking_support.database import (
    complete_support_run,
    get_evaluation_cases,
    get_recent_evaluations,
    get_recent_support_runs,
    get_recent_ticket_actions,
    get_recent_tickets,
    get_support_metrics,
    initialize_database,
    set_run_rating,
    start_support_run,
    update_ticket_status,
)
from banking_support.evaluation import run_evaluation
from banking_support.graph import (
    PROMPT_TEMPLATES,
    build_support_graph,
    invoke_support_graph,
)
from banking_support.settings import get_settings


st.set_page_config(page_title="Banking Support Dashboard", page_icon="🏦", layout="wide")
settings = get_settings()
initialize_database(settings.database_path)

st.title("🏦 Banking Customer Support")
st.caption(
    "Classify feedback, track tickets, evaluate agent quality, and inspect "
    "privacy-conscious run metadata."
)


def has_usable_api_key() -> bool:
    return len(settings.openrouter_api_key.strip()) >= 32


def render_ticket_sidebar() -> None:
    st.header("Support desk")
    tickets = get_recent_tickets(settings.database_path)
    if not tickets:
        st.info("Tickets created from negative feedback will appear here.")
        return

    ticket_numbers = [ticket["ticket_number"] for ticket in tickets]
    selected_ticket = st.selectbox("Ticket number", ticket_numbers)
    current_ticket = next(
        ticket for ticket in tickets if ticket["ticket_number"] == selected_ticket
    )
    new_status = st.selectbox(
        "Update status",
        ["Open", "In Progress", "Resolved"],
        index=["Open", "In Progress", "Resolved"].index(current_ticket["status"]),
    )
    if st.button("Save ticket status", use_container_width=True):
        try:
            update_ticket_status(
                settings.database_path, selected_ticket, new_status
            )
        except (LookupError, ValueError, sqlite3.Error) as exc:
            st.error(f"Could not update ticket: {type(exc).__name__}.")
        else:
            st.success(f"Ticket #{selected_ticket} updated to {new_status}.")
            st.rerun()

    with st.expander("Recent tickets"):
        for ticket in tickets:
            st.write(
                f"**#{ticket['ticket_number']}** · {ticket['status']}  \n"
                f"{ticket['customer_name']} · {ticket['created_at']}"
            )


with st.sidebar:
    render_ticket_sidebar()

support_tab, evaluation_tab, history_tab = st.tabs(
    ["Support", "Model evaluation", "History & debug"]
)

with support_tab:
    st.subheader("Talk to the support agent")
    st.caption(
        "Interaction text is kept only in the current Streamlit session. "
        "Diagnostic history stores metadata, not message or response text."
    )
    customer_name = st.text_input("Your name", placeholder="e.g. Alex")
    message = st.text_area(
        "How can we help?",
        placeholder=(
            "Tell us what happened, share feedback, or ask about a ticket number."
        ),
    )

    if st.button("Send message", type="primary", disabled=not message.strip()):
        if not has_usable_api_key():
            st.error(
                "The OpenRouter API key is missing or incomplete. Add the full key "
                "as OPENROUTER_API_KEY in .env, then restart the app."
            )
        else:
            run_id = uuid.uuid4().hex
            trace: list[str] = []
            observed: dict[str, str] = {}
            started_at = time.perf_counter()
            try:
                start_support_run(settings.database_path, run_id)
            except sqlite3.Error as exc:
                st.error(f"Could not start a support run: {type(exc).__name__}.")
            else:
                def on_node_update(
                    node_name: str, values: dict[str, object]
                ) -> None:
                    trace_value = values.get("trace")
                    if isinstance(trace_value, list):
                        trace[:] = [str(item) for item in trace_value]
                    elif not trace or trace[-1] != node_name:
                        trace.append(node_name)
                    for field in ("category", "route", "ticket_number", "ticket_action"):
                        value = values.get(field)
                        if isinstance(value, str):
                            observed[field] = value

                with st.spinner("Reviewing your message..."):
                    try:
                        graph = build_support_graph(settings)
                        result = invoke_support_graph(
                            graph,
                            {
                                "run_id": run_id,
                                "customer_name": customer_name.strip() or "Customer",
                                "message": message.strip(),
                            },
                            on_node_update,
                        )
                    except Exception as exc:
                        expected_node = observed.get("route", "classifier")
                        failed_trace = trace + (
                            [expected_node] if not trace or trace[-1] != expected_node else []
                        )
                        complete_support_run(
                            settings.database_path,
                            run_id,
                            category=observed.get("category"),
                            route=observed.get("route"),
                            node_trace=failed_trace,
                            ticket_number=observed.get("ticket_number"),
                            ticket_action=observed.get("ticket_action"),
                            outcome="failure",
                            duration_ms=int((time.perf_counter() - started_at) * 1000),
                            error_type=type(exc).__name__,
                        )
                        st.session_state["latest_support_run"] = {
                            "run_id": run_id,
                            "outcome": "failure",
                            "error_type": type(exc).__name__,
                            "trace": failed_trace,
                        }
                    else:
                        complete_support_run(
                            settings.database_path,
                            run_id,
                            category=result.get("category"),
                            route=result.get("route"),
                            node_trace=result.get("trace", trace),
                            ticket_number=result.get("ticket_number"),
                            ticket_action=result.get("ticket_action"),
                            outcome="success",
                            duration_ms=int((time.perf_counter() - started_at) * 1000),
                        )
                        st.session_state["latest_support_run"] = {
                            "run_id": run_id,
                            "outcome": "success",
                            "category": result.get("category"),
                            "route": result.get("route"),
                            "ticket_number": result.get("ticket_number"),
                            "ticket_action": result.get("ticket_action"),
                            "ticket_status": result.get("ticket_status"),
                            "response": result.get("response"),
                            "trace": result.get("trace", trace),
                            "rating": None,
                        }

    latest = st.session_state.get("latest_support_run")
    if latest:
        st.divider()
        st.subheader("Latest run")
        if latest["outcome"] == "success":
            st.success(latest["response"])
            col1, col2, col3 = st.columns(3)
            col1.metric("Classification", latest.get("category", "—"))
            col2.metric("Routed agent", latest.get("route", "—"))
            col3.metric("Ticket action", latest.get("ticket_action") or "None")
            if latest.get("ticket_number"):
                st.caption(f"Ticket number: #{latest['ticket_number']}")
            if latest.get("ticket_status"):
                st.caption(f"Ticket status: {latest['ticket_status']}")

            trace_names = latest.get("trace", [])
            st.markdown(
                "**Agent path:** "
                + (" → ".join(trace_names) if trace_names else "No completed nodes")
            )
            st.caption(f"Run ID: {latest['run_id']}")

            if latest.get("rating"):
                st.info("Thanks for rating this response.")
            else:
                rating_left, rating_right = st.columns(2)
                if rating_left.button(
                    "👍 Helpful", key=f"rating-positive-{latest['run_id']}"
                ):
                    set_run_rating(settings.database_path, latest["run_id"], "positive")
                    latest["rating"] = "positive"
                    st.rerun()
                if rating_right.button(
                    "👎 Not helpful", key=f"rating-negative-{latest['run_id']}"
                ):
                    set_run_rating(settings.database_path, latest["run_id"], "negative")
                    latest["rating"] = "negative"
                    st.rerun()
        else:
            st.error(
                f"Run failed ({latest['error_type']}). "
                f"Run ID: {latest['run_id']}"
            )
            st.markdown(
                "**Agent path:** "
                + (" → ".join(latest.get("trace", [])) or "No completed nodes")
            )

with evaluation_tab:
    st.subheader("Model and routing evaluation")
    st.caption(
        "Runs three synthetic QA scenarios against a temporary ticket database. "
        "Classification and route are compared with expected results; an LLM judge "
        "scores response accuracy, empathy, and clarity. This makes additional "
        "OpenRouter calls."
    )
    if st.button("Run QA evaluation", type="primary"):
        if not has_usable_api_key():
            st.error(
                "The OpenRouter API key is missing or incomplete. Add it to .env "
                "before running evaluation."
            )
        else:
            with st.spinner("Running isolated QA scenarios and response judging..."):
                try:
                    st.session_state["evaluation_report"] = run_evaluation(settings)
                except Exception as exc:
                    st.error(f"Evaluation failed: {type(exc).__name__}.")

    report = st.session_state.get("evaluation_report")
    if report:
        st.caption(
            f"Model: `{report['model']}` · "
            f"Completed cases: {report['completed_cases']}/{report['total_cases']} · "
            f"Judge failures: {report['judge_failures']}"
        )
        metrics = st.columns(5)
        metrics[0].metric(
            "Classification accuracy", f"{report['classification_accuracy']:.1f}%"
        )
        metrics[1].metric("Routing success", f"{report['routing_accuracy']:.1f}%")
        metrics[2].metric(
            "Response accuracy",
            "—"
            if report["average_accuracy"] is None
            else f"{report['average_accuracy']:.2f}/5",
        )
        metrics[3].metric(
            "Empathy",
            "—"
            if report["average_empathy"] is None
            else f"{report['average_empathy']:.2f}/5",
        )
        metrics[4].metric(
            "Clarity",
            "—"
            if report["average_clarity"] is None
            else f"{report['average_clarity']:.2f}/5",
        )

        for case in report["cases"]:
            with st.expander(case["label"]):
                st.write(f"**Synthetic input:** {case['message']}")
                st.write(
                    f"**Classification:** expected `{case['expected_category']}`, "
                    f"got `{case['actual_category']}` "
                    f"({'pass' if case['classification_correct'] else 'fail'})"
                )
                st.write(
                    f"**Route:** expected `{case['expected_route']}`, "
                    f"got `{case['actual_route']}` "
                    f"({'pass' if case['routing_correct'] else 'fail'})"
                )
                if case["response"]:
                    st.write(f"**Response:** {case['response']}")
                if case["judge_error_type"]:
                    st.warning(f"Judge unavailable: {case['judge_error_type']}")
                elif case["judge_rationale"]:
                    st.write(f"**Judge rationale:** {case['judge_rationale']}")
                if case["agent_error_type"]:
                    st.error(f"Agent failed: {case['agent_error_type']}")
                if case.get("trace"):
                    st.caption("Agent path: " + " → ".join(case["trace"]))

with history_tab:
    st.subheader("History and debugging")
    st.caption(
        "Persistent run logs contain metadata only. Customer messages, filled "
        "prompts, and generated responses are not stored in these logs."
    )
    summary = get_support_metrics(settings.database_path)
    metric_columns = st.columns(5)
    metric_columns[0].metric("Total runs", summary["total"])
    metric_columns[1].metric("Successful", summary["successful"])
    metric_columns[2].metric("Failed", summary["failed"])
    metric_columns[3].metric("👍 Ratings", summary["ratings_positive"])
    metric_columns[4].metric("👎 Ratings", summary["ratings_negative"])

    st.markdown("#### Agent success and failure")
    if summary["agents"]:
        st.dataframe(
            [
                {
                    "Agent": row["node_name"],
                    "Attempts": row["attempts"],
                    "Successful": row["successful"],
                    "Failed": row["failed"],
                    "Avg. duration (ms)": (
                        round(row["average_duration"], 1)
                        if row["average_duration"] is not None
                        else None
                    ),
                }
                for row in summary["agents"]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Agent metrics will appear after the first support run.")

    st.markdown("#### Recent support runs")
    run_history = get_recent_support_runs(settings.database_path)
    if run_history:
        selected_category = st.selectbox(
            "Filter by classification",
            ["All"]
            + sorted(
                {
                    row["category"]
                    for row in run_history
                    if row["category"] is not None
                }
            ),
        )
        visible_runs = [
            row
            for row in run_history
            if selected_category == "All" or row["category"] == selected_category
        ]
        st.dataframe(
            [
                {
                    "Run ID": row["run_id"],
                    "Created": row["created_at"],
                    "Classification": row["category"],
                    "Routed agent": row["route"],
                    "Outcome": row["outcome"],
                    "Agent path": " → ".join(row["node_trace"]),
                    "Ticket": row["ticket_number"],
                    "Action": row["ticket_action"],
                    "Duration (ms)": row["duration_ms"],
                    "Error type": row["error_type"],
                    "Rating": row["rating"],
                }
                for row in visible_runs
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Support run history will appear here.")

    st.markdown("#### Ticket action log")
    actions = get_recent_ticket_actions(settings.database_path)
    if actions:
        st.dataframe(
            [
                {
                    "Time": row["created_at"],
                    "Ticket": row["ticket_number"],
                    "Action": row["action"],
                    "Old status": row["old_status"],
                    "New status": row["new_status"],
                    "Run ID": row["run_id"],
                }
                for row in actions
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Ticket action history will appear here.")

    st.markdown("#### Evaluation history")
    evaluations = get_recent_evaluations(settings.database_path)
    if evaluations:
        selected_evaluation = st.selectbox(
            "Evaluation run",
            evaluations,
            format_func=lambda item: (
                f"{item['created_at']} · {item['evaluation_id'][:8]}"
            ),
        )
        st.dataframe(
            get_evaluation_cases(
                settings.database_path, selected_evaluation["evaluation_id"]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Evaluation history will appear after a QA run.")

    with st.expander("Prompt templates (static; no customer values)"):
        for agent_name, template in PROMPT_TEMPLATES.items():
            st.markdown(f"**{agent_name}**")
            st.code(
                f"System prompt:\n{template['system']}\n\n"
                f"Input shape:\n{template['input']}"
            )
        st.caption(
            "The query handler extracts a ticket number and reads SQLite; it does "
            "not send a prompt to the model."
        )

    st.warning(
        "Ticket records still retain customer name and issue text for support "
        "follow-up. The redaction policy applies to run/debug history, not ticket "
        "records."
    )

# Banking Customer Support AI Agent

## Purpose and behavior

This is a local Streamlit demo for a banking support assistant built with
LangGraph, LangChain, OpenRouter, and SQLite. Keep it modular: the UI belongs
in `app.py`, model workflow in `banking_support/graph.py`, evaluation in
`banking_support/evaluation.py`, configuration in `banking_support/settings.py`,
and persistence in `banking_support/database.py`.

The support workflow classifies one incoming message and routes it to one of
three handlers:

1. `positive_feedback` → `positive_feedback_handler`: generate a brief,
   personalized thank-you response.
2. `negative_feedback` → `negative_feedback_handler`: create a unique
   six-digit ticket with initial status `Open`, then generate an empathetic
   acknowledgement containing its ticket number.
3. `query` → `query_handler`: extract a six-digit ticket number and return its
   current status. Missing or unknown numbers receive a helpful response.

Ticket statuses are exactly `Open`, `In Progress`, and `Resolved`. The support
desk sidebar allows status updates.

## Application and dashboard

The Streamlit app has three tabs:

- **Support** accepts a customer name and message, shows classification, routed
  handler, response, ticket interaction, and completed agent path, and accepts
  thumbs-up/down feedback.
- **Model evaluation** runs the synthetic QA cases in
  `banking_support/evaluation.py`. It computes classification and routing
  accuracy against expected answers, then asks the configured model to score
  response accuracy, empathy, and clarity on a 1–5 scale. Evaluation is
  explicit (button-driven), makes additional model calls, and uses a temporary
  SQLite database so it cannot change live tickets.
- **History & debug** shows aggregate run and per-agent outcomes/timings,
  redacted support-run history, ticket-action history, evaluation history, and
  static prompt templates with placeholders.

`banking_support/graph.py` owns `PROMPT_TEMPLATES`. Keep displayed templates
static and never interpolate customer values into the debug view.

## Configuration and running locally

Use Python 3.12 when available (Python 3.10+ is supported). From PowerShell in
the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m streamlit run app.py
```

Open `http://localhost:8501`. Configure these values in `.env`:

- `OPENROUTER_API_KEY`: full OpenRouter key. `OPENAI_API_KEY` is accepted as a
  backwards-compatible fallback.
- `OPENROUTER_MODEL`: defaults to `openrouter/free`; free-model availability
  and rate limits may vary.
- `OPENROUTER_BASE_URL`: defaults to `https://openrouter.ai/api/v1`.
- `SUPPORT_DB_PATH`: defaults to `support_tickets.db` in the project root.

The app checks for a plausibly complete key before sending a model request.
Never ask users to paste API keys into chat, print keys in logs, hardcode them,
or put real credentials in `.env.example`.

## SQLite data and privacy

`initialize_database()` creates or upgrades tables idempotently:

- `support_tickets` stores ticket number, customer name, issue text, status,
  and timestamps so the support desk can follow up.
- `support_runs` stores run ID, timestamps, classification, route, node path,
  ticket number/action, outcome, duration, error type, and optional rating.
- `support_run_steps` stores each graph node's success/failure, duration, and
  safe error type for per-agent metrics.
- `ticket_actions` audits ticket creation, status lookups, not-found lookups,
  and status changes.
- `evaluation_runs` and `evaluation_cases` store aggregate scores, expected vs.
  actual category/route, and safe error types.

Do not add customer messages, names, filled prompts, generated responses, or
LLM-judge rationales to run/debug/evaluation history. The judge rationale and
synthetic scenario text may be shown in the current evaluation session but are
not persisted. Existing ticket records intentionally retain customer name and
issue text for follow-up; this is separate from redacted diagnostics.

Keep SQL parameterized, connections closed in all paths, ticket mutations and
their audit events in the same transaction, and database exceptions visible
to the caller. When adding persisted fields, update schema initialization,
query helpers, UI views, and focused tests together.

## Evaluation and testing

The default QA set covers positive feedback, negative feedback, and a ticket
status query. Expected classifications and handler routes are scored
objectively. Response quality is scored by an LLM judge; judge errors must be
shown and recorded by error type rather than replaced with fabricated scores.
Do not run live evaluation as part of unit tests.

Run the full test suite:

```powershell
python -m unittest discover -v
```

Tests should use temporary SQLite files and mocked model calls; they must not
depend on a live OpenRouter key or modify the user's `support_tickets.db`.
Keep test coverage for ticket actions/statuses, run redaction and ratings,
per-node success/failure, routing, evaluation metrics, and evaluation
persistence/isolation.

## Project layout

```text
app.py                         Streamlit dashboard
banking_support/
  database.py                  SQLite schema, ticket actions, run/evaluation persistence
  evaluation.py                Synthetic QA cases, objective metrics, LLM judge
  graph.py                     LangGraph nodes, model prompts, node instrumentation
  settings.py                  Environment-based OpenRouter/database configuration
tests/
  test_database.py             Ticket, run-history, audit, and evaluation persistence tests
  test_evaluation.py           Metric and isolated evaluation-run tests
  test_graph.py                Mocked routing and ticket-action tests
```

## Change conventions

- Follow the existing Python style and keep changes focused in the owning
  module.
- Use typed inputs/outputs and parameterized SQL; avoid unvalidated statuses
  and silent error fallbacks.
- Keep the dashboard usable when history tables are empty.
- Update this file and `README.md` when architecture, setup, model behavior,
  privacy guarantees, or test commands change.
- Do not commit `.env`, SQLite database files, virtual environments, generated
  bytecode, or other local runtime artifacts.

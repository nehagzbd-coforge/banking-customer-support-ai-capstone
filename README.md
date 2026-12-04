# Banking Customer Support AI Agent

A modular Streamlit application that uses LangChain and LangGraph to classify
banking messages, respond to feedback, and create or look up support tickets
stored in SQLite.

## Features

- Classifies messages as positive feedback, negative feedback, or a query.
- Generates personalized responses for positive feedback and empathetic ticket
  acknowledgements for complaints.
- Creates unique six-digit tickets in the `support_tickets` SQLite table.
- Looks up ticket status and provides a support-desk interface to update it.
- Provides Support, Model evaluation, and History & debug dashboard tabs.
- Evaluates synthetic QA cases for classification/routing and uses an LLM judge
  to score response accuracy, empathy, and clarity.
- Records agent steps, ticket actions, run outcomes, timings, and optional
  thumbs-up/down feedback.
- Keeps the UI, workflow, settings, and database operations in separate modules.

## Requirements

- Python 3.12 recommended (Python 3.10+)
- An OpenRouter API key

## Run locally

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your OpenRouter API key to `OPENROUTER_API_KEY` in `.env`, then run:

```powershell
streamlit run app.py
```

The database is created automatically at the path set by `SUPPORT_DB_PATH`
(defaults to `support_tickets.db` in the project directory). Tickets start with
the status `Open`; use the support-desk controls in the sidebar to move a ticket
to `In Progress` or `Resolved`.

The default model is OpenRouter's `openrouter/free` router, which selects an
available free model. Availability and rate limits can vary. Change
`OPENROUTER_MODEL` in `.env` to select another model available in your
OpenRouter account. The endpoint defaults to `https://openrouter.ai/api/v1`.
Running model evaluation makes additional model calls.

Run/debug history stores metadata only; it does not persist customer messages,
filled prompts, or generated responses. Prompt templates shown in the debug tab
contain placeholders rather than customer values. Support tickets separately
retain the customer name and issue text needed for follow-up.

## Project layout

```text
app.py                       Streamlit user interface
banking_support/
  database.py                SQLite schema and ticket operations
  evaluation.py              Synthetic QA scenarios and LLM-judge scores
  graph.py                   LangGraph workflow and agent nodes
  settings.py                Environment-based configuration
tests/
  test_database.py           Ticket database tests
```

## Message routing

```text
Incoming message
      |
  Classifier
   /   |   \
Praise Complaint Query
  |      |      |
Thanks  Create  Look up
        ticket  ticket status
```

The query handler expects a six-digit ticket number. Users can query tickets
created from negative feedback; ticket statuses can be changed in the support
desk sidebar.

Run the database tests with:

```powershell
py -m unittest discover
```

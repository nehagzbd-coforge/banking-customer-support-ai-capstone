import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, TypedDict


class Ticket(TypedDict):
    ticket_number: str
    customer_name: str
    issue: str
    status: str
    created_at: str
    updated_at: str


TICKET_STATUSES = ("Open", "In Progress", "Resolved")
RUN_RATINGS = ("positive", "negative")


@contextmanager
def _connect(database_path: str) -> Iterator[sqlite3.Connection]:
    if database_path != ":memory:":
        Path(database_path).expanduser().resolve().parent.mkdir(
            parents=True, exist_ok=True
        )
    connection = sqlite3.connect(database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(database_path: str) -> None:
    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS support_tickets (
                ticket_number TEXT PRIMARY KEY,
                customer_name TEXT NOT NULL,
                issue TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('Open', 'In Progress', 'Resolved')
                ),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS support_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                completed_at TEXT,
                category TEXT,
                route TEXT,
                node_trace TEXT NOT NULL DEFAULT '[]',
                ticket_number TEXT,
                ticket_action TEXT,
                outcome TEXT NOT NULL CHECK (
                    outcome IN ('running', 'success', 'failure')
                ),
                duration_ms INTEGER,
                error_type TEXT,
                rating TEXT CHECK (
                    rating IS NULL OR rating IN ('positive', 'negative')
                )
            );

            CREATE TABLE IF NOT EXISTS support_run_steps (
                step_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES support_runs(run_id),
                sequence INTEGER NOT NULL,
                node_name TEXT NOT NULL,
                outcome TEXT NOT NULL CHECK (outcome IN ('success', 'failure')),
                duration_ms INTEGER NOT NULL,
                error_type TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, sequence)
            );

            CREATE TABLE IF NOT EXISTS ticket_actions (
                action_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT REFERENCES support_runs(run_id),
                ticket_number TEXT NOT NULL,
                action TEXT NOT NULL,
                old_status TEXT,
                new_status TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evaluation_runs (
                evaluation_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                model TEXT NOT NULL,
                total_cases INTEGER NOT NULL,
                completed_cases INTEGER NOT NULL,
                classification_accuracy REAL NOT NULL,
                routing_accuracy REAL NOT NULL,
                average_accuracy REAL,
                average_empathy REAL,
                average_clarity REAL,
                judge_failures INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evaluation_cases (
                evaluation_id TEXT NOT NULL REFERENCES evaluation_runs(evaluation_id),
                case_id TEXT NOT NULL,
                expected_category TEXT NOT NULL,
                actual_category TEXT,
                expected_route TEXT NOT NULL,
                actual_route TEXT,
                classification_correct INTEGER NOT NULL,
                routing_correct INTEGER NOT NULL,
                accuracy_score INTEGER,
                empathy_score INTEGER,
                clarity_score INTEGER,
                judge_error_type TEXT,
                agent_error_type TEXT,
                PRIMARY KEY (evaluation_id, case_id)
            );

            CREATE INDEX IF NOT EXISTS idx_support_runs_created_at
                ON support_runs(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_ticket_actions_created_at
                ON ticket_actions(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_evaluation_runs_created_at
                ON evaluation_runs(created_at DESC);
            """
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def start_support_run(database_path: str, run_id: str) -> None:
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO support_runs (run_id, created_at, outcome)
            VALUES (?, ?, 'running')
            """,
            (run_id, _now()),
        )


def record_support_step(
    database_path: str,
    run_id: str,
    sequence: int,
    node_name: str,
    outcome: str,
    duration_ms: int,
    error_type: str | None = None,
) -> None:
    if outcome not in ("success", "failure"):
        raise ValueError("Step outcome must be success or failure.")
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO support_run_steps
                (run_id, sequence, node_name, outcome, duration_ms, error_type, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, sequence, node_name, outcome, duration_ms, error_type, _now()),
        )


def complete_support_run(
    database_path: str,
    run_id: str,
    *,
    category: str | None,
    route: str | None,
    node_trace: list[str],
    ticket_number: str | None,
    ticket_action: str | None,
    outcome: str,
    duration_ms: int,
    error_type: str | None = None,
) -> None:
    if outcome not in ("success", "failure"):
        raise ValueError("Completed run outcome must be success or failure.")
    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            UPDATE support_runs
            SET completed_at = ?, category = ?, route = ?, node_trace = ?,
                ticket_number = COALESCE(?, ticket_number),
                ticket_action = COALESCE(?, ticket_action), outcome = ?,
                duration_ms = ?, error_type = ?
            WHERE run_id = ?
            """,
            (
                _now(),
                category,
                route,
                json.dumps(node_trace),
                ticket_number,
                ticket_action,
                outcome,
                duration_ms,
                error_type,
                run_id,
            ),
        )
        if cursor.rowcount == 0:
            raise LookupError(f"Support run {run_id} was not found.")


def set_run_rating(database_path: str, run_id: str, rating: str) -> None:
    if rating not in RUN_RATINGS:
        raise ValueError(f"Rating must be one of: {', '.join(RUN_RATINGS)}.")
    with _connect(database_path) as connection:
        cursor = connection.execute(
            "UPDATE support_runs SET rating = ? WHERE run_id = ?",
            (rating, run_id),
        )
        if cursor.rowcount == 0:
            raise LookupError(f"Support run {run_id} was not found.")


def get_recent_support_runs(
    database_path: str, limit: int = 50
) -> list[dict[str, Any]]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT run_id, created_at, completed_at, category, route, node_trace,
                   ticket_number, ticket_action, outcome, duration_ms, error_type, rating
            FROM support_runs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["node_trace"] = json.loads(item["node_trace"])
        result.append(item)
    return result


def get_support_metrics(database_path: str) -> dict[str, Any]:
    with _connect(database_path) as connection:
        totals = connection.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN outcome = 'success' THEN 1 ELSE 0 END) AS successful,
                   SUM(CASE WHEN outcome = 'failure' THEN 1 ELSE 0 END) AS failed,
                   AVG(CASE WHEN outcome = 'success' THEN duration_ms END) AS average_duration
            FROM support_runs
            """
        ).fetchone()
        agents = connection.execute(
            """
            SELECT node_name,
                   COUNT(*) AS attempts,
                   SUM(CASE WHEN outcome = 'success' THEN 1 ELSE 0 END) AS successful,
                   SUM(CASE WHEN outcome = 'failure' THEN 1 ELSE 0 END) AS failed,
                   AVG(duration_ms) AS average_duration
            FROM support_run_steps
            GROUP BY node_name
            ORDER BY node_name
            """
        ).fetchall()
        ratings = connection.execute(
            """
            SELECT SUM(CASE WHEN rating = 'positive' THEN 1 ELSE 0 END) AS positive,
                   SUM(CASE WHEN rating = 'negative' THEN 1 ELSE 0 END) AS negative
            FROM support_runs
            """
        ).fetchone()
    return {
        "total": totals["total"] or 0,
        "successful": totals["successful"] or 0,
        "failed": totals["failed"] or 0,
        "average_duration_ms": totals["average_duration"],
        "ratings_positive": ratings["positive"] or 0,
        "ratings_negative": ratings["negative"] or 0,
        "agents": [dict(row) for row in agents],
    }


def log_ticket_action(
    database_path: str,
    ticket_number: str,
    action: str,
    *,
    run_id: str | None = None,
    old_status: str | None = None,
    new_status: str | None = None,
) -> None:
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO ticket_actions
                (run_id, ticket_number, action, old_status, new_status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, ticket_number, action, old_status, new_status, _now()),
        )
        if run_id is not None:
            connection.execute(
                """
                UPDATE support_runs
                SET ticket_number = ?, ticket_action = ?
                WHERE run_id = ?
                """,
                (ticket_number, action, run_id),
            )


def get_recent_ticket_actions(
    database_path: str, limit: int = 50
) -> list[dict[str, Any]]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT run_id, ticket_number, action, old_status, new_status, created_at
            FROM ticket_actions
            ORDER BY created_at DESC, action_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def save_evaluation_results(
    database_path: str,
    evaluation: dict[str, Any],
    cases: list[dict[str, Any]],
) -> None:
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO evaluation_runs (
                evaluation_id, created_at, model, total_cases, completed_cases,
                classification_accuracy, routing_accuracy, average_accuracy,
                average_empathy, average_clarity, judge_failures
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evaluation["evaluation_id"],
                evaluation["created_at"],
                evaluation["model"],
                evaluation["total_cases"],
                evaluation["completed_cases"],
                evaluation["classification_accuracy"],
                evaluation["routing_accuracy"],
                evaluation["average_accuracy"],
                evaluation["average_empathy"],
                evaluation["average_clarity"],
                evaluation["judge_failures"],
            ),
        )
        connection.executemany(
            """
            INSERT INTO evaluation_cases (
                evaluation_id, case_id, expected_category, actual_category,
                expected_route, actual_route, classification_correct,
                routing_correct, accuracy_score, empathy_score, clarity_score,
                judge_error_type, agent_error_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    evaluation["evaluation_id"],
                    case["case_id"],
                    case["expected_category"],
                    case["actual_category"],
                    case["expected_route"],
                    case["actual_route"],
                    int(case["classification_correct"]),
                    int(case["routing_correct"]),
                    case["accuracy_score"],
                    case["empathy_score"],
                    case["clarity_score"],
                    case["judge_error_type"],
                    case["agent_error_type"],
                )
                for case in cases
            ],
        )


def get_recent_evaluations(
    database_path: str, limit: int = 20
) -> list[dict[str, Any]]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT evaluation_id, created_at, model, total_cases, completed_cases,
                   classification_accuracy, routing_accuracy, average_accuracy,
                   average_empathy, average_clarity, judge_failures
            FROM evaluation_runs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_evaluation_cases(
    database_path: str, evaluation_id: str
) -> list[dict[str, Any]]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT case_id, expected_category, actual_category, expected_route,
                   actual_route, classification_correct, routing_correct,
                   accuracy_score, empathy_score, clarity_score,
                   judge_error_type, agent_error_type
            FROM evaluation_cases
            WHERE evaluation_id = ?
            ORDER BY case_id
            """,
            (evaluation_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def create_ticket(
    database_path: str, customer_name: str, issue: str, run_id: str | None = None
) -> str:
    now = _now()
    with _connect(database_path) as connection:
        for _ in range(100):
            ticket_number = f"{secrets.randbelow(1_000_000):06d}"
            try:
                connection.execute(
                    """
                    INSERT INTO support_tickets
                        (ticket_number, customer_name, issue, status, created_at, updated_at)
                    VALUES (?, ?, ?, 'Open', ?, ?)
                    """,
                    (ticket_number, customer_name, issue, now, now),
                )
                connection.execute(
                    """
                    INSERT INTO ticket_actions
                        (run_id, ticket_number, action, new_status, created_at)
                    VALUES (?, ?, 'ticket_created', 'Open', ?)
                    """,
                    (run_id, ticket_number, now),
                )
                if run_id is not None:
                    connection.execute(
                        """
                        UPDATE support_runs
                        SET ticket_number = ?, ticket_action = 'ticket_created'
                        WHERE run_id = ?
                        """,
                        (ticket_number, run_id),
                    )
                return ticket_number
            except sqlite3.IntegrityError as exc:
                if "ticket_number" not in str(exc):
                    raise
        raise RuntimeError("Could not generate a unique ticket number after 100 attempts.")


def get_ticket(database_path: str, ticket_number: str) -> Ticket | None:
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT * FROM support_tickets WHERE ticket_number = ?",
            (ticket_number,),
        ).fetchone()
    return dict(row) if row else None


def get_recent_tickets(database_path: str, limit: int = 20) -> list[Ticket]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT * FROM support_tickets
            ORDER BY created_at DESC, ticket_number DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def update_ticket_status(
    database_path: str, ticket_number: str, status: str
) -> None:
    if status not in TICKET_STATUSES:
        raise ValueError(f"Status must be one of: {', '.join(TICKET_STATUSES)}.")
    now = _now()
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT status FROM support_tickets WHERE ticket_number = ?",
            (ticket_number,),
        ).fetchone()
        if row is None:
            raise LookupError(f"Ticket #{ticket_number} was not found.")
        cursor = connection.execute(
            """
            UPDATE support_tickets
            SET status = ?, updated_at = ?
            WHERE ticket_number = ?
            """,
            (status, now, ticket_number),
        )
        if cursor.rowcount == 0:
            raise LookupError(f"Ticket #{ticket_number} was not found.")
        connection.execute(
            """
            INSERT INTO ticket_actions
                (ticket_number, action, old_status, new_status, created_at)
            VALUES (?, 'status_changed', ?, ?, ?)
            """,
            (ticket_number, row["status"], status, now),
        )

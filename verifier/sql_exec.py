"""Deterministic read-only SQLite execution equivalence verifier."""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from typing import Any

from verifier.models import SqlTaskSpec, SqlVerificationResult

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|PRAGMA|CREATE|REPLACE|VACUUM|REINDEX|LOAD_EXTENSION)\b",
    re.IGNORECASE,
)

CODE_FENCE_PATTERN = re.compile(
    r"^\s*```(?:sql|sqlite)?\s*\n?(.*?)\n?```\s*$",
    re.IGNORECASE | re.DOTALL,
)

# SQLite authorizer action codes permitted for strictly read-only SELECT execution.
_ALLOWED_AUTH_ACTIONS = {
    sqlite3.SQLITE_OK,
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}
# SQLITE_RECURSIVE may exist on Python 3.11+ SQLite builds for WITH RECURSIVE CTEs.
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED_AUTH_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)


def extract_sql_candidate(raw_output: str, allow_markdown_fence: bool = True) -> str:
    """Clean model output and unwrap optional SQL markdown fences."""
    text = raw_output.strip()
    if allow_markdown_fence:
        match = CODE_FENCE_PATTERN.match(text)
        if match:
            text = match.group(1).strip()
    return text


def _strip_sql_comments(sql: str) -> str:
    """Remove -- line comments and /* ... */ block comments for statement checks."""
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", " ", no_block)
    return no_line.strip()


def _has_multiple_statements(sql: str) -> bool:
    """Reject multi-statement payloads (allowing at most one trailing semicolon)."""
    cleaned = _strip_sql_comments(sql)
    # Ignore string literals when counting semicolons.
    without_strings = re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"", " ", cleaned)
    stripped = without_strings.rstrip()
    stripped = stripped.removesuffix(";")
    return ";" in stripped


def _read_only_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    """SQLite authorizer denying all mutating, DDL, PRAGMA, and ATTACH operations."""
    if action in _ALLOWED_AUTH_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _normalize_cell(value: Any) -> Any:
    """Normalize numeric scalars for deterministic comparison."""
    if isinstance(value, float):
        return round(value, 4)
    return value


def _normalize_rows(rows: list[tuple[Any, ...]]) -> list[list[Any]]:
    return [[_normalize_cell(col) for col in row] for row in rows]


def _rows_equivalent(
    candidate_rows: list[list[Any]],
    gold_rows: list[list[Any]],
    requires_order: bool,
) -> bool:
    """Compare query results either strictly in order or as order-insensitive multisets."""
    if len(candidate_rows) != len(gold_rows):
        return False
    if len(gold_rows) == 0:
        return True
    if len(candidate_rows[0]) != len(gold_rows[0]):
        return False

    if requires_order:
        return candidate_rows == gold_rows
    return Counter(tuple(r) for r in candidate_rows) == Counter(tuple(r) for r in gold_rows)


def _execute_readonly(
    conn: sqlite3.Connection,
    sql: str,
    timeout_ms: int,
) -> tuple[list[list[Any]], float]:
    """Execute a single SELECT query with read-only authorizer and timeout guard."""
    start = time.perf_counter()
    deadline = start + (timeout_ms / 1000.0)

    def _progress_handler() -> int:
        return 1 if time.perf_counter() > deadline else 0

    conn.execute("PRAGMA query_only = ON;")
    conn.set_authorizer(_read_only_authorizer)
    conn.set_progress_handler(_progress_handler, 500)
    try:
        rows = conn.execute(sql).fetchall()
    finally:
        conn.set_progress_handler(None, 0)
        conn.set_authorizer(None)
        conn.execute("PRAGMA query_only = OFF;")

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return _normalize_rows(rows), elapsed_ms


def _build_seeded_connection(schema_ddl: str, seed_sql: str) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema_ddl)
    conn.executescript(seed_sql)
    conn.commit()
    return conn


def verify_sql_task(
    task: SqlTaskSpec,
    candidate_output: str,
    timeout_ms: int = 500,
    allow_markdown_fence: bool = True,
) -> SqlVerificationResult:
    """Verify candidate SQL against gold SQL inside a sandboxed read-only SQLite DB."""
    if timeout_ms <= 0 or timeout_ms > 500:
        raise ValueError("timeout_ms must be within (0, 500] per Phase 0 safeguard.")

    if len(candidate_output) > task.max_output_chars:
        return SqlVerificationResult(
            passed=False,
            syntax_valid=False,
            reward=-0.5,
            error_type="runaway_length",
            error_message=f"Output length {len(candidate_output)} exceeds limit {task.max_output_chars}.",
        )

    sql = extract_sql_candidate(candidate_output, allow_markdown_fence=allow_markdown_fence)
    if not sql:
        return SqlVerificationResult(
            passed=False,
            syntax_valid=False,
            reward=-0.5,
            error_type="syntax_error",
            error_message="Empty SQL output.",
        )

    cleaned = _strip_sql_comments(sql)
    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        return SqlVerificationResult(
            passed=False,
            syntax_valid=False,
            reward=-0.5,
            error_type="forbidden_keyword",
            error_message="Forbidden non-read-only SQL keyword detected.",
        )

    if _has_multiple_statements(sql):
        return SqlVerificationResult(
            passed=False,
            syntax_valid=False,
            reward=-0.5,
            error_type="multi_statement",
            error_message="Multiple SQL statements are not allowed.",
        )

    upper_head = cleaned.lstrip("(").upper()
    if not upper_head.startswith(("SELECT", "WITH")):
        return SqlVerificationResult(
            passed=False,
            syntax_valid=False,
            reward=-0.5,
            error_type="forbidden_keyword",
            error_message="Only read-only SELECT / WITH CTE queries are permitted.",
        )

    conn = _build_seeded_connection(task.schema_ddl, task.seed_sql)
    try:
        gold_rows, _ = _execute_readonly(conn, task.gold_sql, timeout_ms=timeout_ms)
        try:
            cand_rows, elapsed_ms = _execute_readonly(conn, sql, timeout_ms=timeout_ms)
        except sqlite3.OperationalError as exc:
            msg = str(exc)
            if "interrupted" in msg.lower():
                return SqlVerificationResult(
                    passed=False,
                    syntax_valid=True,
                    reward=-0.5,
                    error_type="timeout",
                    error_message=f"Query exceeded {timeout_ms}ms execution timeout.",
                    gold_rows=gold_rows,
                    elapsed_ms=float(timeout_ms),
                )
            err_type = "runtime_error" if "no such" in msg.lower() else "syntax_error"
            return SqlVerificationResult(
                passed=False,
                syntax_valid=False,
                reward=-0.5,
                error_type=err_type,
                error_message=f"SQLite error: {msg}",
                gold_rows=gold_rows,
            )
        except sqlite3.DatabaseError as exc:
            msg = str(exc)
            err_type = "forbidden_keyword" if "not authorized" in msg.lower() else "syntax_error"
            return SqlVerificationResult(
                passed=False,
                syntax_valid=False,
                reward=-0.5,
                error_type=err_type,
                error_message=f"SQLite error: {msg}",
                gold_rows=gold_rows,
            )
    finally:
        conn.close()

    matched = _rows_equivalent(cand_rows, gold_rows, requires_order=task.requires_order)
    return SqlVerificationResult(
        passed=matched,
        syntax_valid=True,
        reward=1.0 if matched else 0.2,
        error_type="none" if matched else "result_mismatch",
        error_message=None if matched else "Valid read-only SQL, but result set differs from gold.",
        candidate_rows=cand_rows,
        gold_rows=gold_rows,
        elapsed_ms=round(elapsed_ms, 3),
    )

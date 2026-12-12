"""Deterministic JSON Schema and cross-field business invariant verifier."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import date, datetime
from typing import Any

from jsonschema import Draft202012Validator

from verifier.models import JsonTaskSpec, JsonVerificationResult

JSON_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$",
    re.IGNORECASE | re.DOTALL,
)

InvariantFn = Callable[[dict[str, Any]], str | None]


def _check_invoice_line_items_sum(data: dict[str, Any]) -> str | None:
    items = data.get("line_items")
    grand_total = data.get("grand_total")
    if not isinstance(items, list) or grand_total is None:
        return "Missing 'line_items' or 'grand_total' for sum invariant."
    computed = round(sum(float(i["qty"]) * float(i["unit_price"]) for i in items), 2)
    declared = round(float(grand_total), 2)
    if abs(computed - declared) > 0.01:
        return f"sum(qty * unit_price)={computed:.2f} != grand_total={declared:.2f}"
    return None


def _check_invoice_subtotal_tax_total(data: dict[str, Any]) -> str | None:
    items = data.get("line_items")
    if not isinstance(items, list):
        return "'line_items' must be a list."
    computed_sub = round(sum(float(i["qty"]) * float(i["unit_price"]) for i in items), 2)
    declared_sub = round(float(data["subtotal"]), 2)
    if abs(computed_sub - declared_sub) > 0.01:
        return f"sum(qty * unit_price)={computed_sub:.2f} != subtotal={declared_sub:.2f}"
    tax = float(data.get("tax_amount", 0.0))
    discount = float(data.get("discount_amount", 0.0))
    expected_grand = round(declared_sub + tax - discount, 2)
    declared_grand = round(float(data["grand_total"]), 2)
    if abs(expected_grand - declared_grand) > 0.01:
        return (
            f"subtotal + tax - discount ({expected_grand:.2f}) != grand_total ({declared_grand:.2f})"
        )
    return None


def _check_checkout_after_checkin(data: dict[str, Any]) -> str | None:
    try:
        checkin = date.fromisoformat(str(data["checkin"]))
        checkout = date.fromisoformat(str(data["checkout"]))
    except (KeyError, ValueError) as exc:
        return f"Invalid ISO date for checkin/checkout: {exc}"
    if checkout <= checkin:
        return f"checkout ({checkout}) must be strictly after checkin ({checkin})."
    return None


def _check_nights_matches_dates(data: dict[str, Any]) -> str | None:
    try:
        checkin = date.fromisoformat(str(data["checkin"]))
        checkout = date.fromisoformat(str(data["checkout"]))
        nights = int(data["nights"])
    except (KeyError, ValueError, TypeError) as exc:
        return f"Invalid dates or nights count: {exc}"
    expected_nights = (checkout - checkin).days
    if nights != expected_nights:
        return f"nights ({nights}) != (checkout - checkin).days ({expected_nights})."
    return None


def _check_positive_quantities_and_prices(data: dict[str, Any]) -> str | None:
    for idx, item in enumerate(data.get("line_items", [])):
        if float(item["qty"]) <= 0:
            return f"line_items[{idx}].qty must be > 0."
        if float(item["unit_price"]) < 0:
            return f"line_items[{idx}].unit_price must be >= 0."
    return None


def _check_incident_resolved_after_created(data: dict[str, Any]) -> str | None:
    status = str(data.get("status", "")).lower()
    created_raw = data.get("created_at")
    resolved_raw = data.get("resolved_at")
    if status in {"resolved", "closed"}:
        if not resolved_raw:
            return "resolved_at is required when status is resolved/closed."
        try:
            created = datetime.fromisoformat(str(created_raw))
            resolved = datetime.fromisoformat(str(resolved_raw))
        except ValueError as exc:
            return f"Invalid ISO timestamp in incident log: {exc}"
        if resolved < created:
            return f"resolved_at ({resolved_raw}) precedes created_at ({created_raw})."
    return None


def _check_incident_sla_breach_consistent(data: dict[str, Any]) -> str | None:
    res_mins = data.get("resolution_minutes")
    sla_mins = data.get("sla_target_minutes")
    breached = data.get("breached_sla")
    if res_mins is None or sla_mins is None or breached is None:
        return "Missing SLA fields for consistency check."
    expected = float(res_mins) > float(sla_mins)
    if bool(breached) != expected:
        return (
            f"breached_sla={breached} contradicts resolution_minutes={res_mins} vs sla={sla_mins}."
        )
    return None


def _check_ledger_debits_equal_credits(data: dict[str, Any]) -> str | None:
    entries = data.get("entries", [])
    total_debit = round(sum(float(e["debit"]) for e in entries), 2)
    total_credit = round(sum(float(e["credit"]) for e in entries), 2)
    if abs(total_debit - total_credit) > 0.01:
        return f"Unbalanced ledger: debits ({total_debit:.2f}) != credits ({total_credit:.2f})."
    return None


def _check_refund_not_exceeding_captured(data: dict[str, Any]) -> str | None:
    captured = float(data["captured_amount"])
    refund = float(data["refund_amount"])
    if refund > captured + 1e-6:
        return f"refund_amount ({refund:.2f}) exceeds captured_amount ({captured:.2f})."
    return None


INVARIANT_REGISTRY: dict[str, InvariantFn] = {
    "invoice_line_items_sum": _check_invoice_line_items_sum,
    "invoice_subtotal_tax_total": _check_invoice_subtotal_tax_total,
    "checkout_after_checkin": _check_checkout_after_checkin,
    "nights_matches_dates": _check_nights_matches_dates,
    "positive_quantities_and_prices": _check_positive_quantities_and_prices,
    "incident_resolved_after_created": _check_incident_resolved_after_created,
    "incident_sla_breach_consistent": _check_incident_sla_breach_consistent,
    "ledger_debits_equal_credits": _check_ledger_debits_equal_credits,
    "refund_not_exceeding_captured": _check_refund_not_exceeding_captured,
}


def extract_json_candidate(raw_output: str, allow_markdown_fence: bool = True) -> str:
    """Clean model output and unwrap optional JSON markdown fences."""
    text = raw_output.strip()
    if allow_markdown_fence:
        match = JSON_FENCE_PATTERN.match(text)
        if match:
            text = match.group(1).strip()
    return text


def verify_json_task(
    task: JsonTaskSpec,
    candidate_output: str,
    allow_markdown_fence: bool = True,
) -> JsonVerificationResult:
    """Verify JSON syntax, JSON Schema compliance, and cross-field business invariants."""
    start = time.perf_counter()

    if len(candidate_output) > task.max_output_chars:
        return JsonVerificationResult(
            passed=False,
            syntax_valid=False,
            schema_valid=False,
            reward=-0.5,
            error_type="runaway_length",
            violations=[
                f"Output length {len(candidate_output)} exceeds limit {task.max_output_chars}."
            ],
            elapsed_ms=round((time.perf_counter() - start) * 1000.0, 3),
        )

    cleaned = extract_json_candidate(candidate_output, allow_markdown_fence=allow_markdown_fence)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return JsonVerificationResult(
            passed=False,
            syntax_valid=False,
            schema_valid=False,
            reward=-0.5,
            error_type="invalid_json",
            violations=[f"JSON parse error: {exc}"],
            elapsed_ms=round((time.perf_counter() - start) * 1000.0, 3),
        )

    if not isinstance(parsed, dict):
        return JsonVerificationResult(
            passed=False,
            syntax_valid=True,
            schema_valid=False,
            reward=-0.5,
            error_type="schema_violation",
            violations=["Root JSON value must be an object."],
            elapsed_ms=round((time.perf_counter() - start) * 1000.0, 3),
        )

    validator = Draft202012Validator(task.json_schema)
    schema_errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
    if schema_errors:
        violations = [
            f"Schema error at {'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
            for err in schema_errors
        ]
        return JsonVerificationResult(
            passed=False,
            syntax_valid=True,
            schema_valid=False,
            reward=-0.5,
            error_type="schema_violation",
            violations=violations,
            parsed_payload=parsed,
            elapsed_ms=round((time.perf_counter() - start) * 1000.0, 3),
        )

    invariant_violations: list[str] = []
    for inv_name in task.invariant_names:
        fn = INVARIANT_REGISTRY.get(inv_name)
        if fn is None:
            invariant_violations.append(f"Unknown invariant '{inv_name}'.")
            continue
        msg = fn(parsed)
        if msg is not None:
            invariant_violations.append(f"[{inv_name}] {msg}")

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
    if invariant_violations:
        return JsonVerificationResult(
            passed=False,
            syntax_valid=True,
            schema_valid=True,
            reward=0.2,
            error_type="invariant_violation",
            violations=invariant_violations,
            parsed_payload=parsed,
            elapsed_ms=elapsed_ms,
        )

    return JsonVerificationResult(
        passed=True,
        syntax_valid=True,
        schema_valid=True,
        reward=1.0,
        error_type="none",
        violations=[],
        parsed_payload=parsed,
        elapsed_ms=elapsed_ms,
    )

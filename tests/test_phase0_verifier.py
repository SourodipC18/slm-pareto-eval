"""Phase 0 tests: deterministic SQL/JSON verifiers and schema-disjoint split hygiene."""

import pytest

from verifier import (
    JsonTaskSpec,
    SqlTaskSpec,
    assert_schema_disjoint,
    build_schema_disjoint_splits,
    verify_json_task,
    verify_sql_task,
)


@pytest.fixture
def mobility_sql_task() -> SqlTaskSpec:
    ddl = """
    CREATE TABLE zones (zone_id INTEGER PRIMARY KEY, borough TEXT, zone_name TEXT, is_airport INTEGER);
    CREATE TABLE observations (
        zone_id INTEGER, ts TEXT, pickups INTEGER, avg_fare_usd REAL,
        precip_mm REAL, is_missing_gap INTEGER
    );
    """
    seed = """
    INSERT INTO zones VALUES
        (132, 'Queens', 'JFK Airport', 1),
        (138, 'Queens', 'LaGuardia Airport', 1),
        (161, 'Manhattan', 'Midtown Center', 0);
    INSERT INTO observations VALUES
        (132, '2024-05-01T14:00Z', 290, 62.5, 4.2, 0),
        (138, '2024-05-01T14:00Z', 210, 48.0, 3.1, 0),
        (161, '2024-05-01T14:00Z', 540, 19.4, 4.2, 0),
        (161, '2024-05-01T15:00Z', 0, 0.0, 0.0, 1);
    """
    return SqlTaskSpec(
        task_id="test-sql-01",
        schema_id="mobility_nyc",
        split="train",
        title="Airport pickups on rainy hours",
        prompt="Return zone_name and total pickups for airport zones when precip_mm > 2.0.",
        schema_ddl=ddl,
        seed_sql=seed,
        gold_sql=(
            "SELECT z.zone_name, SUM(o.pickups) AS total_pickups "
            "FROM observations o JOIN zones z ON o.zone_id = z.zone_id "
            "WHERE z.is_airport = 1 AND o.precip_mm > 2.0 "
            "GROUP BY z.zone_name;"
        ),
        requires_order=False,
    )


@pytest.fixture
def invoice_json_task() -> JsonTaskSpec:
    schema = {
        "type": "object",
        "required": ["booking_id", "checkin", "checkout", "nights", "line_items", "grand_total"],
        "additionalProperties": False,
        "properties": {
            "booking_id": {"type": "string"},
            "checkin": {"type": "string"},
            "checkout": {"type": "string"},
            "nights": {"type": "integer", "minimum": 1},
            "line_items": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["item", "qty", "unit_price"],
                    "properties": {
                        "item": {"type": "string"},
                        "qty": {"type": "number"},
                        "unit_price": {"type": "number"},
                    },
                },
            },
            "grand_total": {"type": "number"},
        },
    }
    return JsonTaskSpec(
        task_id="test-json-01",
        schema_id="hotel_bookings",
        split="val",
        title="Booking invoice extraction",
        prompt="Extract structured booking invoice.",
        raw_text="Booking BK-4012 from 2026-12-15 to 2026-12-18 (3 nights): 3x Room @ 120, 1x Fee @ 45. Total 405.",
        json_schema=schema,
        invariant_names=[
            "checkout_after_checkin",
            "nights_matches_dates",
            "positive_quantities_and_prices",
            "invoice_line_items_sum",
        ],
        gold_json={
            "booking_id": "BK-4012",
            "checkin": "2026-12-15",
            "checkout": "2026-12-18",
            "nights": 3,
            "line_items": [
                {"item": "Room Night", "qty": 3, "unit_price": 120.0},
                {"item": "Cleaning Fee", "qty": 1, "unit_price": 45.0},
            ],
            "grand_total": 405.0,
        },
    )


def test_sql_gold_and_order_insensitive_cte(mobility_sql_task: SqlTaskSpec) -> None:
    res_gold = verify_sql_task(mobility_sql_task, mobility_sql_task.gold_sql)
    assert res_gold.passed is True
    assert res_gold.reward == 1.0
    assert res_gold.error_type == "none"

    # Reversed order + WITH CTE should pass when requires_order=False
    cte_sql = """
    WITH rainy_airports AS (
        SELECT z.zone_name, o.pickups
        FROM observations o
        JOIN zones z ON o.zone_id = z.zone_id
        WHERE z.is_airport = 1 AND o.precip_mm > 2.0
    )
    SELECT zone_name, SUM(pickups) FROM rainy_airports GROUP BY zone_name ORDER BY zone_name DESC;
    """
    res_cte = verify_sql_task(mobility_sql_task, cte_sql)
    assert res_cte.passed is True
    assert res_cte.reward == 1.0


def test_sql_blocks_mutations_multi_statements_and_timeouts(mobility_sql_task: SqlTaskSpec) -> None:
    for bad_sql, expected_err in [
        ("DROP TABLE zones;", "forbidden_keyword"),
        ("SELECT * FROM zones; DELETE FROM zones;", "forbidden_keyword"),
        ("SELECT * FROM zones; SELECT * FROM observations;", "multi_statement"),
        ("SELECT bogus_col FROM zones;", "runtime_error"),
        ("SELECT * FROM", "syntax_error"),
        ("SELECT 1 " + ("x" * 2500), "runaway_length"),
    ]:
        res = verify_sql_task(mobility_sql_task, bad_sql)
        assert res.passed is False
        assert res.reward == -0.5
        assert res.error_type == expected_err

    # Recursive CTE infinite-ish loop must be interrupted <= 500ms
    heavy_cte = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 50000000) "
        "SELECT COUNT(*) FROM cnt;"
    )
    res_timeout = verify_sql_task(mobility_sql_task, heavy_cte, timeout_ms=50)
    assert res_timeout.passed is False
    assert res_timeout.error_type == "timeout"
    assert res_timeout.reward == -0.5


def test_sql_valid_syntax_mismatch_gets_partial_credit(mobility_sql_task: SqlTaskSpec) -> None:
    wrong_but_valid = "SELECT z.zone_name, SUM(o.pickups) FROM observations o JOIN zones z ON o.zone_id = z.zone_id GROUP BY z.zone_name;"
    res = verify_sql_task(mobility_sql_task, wrong_but_valid)
    assert res.passed is False
    assert res.syntax_valid is True
    assert res.reward == 0.2
    assert res.error_type == "result_mismatch"


def test_json_gold_schema_and_invariants(invoice_json_task: JsonTaskSpec) -> None:
    import json

    res_gold = verify_json_task(invoice_json_task, json.dumps(invoice_json_task.gold_json))
    assert res_gold.passed is True
    assert res_gold.reward == 1.0

    # Break grand_total -> schema valid, invariant violation (+0.2)
    bad_sum = dict(invoice_json_task.gold_json)
    bad_sum["grand_total"] = 999.0
    res_inv = verify_json_task(invoice_json_task, json.dumps(bad_sum))
    assert res_inv.passed is False
    assert res_inv.schema_valid is True
    assert res_inv.reward == 0.2
    assert res_inv.error_type == "invariant_violation"

    # Break date order -> invariant violation
    bad_dates = dict(invoice_json_task.gold_json)
    bad_dates["checkout"] = "2026-12-10"
    res_dates = verify_json_task(invoice_json_task, json.dumps(bad_dates))
    assert res_dates.passed is False
    assert res_dates.error_type == "invariant_violation"

    # Break JSON schema -> -0.5
    bad_schema = dict(invoice_json_task.gold_json)
    del bad_schema["booking_id"]
    res_schema = verify_json_task(invoice_json_task, json.dumps(bad_schema))
    assert res_schema.passed is False
    assert res_schema.schema_valid is False
    assert res_schema.reward == -0.5
    assert res_schema.error_type == "schema_violation"


def test_schema_disjoint_split_hygiene(
    mobility_sql_task: SqlTaskSpec, invoice_json_task: JsonTaskSpec
) -> None:
    test_task = mobility_sql_task.model_copy(
        update={"task_id": "t2", "schema_id": "fintech_ledger", "split": "test"}
    )
    train, val, test = build_schema_disjoint_splits([mobility_sql_task, invoice_json_task, test_task])
    assert len(train) == 1 and len(val) == 1 and len(test) == 1

    leaking_test = mobility_sql_task.model_copy(update={"task_id": "leak", "split": "test"})
    with pytest.raises(ValueError, match="Schema leakage"):
        assert_schema_disjoint([mobility_sql_task], [invoice_json_task], [leaking_test])

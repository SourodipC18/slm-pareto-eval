"""Schema-disjoint multi-domain task registry for Track A (SQL) and Track B (JSON)."""

from __future__ import annotations

from verifier.models import JsonTaskSpec, SqlTaskSpec


def build_sql_task_registry() -> list[SqlTaskSpec]:
    """Return multi-table SQL tasks across strictly schema-disjoint train/val/test splits."""
    tasks: list[SqlTaskSpec] = []

    # ------------------------------------------------------------------
    # TRAIN SCHEMA 1: mobility_nyc
    # ------------------------------------------------------------------
    mobility_ddl = """
    CREATE TABLE zones (
        zone_id INTEGER PRIMARY KEY,
        borough TEXT NOT NULL,
        zone_name TEXT NOT NULL,
        is_airport INTEGER NOT NULL
    );
    CREATE TABLE observations (
        obs_id INTEGER PRIMARY KEY,
        zone_id INTEGER NOT NULL,
        ts TEXT NOT NULL,
        pickups INTEGER NOT NULL,
        avg_fare_usd REAL NOT NULL,
        precip_mm REAL NOT NULL,
        is_missing_gap INTEGER NOT NULL
    );
    CREATE TABLE weather_alerts (
        alert_id INTEGER PRIMARY KEY,
        borough TEXT NOT NULL,
        alert_ts TEXT NOT NULL,
        severity TEXT NOT NULL
    );
    """
    mobility_seed = """
    INSERT INTO zones VALUES
        (132, 'Queens', 'JFK Airport', 1),
        (138, 'Queens', 'LaGuardia Airport', 1),
        (161, 'Manhattan', 'Midtown Center', 0),
        (186, 'Manhattan', 'Penn Station', 0),
        (230, 'Manhattan', 'Times Sq', 0);
    INSERT INTO observations VALUES
        (1, 132, '2024-05-01T14:00Z', 290, 62.50, 4.2, 0),
        (2, 132, '2024-05-01T15:00Z', 310, 64.00, 0.0, 0),
        (3, 138, '2024-05-01T14:00Z', 210, 48.00, 3.1, 0),
        (4, 161, '2024-05-01T14:00Z', 540, 19.40, 4.2, 0),
        (5, 161, '2024-05-01T15:00Z', 0, 0.00, 0.0, 1),
        (6, 186, '2024-05-01T14:00Z', 420, 21.80, 0.5, 0),
        (7, 230, '2024-05-01T14:00Z', 610, 23.10, 4.2, 0);
    INSERT INTO weather_alerts VALUES
        (10, 'Queens', '2024-05-01T14:00Z', 'high'),
        (11, 'Manhattan', '2024-05-01T14:00Z', 'moderate');
    """
    tasks.extend(
        [
            SqlTaskSpec(
                task_id="sql-train-mob-01",
                schema_id="mobility_nyc",
                split="train",
                title="Rainy Airport Pickups",
                prompt="Return zone_name and total pickups for airport zones on hours where precip_mm > 2.0, ordered by total_pickups descending.",
                schema_ddl=mobility_ddl,
                seed_sql=mobility_seed,
                gold_sql=(
                    "SELECT z.zone_name, SUM(o.pickups) AS total_pickups "
                    "FROM observations o JOIN zones z ON o.zone_id = z.zone_id "
                    "WHERE z.is_airport = 1 AND o.precip_mm > 2.0 "
                    "GROUP BY z.zone_name ORDER BY total_pickups DESC;"
                ),
                requires_order=True,
                difficulty="easy",
            ),
            SqlTaskSpec(
                task_id="sql-train-mob-02",
                schema_id="mobility_nyc",
                split="train",
                title="Borough Mean Fare (Non-Gap)",
                prompt="List each borough and average fare rounded to 2 decimals across non-gap hours (is_missing_gap = 0) with pickups >= 250.",
                schema_ddl=mobility_ddl,
                seed_sql=mobility_seed,
                gold_sql=(
                    "SELECT z.borough, ROUND(AVG(o.avg_fare_usd), 2) AS mean_fare "
                    "FROM observations o JOIN zones z ON o.zone_id = z.zone_id "
                    "WHERE o.is_missing_gap = 0 AND o.pickups >= 250 "
                    "GROUP BY z.borough;"
                ),
                requires_order=False,
                difficulty="medium",
            ),
            SqlTaskSpec(
                task_id="sql-train-mob-03",
                schema_id="mobility_nyc",
                split="train",
                title="Alert Hour Zone Revenue",
                prompt="For observations matching a weather_alert at the exact same borough and timestamp, return zone_name and estimated revenue (pickups * avg_fare_usd) for high severity alerts.",
                schema_ddl=mobility_ddl,
                seed_sql=mobility_seed,
                gold_sql=(
                    "SELECT z.zone_name, ROUND(SUM(o.pickups * o.avg_fare_usd), 2) AS est_revenue "
                    "FROM observations o "
                    "JOIN zones z ON o.zone_id = z.zone_id "
                    "JOIN weather_alerts w ON z.borough = w.borough AND o.ts = w.alert_ts "
                    "WHERE w.severity = 'high' AND o.is_missing_gap = 0 "
                    "GROUP BY z.zone_name;"
                ),
                requires_order=False,
                difficulty="hard",
            ),
        ]
    )

    # ------------------------------------------------------------------
    # TRAIN SCHEMA 2: saas_billing
    # ------------------------------------------------------------------
    saas_ddl = """
    CREATE TABLE accounts (
        account_id INTEGER PRIMARY KEY,
        company_name TEXT NOT NULL,
        segment TEXT NOT NULL
    );
    CREATE TABLE subscriptions (
        sub_id INTEGER PRIMARY KEY,
        account_id INTEGER NOT NULL,
        plan_tier TEXT NOT NULL,
        mrr_usd REAL NOT NULL,
        status TEXT NOT NULL
    );
    CREATE TABLE invoices (
        invoice_id INTEGER PRIMARY KEY,
        sub_id INTEGER NOT NULL,
        billed_usd REAL NOT NULL,
        paid INTEGER NOT NULL
    );
    """
    saas_seed = """
    INSERT INTO accounts VALUES
        (1, 'Acme AI', 'enterprise'),
        (2, 'Beta Labs', 'startup'),
        (3, 'CloudNine', 'enterprise');
    INSERT INTO subscriptions VALUES
        (10, 1, 'scale', 2400.0, 'active'),
        (11, 2, 'pro', 450.0, 'active'),
        (12, 3, 'scale', 3100.0, 'churned');
    INSERT INTO invoices VALUES
        (100, 10, 2400.0, 1),
        (101, 10, 2400.0, 1),
        (102, 11, 450.0, 0),
        (103, 12, 3100.0, 1);
    """
    tasks.extend(
        [
            SqlTaskSpec(
                task_id="sql-train-saas-01",
                schema_id="saas_billing",
                split="train",
                title="Active Enterprise Paid Revenue",
                prompt="Return company_name and total paid invoice amount for active enterprise accounts.",
                schema_ddl=saas_ddl,
                seed_sql=saas_seed,
                gold_sql=(
                    "SELECT a.company_name, SUM(i.billed_usd) AS total_paid "
                    "FROM accounts a "
                    "JOIN subscriptions s ON a.account_id = s.account_id "
                    "JOIN invoices i ON s.sub_id = i.sub_id "
                    "WHERE a.segment = 'enterprise' AND s.status = 'active' AND i.paid = 1 "
                    "GROUP BY a.company_name;"
                ),
                requires_order=False,
                difficulty="medium",
            ),
            SqlTaskSpec(
                task_id="sql-train-saas-02",
                schema_id="saas_billing",
                split="train",
                title="Unpaid Invoice Count by Segment",
                prompt="Return each account segment and the count of unpaid invoices (paid = 0), ordered by unpaid_count descending.",
                schema_ddl=saas_ddl,
                seed_sql=saas_seed,
                gold_sql=(
                    "SELECT a.segment, COUNT(i.invoice_id) AS unpaid_count "
                    "FROM accounts a "
                    "JOIN subscriptions s ON a.account_id = s.account_id "
                    "JOIN invoices i ON s.sub_id = i.sub_id "
                    "WHERE i.paid = 0 "
                    "GROUP BY a.segment ORDER BY unpaid_count DESC;"
                ),
                requires_order=True,
                difficulty="easy",
            ),
        ]
    )

    # ------------------------------------------------------------------
    # TRAIN SCHEMA 3: ecommerce_orders
    # ------------------------------------------------------------------
    ecom_ddl = """
    CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, region TEXT, tier TEXT);
    CREATE TABLE products (product_id INTEGER PRIMARY KEY, category TEXT, sku TEXT);
    CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT);
    CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, qty INTEGER, unit_price REAL);
    """
    ecom_seed = """
    INSERT INTO customers VALUES (1, 'US', 'vip'), (2, 'EU', 'standard'), (3, 'US', 'standard');
    INSERT INTO products VALUES (10, 'compute', 'GPU-A10'), (11, 'storage', 'NVME-4T');
    INSERT INTO orders VALUES (100, 1, 'completed'), (101, 2, 'completed'), (102, 3, 'cancelled');
    INSERT INTO order_items VALUES (100, 10, 2, 500.0), (100, 11, 1, 200.0), (101, 11, 3, 200.0), (102, 10, 4, 500.0);
    """
    tasks.extend(
        [
            SqlTaskSpec(
                task_id="sql-train-ecom-01",
                schema_id="ecommerce_orders",
                split="train",
                title="Completed Category GMV",
                prompt="Compute total GMV (qty * unit_price) per product category for completed orders only, ordered by gmv descending.",
                schema_ddl=ecom_ddl,
                seed_sql=ecom_seed,
                gold_sql=(
                    "SELECT p.category, SUM(oi.qty * oi.unit_price) AS gmv "
                    "FROM order_items oi "
                    "JOIN orders o ON oi.order_id = o.order_id "
                    "JOIN products p ON oi.product_id = p.product_id "
                    "WHERE o.status = 'completed' "
                    "GROUP BY p.category ORDER BY gmv DESC;"
                ),
                requires_order=True,
                difficulty="medium",
            ),
            SqlTaskSpec(
                task_id="sql-train-ecom-02",
                schema_id="ecommerce_orders",
                split="train",
                title="US Completed Order Total",
                prompt="Return customer_id and total completed spend for US customers having spend > 1000.",
                schema_ddl=ecom_ddl,
                seed_sql=ecom_seed,
                gold_sql=(
                    "SELECT c.customer_id, SUM(oi.qty * oi.unit_price) AS spend "
                    "FROM customers c "
                    "JOIN orders o ON c.customer_id = o.customer_id "
                    "JOIN order_items oi ON o.order_id = oi.order_id "
                    "WHERE c.region = 'US' AND o.status = 'completed' "
                    "GROUP BY c.customer_id HAVING SUM(oi.qty * oi.unit_price) > 1000;"
                ),
                requires_order=False,
                difficulty="hard",
            ),
        ]
    )

    # ------------------------------------------------------------------
    # VAL SCHEMA 1: logistics_fleet (Unseen during SFT/RL training)
    # ------------------------------------------------------------------
    fleet_ddl = """
    CREATE TABLE depots (depot_id INTEGER PRIMARY KEY, city TEXT, capacity INTEGER);
    CREATE TABLE vehicles (vehicle_id INTEGER PRIMARY KEY, depot_id INTEGER, fuel_type TEXT);
    CREATE TABLE shipments (
        shipment_id INTEGER PRIMARY KEY,
        vehicle_id INTEGER,
        distance_km REAL,
        on_time INTEGER,
        freight_usd REAL
    );
    """
    fleet_seed = """
    INSERT INTO depots VALUES (1, 'Chicago', 40), (2, 'Dallas', 25);
    INSERT INTO vehicles VALUES (10, 1, 'ev'), (11, 1, 'diesel'), (12, 2, 'ev');
    INSERT INTO shipments VALUES
        (100, 10, 120.0, 1, 800.0),
        (101, 10, 95.0, 1, 650.0),
        (102, 11, 310.0, 0, 1400.0),
        (103, 12, 150.0, 1, 900.0);
    """
    tasks.extend(
        [
            SqlTaskSpec(
                task_id="sql-val-fleet-01",
                schema_id="logistics_fleet",
                split="val",
                title="EV Freight Revenue by City",
                prompt="Return depot city and total freight_usd for EV vehicles across on-time shipments (on_time = 1).",
                schema_ddl=fleet_ddl,
                seed_sql=fleet_seed,
                gold_sql=(
                    "SELECT d.city, SUM(s.freight_usd) AS ev_revenue "
                    "FROM shipments s "
                    "JOIN vehicles v ON s.vehicle_id = v.vehicle_id "
                    "JOIN depots d ON v.depot_id = d.depot_id "
                    "WHERE v.fuel_type = 'ev' AND s.on_time = 1 "
                    "GROUP BY d.city;"
                ),
                requires_order=False,
                difficulty="medium",
            ),
            SqlTaskSpec(
                task_id="sql-val-fleet-02",
                schema_id="logistics_fleet",
                split="val",
                title="Depot On-Time Rate",
                prompt="For each depot city, compute the percentage of on-time shipments rounded to 1 decimal place.",
                schema_ddl=fleet_ddl,
                seed_sql=fleet_seed,
                gold_sql=(
                    "SELECT d.city, ROUND(100.0 * AVG(s.on_time), 1) AS on_time_pct "
                    "FROM shipments s "
                    "JOIN vehicles v ON s.vehicle_id = v.vehicle_id "
                    "JOIN depots d ON v.depot_id = d.depot_id "
                    "GROUP BY d.city;"
                ),
                requires_order=False,
                difficulty="hard",
            ),
        ]
    )

    # ------------------------------------------------------------------
    # TEST SCHEMA 1: fintech_ledger (Strictly held-out unseen schema)
    # ------------------------------------------------------------------
    fintech_ddl = """
    CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, owner_country TEXT, kyc_tier TEXT);
    CREATE TABLE transfers (
        transfer_id INTEGER PRIMARY KEY,
        sender_wallet_id INTEGER,
        currency TEXT,
        amount_usd REAL,
        status TEXT
    );
    CREATE TABLE disputes (
        dispute_id INTEGER PRIMARY KEY,
        transfer_id INTEGER,
        reason TEXT,
        resolved_in_favor_sender INTEGER
    );
    """
    fintech_seed = """
    INSERT INTO wallets VALUES (1, 'US', 'tier2'), (2, 'UK', 'tier2'), (3, 'DE', 'tier1');
    INSERT INTO transfers VALUES
        (10, 1, 'USD', 1500.0, 'settled'),
        (11, 1, 'USD', 800.0, 'reversed'),
        (12, 2, 'GBP', 2200.0, 'settled'),
        (13, 3, 'EUR', 300.0, 'pending');
    INSERT INTO disputes VALUES
        (500, 11, 'unauthorized', 1),
        (501, 12, 'duplicate', 0);
    """
    tasks.extend(
        [
            SqlTaskSpec(
                task_id="sql-test-fin-01",
                schema_id="fintech_ledger",
                split="test",
                title="Settled Volume by Country",
                prompt="Return owner_country and total settled transfer amount_usd for tier2 KYC wallets, ordered descending by volume.",
                schema_ddl=fintech_ddl,
                seed_sql=fintech_seed,
                gold_sql=(
                    "SELECT w.owner_country, SUM(t.amount_usd) AS settled_vol "
                    "FROM transfers t "
                    "JOIN wallets w ON t.sender_wallet_id = w.wallet_id "
                    "WHERE t.status = 'settled' AND w.kyc_tier = 'tier2' "
                    "GROUP BY w.owner_country ORDER BY settled_vol DESC;"
                ),
                requires_order=True,
                difficulty="medium",
            ),
            SqlTaskSpec(
                task_id="sql-test-fin-02",
                schema_id="fintech_ledger",
                split="test",
                title="Disputed Transfer Countries",
                prompt="Return distinct owner_country values that had a dispute resolved in favor of the sender (resolved_in_favor_sender = 1).",
                schema_ddl=fintech_ddl,
                seed_sql=fintech_seed,
                gold_sql=(
                    "SELECT DISTINCT w.owner_country "
                    "FROM disputes d "
                    "JOIN transfers t ON d.transfer_id = t.transfer_id "
                    "JOIN wallets w ON t.sender_wallet_id = w.wallet_id "
                    "WHERE d.resolved_in_favor_sender = 1;"
                ),
                requires_order=False,
                difficulty="hard",
            ),
        ]
    )

    # ------------------------------------------------------------------
    # TEST SCHEMA 2: airport_ground (Strictly held-out unseen schema)
    # ------------------------------------------------------------------
    airport_ddl = """
    CREATE TABLE gates (gate_id INTEGER PRIMARY KEY, terminal TEXT, widebody_capable INTEGER);
    CREATE TABLE flights (
        flight_id INTEGER PRIMARY KEY,
        gate_id INTEGER,
        carrier TEXT,
        delay_min INTEGER,
        cancelled INTEGER
    );
    CREATE TABLE turnaround_logs (
        log_id INTEGER PRIMARY KEY,
        flight_id INTEGER,
        turnaround_min INTEGER
    );
    """
    airport_seed = """
    INSERT INTO gates VALUES (1, 'T1', 1), (2, 'T1', 0), (3, 'T4', 1);
    INSERT INTO flights VALUES
        (101, 1, 'Delta', 12, 0),
        (102, 2, 'Delta', 45, 0),
        (103, 3, 'United', 5, 0),
        (104, 3, 'United', 90, 1);
    INSERT INTO turnaround_logs VALUES
        (1, 101, 48),
        (2, 102, 62),
        (3, 103, 39),
        (4, 104, 0);
    """
    tasks.extend(
        [
            SqlTaskSpec(
                task_id="sql-test-air-01",
                schema_id="airport_ground",
                split="test",
                title="Widebody Non-Cancelled Turnaround",
                prompt="Return each terminal and average turnaround_min rounded to 1 decimal for non-cancelled flights at widebody-capable gates.",
                schema_ddl=airport_ddl,
                seed_sql=airport_seed,
                gold_sql=(
                    "SELECT g.terminal, ROUND(AVG(tl.turnaround_min), 1) AS avg_turnaround "
                    "FROM turnaround_logs tl "
                    "JOIN flights f ON tl.flight_id = f.flight_id "
                    "JOIN gates g ON f.gate_id = g.gate_id "
                    "WHERE f.cancelled = 0 AND g.widebody_capable = 1 "
                    "GROUP BY g.terminal;"
                ),
                requires_order=False,
                difficulty="hard",
            ),
            SqlTaskSpec(
                task_id="sql-test-air-02",
                schema_id="airport_ground",
                split="test",
                title="Carrier Delay Sum at T1",
                prompt="Return carrier and total delay_min for non-cancelled flights departing from terminal T1.",
                schema_ddl=airport_ddl,
                seed_sql=airport_seed,
                gold_sql=(
                    "SELECT f.carrier, SUM(f.delay_min) AS total_delay "
                    "FROM flights f JOIN gates g ON f.gate_id = g.gate_id "
                    "WHERE g.terminal = 'T1' AND f.cancelled = 0 "
                    "GROUP BY f.carrier;"
                ),
                requires_order=False,
                difficulty="easy",
            ),
        ]
    )

    return tasks


def build_json_task_registry() -> list[JsonTaskSpec]:
    """Return strict JSON + invariant tasks across strictly schema-disjoint train/val/test splits."""
    hotel_schema = {
        "type": "object",
        "required": ["booking_id", "checkin", "checkout", "nights", "line_items", "grand_total"],
        "additionalProperties": False,
        "properties": {
            "booking_id": {"type": "string", "minLength": 3},
            "checkin": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
            "checkout": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
            "nights": {"type": "integer", "minimum": 1},
            "line_items": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["item", "qty", "unit_price"],
                    "additionalProperties": False,
                    "properties": {
                        "item": {"type": "string"},
                        "qty": {"type": "number", "exclusiveMinimum": 0},
                        "unit_price": {"type": "number", "minimum": 0},
                    },
                },
            },
            "grand_total": {"type": "number", "minimum": 0},
        },
    }

    saas_invoice_schema = {
        "type": "object",
        "required": [
            "invoice_id",
            "account_name",
            "line_items",
            "subtotal",
            "tax_amount",
            "discount_amount",
            "grand_total",
        ],
        "additionalProperties": False,
        "properties": {
            "invoice_id": {"type": "string"},
            "account_name": {"type": "string"},
            "line_items": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["item", "qty", "unit_price"],
                    "additionalProperties": False,
                    "properties": {
                        "item": {"type": "string"},
                        "qty": {"type": "number", "exclusiveMinimum": 0},
                        "unit_price": {"type": "number", "minimum": 0},
                    },
                },
            },
            "subtotal": {"type": "number", "minimum": 0},
            "tax_amount": {"type": "number", "minimum": 0},
            "discount_amount": {"type": "number", "minimum": 0},
            "grand_total": {"type": "number", "minimum": 0},
        },
    }

    incident_schema = {
        "type": "object",
        "required": [
            "incident_id",
            "service",
            "severity",
            "status",
            "created_at",
            "resolved_at",
            "sla_target_minutes",
            "resolution_minutes",
            "breached_sla",
        ],
        "additionalProperties": False,
        "properties": {
            "incident_id": {"type": "string"},
            "service": {"type": "string"},
            "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"]},
            "status": {"type": "string", "enum": ["open", "mitigated", "resolved", "closed"]},
            "created_at": {"type": "string"},
            "resolved_at": {"type": ["string", "null"]},
            "sla_target_minutes": {"type": "integer", "minimum": 1},
            "resolution_minutes": {"type": "integer", "minimum": 0},
            "breached_sla": {"type": "boolean"},
        },
    }

    settlement_schema = {
        "type": "object",
        "required": ["batch_id", "currency", "captured_amount", "refund_amount", "entries"],
        "additionalProperties": False,
        "properties": {
            "batch_id": {"type": "string"},
            "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
            "captured_amount": {"type": "number", "minimum": 0},
            "refund_amount": {"type": "number", "minimum": 0},
            "entries": {
                "type": "array",
                "minItems": 2,
                "items": {
                    "type": "object",
                    "required": ["account", "debit", "credit"],
                    "additionalProperties": False,
                    "properties": {
                        "account": {"type": "string"},
                        "debit": {"type": "number", "minimum": 0},
                        "credit": {"type": "number", "minimum": 0},
                    },
                },
            },
        },
    }

    return [
        # TRAIN
        JsonTaskSpec(
            task_id="json-train-hotel-01",
            schema_id="hotel_booking_v1",
            split="train",
            title="Hotel Folio Extraction",
            prompt="Extract the booking invoice JSON matching schema and arithmetic/date invariants.",
            raw_text=(
                "Booking ref BK-4012: guest checks in 2026-12-15, checks out 2026-12-18 (3 nights). "
                "Charges: 3 nights Deluxe King at $120.00/night plus 1x Cleaning Fee at $45.00. "
                "Total charged: $405.00."
            ),
            json_schema=hotel_schema,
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
                    {"item": "Deluxe King", "qty": 3, "unit_price": 120.0},
                    {"item": "Cleaning Fee", "qty": 1, "unit_price": 45.0},
                ],
                "grand_total": 405.0,
            },
            difficulty="easy",
        ),
        JsonTaskSpec(
            task_id="json-train-saas-01",
            schema_id="saas_invoice_v1",
            split="train",
            title="SaaS Usage Invoice",
            prompt="Extract structured SaaS invoice JSON including subtotal, tax, discount, and grand_total.",
            raw_text=(
                "Invoice INV-992 for Northstar AI: 4x A100 Worker Seats @ $250.00, "
                "10x Eval Runner Packs @ $20.00. Subtotal $1200.00, tax $96.00, "
                "annual discount $100.00, net payable $1196.00."
            ),
            json_schema=saas_invoice_schema,
            invariant_names=[
                "positive_quantities_and_prices",
                "invoice_subtotal_tax_total",
            ],
            gold_json={
                "invoice_id": "INV-992",
                "account_name": "Northstar AI",
                "line_items": [
                    {"item": "A100 Worker Seats", "qty": 4, "unit_price": 250.0},
                    {"item": "Eval Runner Packs", "qty": 10, "unit_price": 20.0},
                ],
                "subtotal": 1200.0,
                "tax_amount": 96.0,
                "discount_amount": 100.0,
                "grand_total": 1196.0,
            },
            difficulty="medium",
        ),
        # VAL (unseen schema)
        JsonTaskSpec(
            task_id="json-val-inc-01",
            schema_id="incident_sla_v1",
            split="val",
            title="On-Call Incident SLA Log",
            prompt="Extract incident timeline and SLA compliance JSON from pager log.",
            raw_text=(
                "[PAGER] Incident INC-778 on checkout-api (sev1). Opened 2026-11-03T08:10:00Z, "
                "status resolved at 2026-11-03T08:52:00Z (42 minutes elapsed). "
                "SEV1 SLA target is 30 minutes, so SLA breached = true."
            ),
            json_schema=incident_schema,
            invariant_names=[
                "incident_resolved_after_created",
                "incident_sla_breach_consistent",
            ],
            gold_json={
                "incident_id": "INC-778",
                "service": "checkout-api",
                "severity": "sev1",
                "status": "resolved",
                "created_at": "2026-11-03T08:10:00Z",
                "resolved_at": "2026-11-03T08:52:00Z",
                "sla_target_minutes": 30,
                "resolution_minutes": 42,
                "breached_sla": True,
            },
            difficulty="medium",
        ),
        JsonTaskSpec(
            task_id="json-val-inc-02",
            schema_id="incident_sla_v1",
            split="val",
            title="On-Call Fast Mitigation Log",
            prompt="Extract incident timeline and SLA compliance JSON from pager log.",
            raw_text=(
                "INC-804 impacting search-reranker (sev2) closed cleanly. Created 2026-11-05T12:00:00Z, "
                "resolved 2026-11-05T12:18:00Z (18 mins). Target SLA 60 mins; no SLA breach."
            ),
            json_schema=incident_schema,
            invariant_names=[
                "incident_resolved_after_created",
                "incident_sla_breach_consistent",
            ],
            gold_json={
                "incident_id": "INC-804",
                "service": "search-reranker",
                "severity": "sev2",
                "status": "closed",
                "created_at": "2026-11-05T12:00:00Z",
                "resolved_at": "2026-11-05T12:18:00Z",
                "sla_target_minutes": 60,
                "resolution_minutes": 18,
                "breached_sla": False,
            },
            difficulty="easy",
        ),
        # TEST (strictly held-out unseen schema)
        JsonTaskSpec(
            task_id="json-test-settle-01",
            schema_id="fintech_settlement_v1",
            split="test",
            title="Double-Entry Settlement Batch",
            prompt="Extract balanced settlement ledger JSON enforcing debits == credits and refund <= captured.",
            raw_text=(
                "Settlement batch SET-2026-99 in USD: captured $5000.00, partial refund $450.00. "
                "Journal entries: Merchant Clearing debit 5000.00 / credit 0.00; "
                "Merchant Payable debit 0.00 / credit 4550.00; "
                "Refund Reserve debit 0.00 / credit 450.00."
            ),
            json_schema=settlement_schema,
            invariant_names=[
                "ledger_debits_equal_credits",
                "refund_not_exceeding_captured",
            ],
            gold_json={
                "batch_id": "SET-2026-99",
                "currency": "USD",
                "captured_amount": 5000.0,
                "refund_amount": 450.0,
                "entries": [
                    {"account": "Merchant Clearing", "debit": 5000.0, "credit": 0.0},
                    {"account": "Merchant Payable", "debit": 0.0, "credit": 4550.0},
                    {"account": "Refund Reserve", "debit": 0.0, "credit": 450.0},
                ],
            },
            difficulty="hard",
        ),
        JsonTaskSpec(
            task_id="json-test-settle-02",
            schema_id="fintech_settlement_v1",
            split="test",
            title="Zero-Refund EUR Settlement",
            prompt="Extract balanced settlement ledger JSON enforcing debits == credits and refund <= captured.",
            raw_text=(
                "Batch SET-2026-104 (EUR): captured 1850.00, refunds 0.00. "
                "Entries: Clearing debit 1850.00 / credit 0.00; Payouts debit 0.00 / credit 1850.00."
            ),
            json_schema=settlement_schema,
            invariant_names=[
                "ledger_debits_equal_credits",
                "refund_not_exceeding_captured",
            ],
            gold_json={
                "batch_id": "SET-2026-104",
                "currency": "EUR",
                "captured_amount": 1850.0,
                "refund_amount": 0.0,
                "entries": [
                    {"account": "Clearing", "debit": 1850.0, "credit": 0.0},
                    {"account": "Payouts", "debit": 0.0, "credit": 1850.0},
                ],
            },
            difficulty="medium",
        ),
    ]

"""Phase 4 tests: FSM grammar generation, cost/Pareto math, and multi-stage eval harness."""

import json
import sqlite3
from pathlib import Path

from data_pipeline.schemas import build_json_task_registry, build_sql_task_registry
from eval.cost_model import estimate_cost_per_1m_tokens, mark_pareto_frontier
from eval.export_artifacts import export_vercel_lab_bundle
from eval.grammar import SQL_SELECT_GBNF, build_decoding_constraint
from eval.harness import load_endpoints_config, run_evaluation_harness


def test_grammar_and_cost_model() -> None:
    sql_task = build_sql_task_registry()[0]
    json_task = build_json_task_registry()[0]

    sql_c = build_decoding_constraint(sql_task, "fsm_grammar")
    assert sql_c["backend"] == "xgrammar_cfg_gbnf"
    assert "SELECT" in SQL_SELECT_GBNF

    json_c = build_decoding_constraint(json_task, "fsm_grammar")
    assert json_c["backend"] == "xgrammar_json_schema"
    assert json_c["extra_body"]["guided_json"]["type"] == "object"

    awq_cost = estimate_cost_per_1m_tokens("AWQ-4bit")
    cloud_cost = estimate_cost_per_1m_tokens("Cloud")
    assert 0.0 < awq_cost < cloud_cost

    pareto = mark_pareto_frontier(
        [
            {"model": "A", "exec_acc": 90.0, "p95_ms": 100.0, "cost_per_1m": 0.1},
            {"model": "Dominated", "exec_acc": 80.0, "p95_ms": 150.0, "cost_per_1m": 0.5},
        ]
    )
    assert pareto[0]["is_pareto_optimal"] is True
    assert pareto[1]["is_pareto_optimal"] is False


def test_eval_harness_and_export(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    summary = run_evaluation_harness(artifacts_dir=artifacts_dir)
    assert summary["split"] == "test"
    assert summary["total_traces"] > 0

    by_stage = {row["stage"]: row for row in summary["ablation"]}
    # Verify real post-training progression on held-out unseen schemas
    assert by_stage["SFT"]["exec_acc"] - by_stage["Base"]["exec_acc"] >= 20.0
    assert by_stage["GRPO+FSM"]["exec_acc"] >= by_stage["SFT"]["exec_acc"]
    assert by_stage["Base+FSM"]["schema_valid"] == 100.0
    # Confirm FSM can still yield valid-but-wrong outputs on Base+FSM!
    assert by_stage["Base+FSM"]["valid_but_wrong_pct"] > 0.0

    export_file = tmp_path / "slm_eval_artifacts.json"
    exported = export_vercel_lab_bundle(artifacts_dir=artifacts_dir, export_path=export_file)
    assert exported["traces_exported"] == summary["total_traces"]
    payload = json.loads(export_file.read_text(encoding="utf-8"))
    assert len(payload["sql_tasks"]) == 4
    assert len(payload["json_tasks"]) == 2

    # Verify relational SQLite trace persistence & endpoints YAML loader
    conn = sqlite3.connect(artifacts_dir / "eval_traces.db")
    count = conn.execute("SELECT COUNT(*) FROM eval_traces;").fetchone()[0]
    conn.close()
    assert count == summary["total_traces"]

    endpoints = load_endpoints_config(Path("configs/endpoints.example.yaml"))
    assert len(endpoints) == 4
    assert endpoints[1].decoding_mode == "fsm_grammar"

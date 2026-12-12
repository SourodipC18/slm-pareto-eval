"""Phase 3 tests: deterministic GRPO rewards, KL penalty guard, and DPO pair loading."""

import json
from pathlib import Path

import pytest

from data_pipeline.schemas import build_json_task_registry, build_sql_task_registry
from training.dpo_train import run_dpo
from training.grpo_exec import load_grpo_config, run_grpo
from training.rewards import grpo_unified_reward_func


def test_grpo_composite_rewards_across_sql_and_json() -> None:
    sql_task = build_sql_task_registry()[0]
    json_task = build_json_task_registry()[0]

    broken_json = dict(json_task.gold_json)
    broken_json["grand_total"] = 9999.0

    rewards = grpo_unified_reward_func(
        completions=[
            sql_task.gold_sql,
            "SELECT z.zone_name, SUM(o.pickups) FROM observations o JOIN zones z ON o.zone_id = z.zone_id GROUP BY z.zone_name;",
            "DROP TABLE zones;",
            json.dumps(json_task.gold_json),
            json.dumps(broken_json),
            "{not valid json",
        ],
        task_specs=[sql_task, sql_task, sql_task, json_task, json_task, json_task],
    )
    assert rewards == [1.0, 0.2, -0.5, 1.0, 0.2, -0.5]


def test_grpo_and_dpo_dry_run() -> None:
    res = run_grpo(Path("configs/grpo_qwen25_3b.yaml"), dry_run=True)
    assert res["mode"] == "dry_run"
    assert res["beta"] > 0
    assert res["mean_gold_reward"] == 1.0
    assert res["mean_bad_reward"] == -0.5

    dpo_res = run_dpo(dry_run=True)
    assert dpo_res["mode"] == "dry_run"
    assert dpo_res["pairs"] >= 4


def test_grpo_rejects_zero_kl_beta(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_grpo.yaml"
    bad_cfg.write_text("grpo:\n  beta: 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="KL penalty"):
        load_grpo_config(bad_cfg)

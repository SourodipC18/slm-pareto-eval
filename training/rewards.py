"""Phase 3: Deterministic execution-reward functions for TRL GRPOTrainer."""

from __future__ import annotations

from typing import Any

from verifier.json_invariants import verify_json_task
from verifier.models import JsonTaskSpec, SqlTaskSpec
from verifier.sql_exec import verify_sql_task


def score_completion_for_task(
    task: SqlTaskSpec | JsonTaskSpec,
    completion: str,
) -> tuple[float, str, bool]:
    """Compute composite deterministic reward for a single completion.

    Returns (reward, error_type, passed):
      +1.0: exact execution / invariant match
      +0.2: valid SQL syntax & execution OR valid JSON & schema compliance (partial credit)
      -0.5: syntax error, schema violation, forbidden keyword, timeout, or runaway length
    """
    if isinstance(task, SqlTaskSpec):
        res = verify_sql_task(task, completion)
        return res.reward, res.error_type, res.passed
    res_json = verify_json_task(task, completion)
    return res_json.reward, res_json.error_type, res_json.passed


def grpo_unified_reward_func(
    completions: list[str],
    task_specs: list[SqlTaskSpec | JsonTaskSpec],
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible batch reward function across SQL and JSON tracks."""
    if len(completions) != len(task_specs):
        raise ValueError(
            f"completions ({len(completions)}) and task_specs ({len(task_specs)}) lengths must match."
        )
    rewards: list[float] = []
    for completion, task in zip(completions, task_specs, strict=True):
        reward, _, _ = score_completion_for_task(task, completion)
        rewards.append(reward)
    return rewards

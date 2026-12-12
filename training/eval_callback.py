"""Phase 2 & 3: Unseen-schema deterministic evaluation callback and merge gate."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from data_pipeline.schemas import build_json_task_registry, build_sql_task_registry
from training.formatting import build_chat_messages, render_chatml
from verifier.json_invariants import verify_json_task
from verifier.models import JsonTaskSpec, SqlTaskSpec
from verifier.sql_exec import verify_sql_task


def load_val_tasks() -> list[SqlTaskSpec | JsonTaskSpec]:
    """Load strictly held-out validation tasks (unseen schemas during SFT/RL)."""
    return [
        t
        for t in [*build_sql_task_registry(), *build_json_task_registry()]
        if t.split == "val"
    ]


def evaluate_unseen_val_schemas(
    generate_fn: Callable[[str, SqlTaskSpec | JsonTaskSpec], str],
    val_tasks: list[SqlTaskSpec | JsonTaskSpec] | None = None,
) -> dict[str, Any]:
    """Run deterministic Phase 0 verification on unseen validation schemas."""
    tasks = val_tasks or load_val_tasks()
    if not tasks:
        raise ValueError("Validation task list is empty.")

    passed_count = 0
    syntax_valid_count = 0
    total_reward = 0.0
    per_task: list[dict[str, Any]] = []

    for task in tasks:
        prompt = render_chatml(build_chat_messages(task), add_generation_prompt=True)
        output = generate_fn(prompt, task)
        if isinstance(task, SqlTaskSpec):
            res_sql = verify_sql_task(task, output)
            passed = res_sql.passed
            syntax_ok = res_sql.syntax_valid
            reward = res_sql.reward
            err_type = res_sql.error_type
        else:
            res_json = verify_json_task(task, output)
            passed = res_json.passed
            syntax_ok = res_json.schema_valid
            reward = res_json.reward
            err_type = res_json.error_type

        passed_count += int(passed)
        syntax_valid_count += int(syntax_ok)
        total_reward += reward
        per_task.append(
            {
                "task_id": task.task_id,
                "schema_id": task.schema_id,
                "passed": passed,
                "syntax_valid": syntax_ok,
                "reward": reward,
                "error_type": err_type,
            }
        )

    n = len(tasks)
    return {
        "val_tasks": n,
        "val_schemas": sorted({t.schema_id for t in tasks}),
        "val_exec_acc": round(100.0 * passed_count / n, 2),
        "val_schema_valid": round(100.0 * syntax_valid_count / n, 2),
        "val_avg_reward": round(total_reward / n, 4),
        "per_task": per_task,
    }


def check_sft_merge_gate(
    base_exec_acc: float,
    sft_exec_acc: float,
    min_gain_pp: float = 20.0,
) -> dict[str, Any]:
    """Phase 2 Exit Gate: Block LoRA merge unless SFT beats Base by >= +20pp on unseen schemas."""
    gain_pp = round(sft_exec_acc - base_exec_acc, 2)
    passed = gain_pp >= min_gain_pp
    return {
        "gate_passed": passed,
        "base_exec_acc": base_exec_acc,
        "sft_exec_acc": sft_exec_acc,
        "gain_pp": gain_pp,
        "required_gain_pp": min_gain_pp,
    }


def build_hf_eval_callback(
    tokenizer: Any,
    eval_every_steps: int = 25,
    max_new_tokens: int = 256,
) -> Any:
    """Create a HuggingFace TrainerCallback evaluating unseen val schemas every N steps."""
    from transformers import TrainerCallback

    val_tasks = load_val_tasks()

    class UnseenSchemaEvalCallback(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> None:
            if model is None or state.global_step == 0 or state.global_step % eval_every_steps != 0:
                return
            import torch

            was_training = model.training
            model.eval()

            def _gen(prompt: str, _task: SqlTaskSpec | JsonTaskSpec) -> str:
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                gen_tokens = out[0][inputs["input_ids"].shape[1] :]
                return str(tokenizer.decode(gen_tokens, skip_special_tokens=True))

            metrics = evaluate_unseen_val_schemas(_gen, val_tasks)
            if was_training:
                model.train()
            print(
                f"[Step {state.global_step}] val/exec_acc={metrics['val_exec_acc']}% "
                f"val/schema_valid={metrics['val_schema_valid']}% "
                f"val/avg_reward={metrics['val_avg_reward']}"
            )

    return UnseenSchemaEvalCallback()

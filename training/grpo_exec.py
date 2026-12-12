"""Phase 3: Execution-reward GRPO post-training via TRL + deterministic verifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from data_pipeline.schemas import build_json_task_registry, build_sql_task_registry
from training.eval_callback import build_hf_eval_callback
from training.formatting import build_chat_messages, render_chatml
from training.rewards import grpo_unified_reward_func
from verifier.models import JsonTaskSpec, SqlTaskSpec


def load_grpo_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    beta = float(cfg.get("grpo", {}).get("beta", 0.0))
    if beta <= 0.0:
        raise ValueError("Phase 3 rule: GRPO KL penalty (beta) must be > 0 to prevent policy collapse.")
    return cfg


def build_grpo_prompt_dataset() -> list[dict[str, Any]]:
    """Build prompt-only GRPO training dataset using only train split schemas."""
    train_tasks: list[SqlTaskSpec | JsonTaskSpec] = [
        t for t in [*build_sql_task_registry(), *build_json_task_registry()] if t.split == "train"
    ]
    rows: list[dict[str, Any]] = []
    for task in train_tasks:
        rows.append(
            {
                "task_id": task.task_id,
                "schema_id": task.schema_id,
                "prompt": render_chatml(build_chat_messages(task), add_generation_prompt=True),
                "task_spec": task,
            }
        )
    return rows


def run_grpo(config_path: Path, dry_run: bool = False) -> dict[str, Any]:
    """Run GRPO training (or dry-run validation of prompts, KL beta, and deterministic rewards)."""
    cfg = load_grpo_config(config_path)
    dataset_rows = build_grpo_prompt_dataset()
    if dry_run:
        # Sanity-score gold vs broken completions with deterministic GRPO reward function
        specs = [r["task_spec"] for r in dataset_rows]
        gold_outputs = [
            t.gold_sql if isinstance(t, SqlTaskSpec) else json.dumps(t.gold_json) for t in specs
        ]
        bad_outputs = ["DROP TABLE users;" if isinstance(t, SqlTaskSpec) else "{bad" for t in specs]
        gold_rewards = grpo_unified_reward_func(gold_outputs, specs)
        bad_rewards = grpo_unified_reward_func(bad_outputs, specs)
        return {
            "mode": "dry_run",
            "beta": cfg["grpo"]["beta"],
            "num_generations": cfg["grpo"]["num_generations"],
            "train_prompts": len(dataset_rows),
            "mean_gold_reward": sum(gold_rewards) / len(gold_rewards),
            "mean_bad_reward": sum(bad_rewards) / len(bad_rewards),
        }

    try:
        from datasets import Dataset
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GPU training dependencies (torch, transformers, peft, trl) are not installed. "
            "Install with `uv sync --extra train` on a CUDA machine or pass `--dry-run` locally."
        ) from exc

    task_map = {r["task_id"]: r["task_spec"] for r in dataset_rows}
    hf_dataset = Dataset.from_list(
        [{"prompt": r["prompt"], "task_id": r["task_id"]} for r in dataset_rows]
    )

    def _reward_fn(prompts: list[str], completions: list[str], task_id: list[str], **kwargs: Any) -> list[float]:
        specs = [task_map[tid] for tid in task_id]
        return grpo_unified_reward_func(completions, specs)

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(cfg["base_model_name"], device_map="auto")
    model = PeftModel.from_pretrained(base_model, cfg["sft_adapter_path"], is_trainable=True)

    gcfg = cfg["grpo"]
    grpo_args = GRPOConfig(
        output_dir=cfg["output_dir"],
        beta=gcfg["beta"],
        num_generations=gcfg["num_generations"],
        max_prompt_length=gcfg["max_prompt_length"],
        max_completion_length=gcfg["max_completion_length"],
        per_device_train_batch_size=gcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=gcfg["gradient_accumulation_steps"],
        learning_rate=gcfg["learning_rate"],
        num_train_epochs=gcfg["num_train_epochs"],
        temperature=gcfg["temperature"],
        logging_steps=gcfg["logging_steps"],
        save_steps=gcfg["save_steps"],
        bf16=True,
    )
    eval_cb = build_hf_eval_callback(tokenizer, eval_every_steps=gcfg["save_steps"])
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=_reward_fn,
        args=grpo_args,
        train_dataset=hf_dataset,
        processing_class=tokenizer,
        callbacks=[eval_cb],
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    return {"mode": "trained", "output_dir": cfg["output_dir"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 GRPO execution-reward trainer")
    parser.add_argument("--config", type=Path, default=Path("configs/grpo_qwen25_3b.yaml"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_grpo(args.config, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()

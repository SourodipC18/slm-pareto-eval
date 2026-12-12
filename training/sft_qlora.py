"""Phase 2: 4-bit NF4 QLoRA SFT with completion-only loss masking and unseen-schema eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from data_pipeline.schemas import build_json_task_registry, build_sql_task_registry
from training.eval_callback import build_hf_eval_callback, evaluate_unseen_val_schemas
from training.formatting import make_completion_only_example
from verifier.models import JsonTaskSpec, SqlTaskSpec


def load_sft_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not cfg.get("training", {}).get("completion_only_loss", False):
        raise ValueError("Phase 2 rule: completion_only_loss must be enabled to mask prompt/schema tokens.")
    if cfg.get("training", {}).get("save_merged_weights", False):
        raise ValueError("Phase 2 rule: do not merge LoRA weights before unseen-schema validation.")
    return cfg


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def verify_completion_only_masking(sft_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Dry-run verification that prompt/schema tokens are masked with -100 while targets stay unmasked."""
    task_lookup: dict[str, SqlTaskSpec | JsonTaskSpec] = {
        t.task_id: t for t in [*build_sql_task_registry(), *build_json_task_registry()]
    }

    def _whitespace_byte_tokenize(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    checked = 0
    total_prompt_tokens = 0
    total_target_tokens = 0
    for row in sft_rows:
        task = task_lookup[row["task_id"]]
        encoded = make_completion_only_example(_whitespace_byte_tokenize, task, row["target"])
        labels = encoded["labels"]
        masked = sum(1 for x in labels if x == -100)
        unmasked = sum(1 for x in labels if x != -100)
        if masked == 0 or unmasked == 0:
            raise AssertionError(f"Invalid label mask for {row['task_id']}: masked={masked}, unmasked={unmasked}")
        total_prompt_tokens += masked
        total_target_tokens += unmasked
        checked += 1

    return {
        "examples_verified": checked,
        "masked_prompt_tokens": total_prompt_tokens,
        "unmasked_completion_tokens": total_target_tokens,
        "completion_token_ratio": round(
            total_target_tokens / max(total_prompt_tokens + total_target_tokens, 1), 4
        ),
    }


def run_qlora_sft(config_path: Path, dry_run: bool = False) -> dict[str, Any]:
    """Run QLoRA SFT (or local dry-run verification without requiring CUDA/GPU)."""
    cfg = load_sft_config(config_path)
    sft_rows = load_jsonl_rows(Path(cfg["train_file"]))
    mask_stats = verify_completion_only_masking(sft_rows)
    if dry_run:
        val_check = evaluate_unseen_val_schemas(
            lambda _prompt, task: (
                task.gold_sql if isinstance(task, SqlTaskSpec) else json.dumps(task.gold_json)
            )
        )
        return {
            "mode": "dry_run",
            "config": cfg["model_name"],
            "masking": mask_stats,
            "val_gate_smoke": val_check,
        }

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GPU training dependencies (torch, transformers, peft, trl, bitsandbytes) are not installed. "
            "Install with `uv sync --extra train` on a CUDA machine or pass `--dry-run` locally."
        ) from exc

    qcfg = cfg["quantization"]
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=qcfg["load_in_4bit"],
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=qcfg["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, qcfg["bnb_4bit_compute_dtype"]),
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        quantization_config=bnb_config,
        device_map="auto",
    )

    lcfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["lora_alpha"],
        lora_dropout=lcfg["lora_dropout"],
        bias=lcfg["bias"],
        task_type="CAUSAL_LM",
        target_modules=lcfg["target_modules"],
    )

    tcfg = cfg["training"]
    dataset = Dataset.from_list([{"messages": r["messages"]} for r in sft_rows])
    collator = DataCollatorForCompletionOnlyLM(
        response_template="<|im_start|>assistant\n",
        tokenizer=tokenizer,
    )
    sft_args = SFTConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=tcfg["num_train_epochs"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=tcfg["learning_rate"],
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        warmup_ratio=tcfg["warmup_ratio"],
        max_seq_length=tcfg["max_seq_length"],
        logging_steps=tcfg["logging_steps"],
        save_strategy="steps",
        save_steps=tcfg["eval_steps"],
        bf16=True,
    )

    eval_cb = build_hf_eval_callback(tokenizer, eval_every_steps=tcfg["eval_steps"])
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset,
        peft_config=peft_config,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[eval_cb],
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    return {"mode": "trained", "output_dir": cfg["output_dir"], "masking": mask_stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 QLoRA SFT trainer")
    parser.add_argument("--config", type=Path, default=Path("configs/sft_qwen25_3b.yaml"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    out = run_qlora_sft(args.config, dry_run=args.dry_run)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

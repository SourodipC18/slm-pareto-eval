"""Phase 3 (Alternative): DPO preference tuning using mined deterministic hard negatives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from training.formatting import render_chatml
from training.sft_qlora import load_jsonl_rows


def build_dpo_examples(hard_negatives_path: Path) -> list[dict[str, str]]:
    """Convert mined hard-negative preference pairs into TRL DPOTrainer format."""
    rows = load_jsonl_rows(hard_negatives_path)
    return [
        {
            "prompt": render_chatml(row["prompt_messages"], add_generation_prompt=True),
            "chosen": row["chosen"],
            "rejected": row["rejected"],
        }
        for row in rows
    ]


def run_dpo(
    hard_negatives_path: Path = Path("data/splits/hard_negatives.jsonl"),
    base_model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    sft_adapter_path: str = "checkpoints/sft_qwen25_3b",
    output_dir: str = "checkpoints/dpo_qwen25_3b",
    beta: float = 0.1,
    dry_run: bool = False,
) -> dict[str, Any]:
    examples = build_dpo_examples(hard_negatives_path)
    if dry_run:
        return {"mode": "dry_run", "pairs": len(examples), "beta": beta}

    try:
        from datasets import Dataset
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GPU training dependencies are not installed. Pass `--dry-run` locally."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(base_model_name, device_map="auto")
    model = PeftModel.from_pretrained(base_model, sft_adapter_path, is_trainable=True)
    dpo_args = DPOConfig(output_dir=output_dir, beta=beta, bf16=True)
    trainer = DPOTrainer(
        model=model,
        args=dpo_args,
        train_dataset=Dataset.from_list(examples),
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(output_dir)
    return {"mode": "trained", "output_dir": output_dir, "pairs": len(examples)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 3 DPO trainer")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_dpo(dry_run=args.dry_run), indent=2))

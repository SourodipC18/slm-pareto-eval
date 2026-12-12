"""Phase 2/4: Gate-checked LoRA merge and AWQ / GGUF quantization export helpers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from training.eval_callback import check_sft_merge_gate


def plan_quantization_exports(
    merged_dir: Path,
    gguf_dir: Path,
    awq_dir: Path,
    llama_cpp_dir: Path = Path("llama.cpp"),
) -> dict[str, Any]:
    """Generate deterministic export commands for AWQ-4bit and GGUF (Q4_K_M, Q8_0)."""
    f16_gguf = gguf_dir / "model-f16.gguf"
    q4_gguf = gguf_dir / "model-Q4_K_M.gguf"
    q8_gguf = gguf_dir / "model-Q8_0.gguf"
    return {
        "merged_dir": str(merged_dir),
        "awq_dir": str(awq_dir),
        "gguf_files": {
            "f16": str(f16_gguf),
            "Q4_K_M": str(q4_gguf),
            "Q8_0": str(q8_gguf),
        },
        "commands": [
            f"python {llama_cpp_dir}/convert_hf_to_gguf.py {merged_dir} --outfile {f16_gguf} --outtype f16",
            f"{llama_cpp_dir}/build/bin/llama-quantize {f16_gguf} {q4_gguf} Q4_K_M",
            f"{llama_cpp_dir}/build/bin/llama-quantize {f16_gguf} {q8_gguf} Q8_0",
        ],
    }


def merge_and_export(
    base_model_name: str,
    adapter_dir: Path,
    output_merged_dir: Path,
    base_val_acc: float,
    sft_val_acc: float,
    min_gain_pp: float = 20.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Merge LoRA adapter into base weights ONLY after verifying the unseen-schema exit gate."""
    gate = check_sft_merge_gate(base_val_acc, sft_val_acc, min_gain_pp=min_gain_pp)
    if not gate["gate_passed"]:
        raise RuntimeError(
            f"Merge blocked by Phase 2 Exit Gate: gain={gate['gain_pp']}pp < {min_gain_pp}pp."
        )

    plan = plan_quantization_exports(
        merged_dir=output_merged_dir,
        gguf_dir=output_merged_dir.parent / "gguf",
        awq_dir=output_merged_dir.parent / "awq_4bit",
    )
    if dry_run:
        return {"mode": "dry_run", "gate": gate, "export_plan": plan}

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "GPU/transformers dependencies are required for weight merging. Pass `--dry-run` locally."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    base = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=torch.bfloat16)
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    output_merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_merged_dir)
    tokenizer.save_pretrained(output_merged_dir)
    return {"mode": "merged", "gate": gate, "export_plan": plan}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gate-checked LoRA merge & quantization export")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=Path("checkpoints/grpo_qwen25_3b"))
    parser.add_argument("--merged-dir", type=Path, default=Path("checkpoints/merged_qwen25_3b"))
    parser.add_argument("--base-val-acc", type=float, default=25.0)
    parser.add_argument("--sft-val-acc", type=float, default=75.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    out = merge_and_export(
        base_model_name=args.base_model,
        adapter_dir=args.adapter_dir,
        output_merged_dir=args.merged_dir,
        base_val_acc=args.base_val_acc,
        sft_val_acc=args.sft_val_acc,
        dry_run=args.dry_run,
    )
    print(json.dumps(out, indent=2))

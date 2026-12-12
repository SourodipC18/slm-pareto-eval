"""Phase 2 tests: QLoRA SFT config invariants and completion-only loss masking."""

from pathlib import Path

import pytest

from data_pipeline.schemas import build_sql_task_registry
from training.formatting import make_completion_only_example
from training.sft_qlora import load_sft_config, run_qlora_sft


def test_completion_only_loss_masking() -> None:
    task = build_sql_task_registry()[0]

    def byte_tok(s: str) -> list[int]:
        return list(s.encode("utf-8"))

    encoded = make_completion_only_example(byte_tok, task, task.gold_sql)
    input_ids = encoded["input_ids"]
    labels = encoded["labels"]
    assert len(input_ids) == len(labels)

    first_unmasked = next(i for i, v in enumerate(labels) if v != -100)
    assert all(v == -100 for v in labels[:first_unmasked])
    decoded_target = bytes(labels[first_unmasked:]).decode("utf-8")
    assert task.gold_sql in decoded_target


def test_sft_config_and_dry_run() -> None:
    cfg_path = Path("configs/sft_qwen25_3b.yaml")
    cfg = load_sft_config(cfg_path)
    assert cfg["lora"]["r"] == 32
    assert cfg["training"]["completion_only_loss"] is True
    assert cfg["training"]["save_merged_weights"] is False

    res = run_qlora_sft(cfg_path, dry_run=True)
    assert res["mode"] == "dry_run"
    assert res["masking"]["examples_verified"] >= 9
    assert res["masking"]["masked_prompt_tokens"] > res["masking"]["unmasked_completion_tokens"]


def test_sft_rejects_disabled_masking(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_sft.yaml"
    bad_cfg.write_text(
        "model_name: Qwen/Qwen2.5-3B-Instruct\ntraining:\n  completion_only_loss: false\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="completion_only_loss"):
        load_sft_config(bad_cfg)

"""Phase 1 tests: schema-disjoint curation, teacher rejection sampling & hard-negative mining."""

import json
from pathlib import Path

import pandas as pd

from data_pipeline.curate import run_curation_pipeline


def test_curation_pipeline_outputs_and_gates(tmp_path: Path) -> None:
    manifest = run_curation_pipeline(output_dir=tmp_path)
    assert manifest["schema_disjoint"] is True
    assert manifest["distillation_stats"]["sft_verifier_pass_rate"] >= 0.99
    assert manifest["distillation_stats"]["rejected_candidates"] > 0
    assert manifest["counts"]["hard_negative_pairs"] >= 4

    # Verify Parquet and JSONL integrity
    sft_df = pd.read_parquet(tmp_path / "sft_train.parquet")
    assert len(sft_df) == manifest["distillation_stats"]["accepted_sft_examples"]
    assert bool(sft_df["verified_pass"].all())

    hn_df = pd.read_parquet(tmp_path / "hard_negatives.parquet")
    assert len(hn_df) == manifest["counts"]["hard_negative_pairs"]
    assert bool((hn_df["chosen_reward"] > hn_df["rejected_reward"]).all())

    loaded_manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert set(loaded_manifest["schemas_by_split"]["train"]).isdisjoint(
        loaded_manifest["schemas_by_split"]["test"]
    )
    assert set(loaded_manifest["schemas_by_split"]["val"]).isdisjoint(
        loaded_manifest["schemas_by_split"]["test"]
    )

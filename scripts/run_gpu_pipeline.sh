#!/usr/bin/env bash
set -euo pipefail

# End-to-end GPU execution script for Phases 1 -> 4 (Colab / RunPod / A100 / L4)
python -m data_pipeline.curate
python -m training.sft_qlora --config configs/sft_qwen25_3b.yaml
python -m training.grpo_exec --config configs/grpo_qwen25_3b.yaml
python -m training.export_model \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --adapter-dir checkpoints/grpo_qwen25_3b \
  --merged-dir checkpoints/merged_qwen25_3b \
  --base-val-acc "${BASE_VAL_ACC:-25.0}" \
  --sft-val-acc "${SFT_VAL_ACC:-75.0}"
python -m eval.harness
python -m eval.export_artifacts

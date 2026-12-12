# SLM Distillation, Post-Training (QLoRA + GRPO) & Pareto Eval Harness

Fine-tune a small open-weight language model (`Qwen2.5-3B/7B-Instruct` / `Qwen2.5-Coder`) to match or beat frontier APIs on verifiable structured tasks (Multi-Table Read-Only SQL & Strict Nested JSON with Business Invariants), using deterministic execution verifiers instead of LLM-as-a-judge.

## Architecture & Phases

- **Phase 0 (`verifier/`)**: Deterministic SQLite read-only execution equivalence verifier (`set_authorizer`, `PRAGMA query_only`, `<= 500ms` progress-handler timeout, CTE & order-insensitive multiset matching), JSON Schema + cross-field business invariant verifier, and schema-disjoint Train/Val/Test split hygiene.
- **Phase 1 (`data_pipeline/`)**: Multi-domain schema registry (strictly disjoint across Train, Val, Test), Teacher Distillation + deterministic rejection sampling (`100%` verified SFT targets), hard-negative mining, and versioned Parquet/JSONL splits.
- **Phase 2 (`training/sft_qlora.py`)**: 4-bit NF4 QLoRA SFT (`r=32, alpha=64`) with assistant completion-only loss masking (`-100` on prompt/schema tokens) and unseen-schema execution accuracy tracking.
- **Phase 3 (`training/grpo_exec.py`, `training/rewards.py`, `training/dpo_train.py`)**: Execution-reward GRPO (`+1.0` exact match, `+0.2` valid syntax/schema partial credit, `-0.5` invalid schema / forbidden keyword / timeout / runaway length) with KL penalty (`beta=0.04`), plus DPO fallback.
- **Phase 4 (`eval/`)**: GBNF / JSON-Schema FSM grammar generation (`eval/grammar.py`), amortized GPU cost/latency model (`eval/cost_model.py`), multi-stage × quantization × decoding evaluation harness (`eval/harness.py`), and artifact exporter (`eval/export_artifacts.py`).
- **Phase 5 (`../ml-systems-lab/apps/web/src/app/labs/slm-eval`)**: Vercel Next.js + FastAPI interactive Eval Console & Live Deterministic Verifier Lab.

## Quickstart

```bash
uv sync --extra dev
make test
make curate
make eval
make export
```

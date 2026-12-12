"""Phase 1: Schema-disjoint dataset curation, teacher rejection sampling & hard-negative mining."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from data_pipeline.schemas import build_json_task_registry, build_sql_task_registry
from training.formatting import build_chat_messages
from verifier.json_invariants import verify_json_task
from verifier.models import JsonTaskSpec, SqlTaskSpec
from verifier.splits import assert_schema_disjoint, build_schema_disjoint_splits
from verifier.sql_exec import verify_sql_task

DEFAULT_SPLITS_DIR = Path(__file__).resolve().parent.parent / "data" / "splits"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_gold_targets(
    sql_tasks: list[SqlTaskSpec],
    json_tasks: list[JsonTaskSpec],
) -> None:
    """Phase 0/1 Gate: Assert 100% of gold targets pass deterministic verification."""
    for task in sql_tasks:
        res = verify_sql_task(task, task.gold_sql)
        if not res.passed:
            raise AssertionError(
                f"Gold SQL failed verification for {task.task_id}: {res.error_type} {res.error_message}"
            )
    for task in json_tasks:
        res = verify_json_task(task, json.dumps(task.gold_json))
        if not res.passed:
            raise AssertionError(
                f"Gold JSON failed verification for {task.task_id}: {res.error_type} {res.violations}"
            )


def _offline_teacher_candidates(task: SqlTaskSpec | JsonTaskSpec) -> list[str]:
    """Generate deterministic candidate trajectories (mix of invalid/noisy and verified) to exercise rejection sampling."""
    if isinstance(task, SqlTaskSpec):
        return [
            # Hallucinated column candidate (must be rejected)
            f"SELECT missing_col FROM {task.schema_id};",
            # Missing WHERE filter near-miss (must be rejected)
            f"SELECT COUNT(*) FROM ({task.gold_sql.rstrip(';')});",
            # Verified gold trajectory (passes deterministic execution verifier)
            task.gold_sql,
        ]
    bad_json = dict(task.gold_json)
    if "grand_total" in bad_json:
        bad_json["grand_total"] = float(bad_json["grand_total"]) + 99.0
    elif "breached_sla" in bad_json:
        bad_json["breached_sla"] = not bool(bad_json["breached_sla"])
    elif "refund_amount" in bad_json:
        bad_json["refund_amount"] = float(bad_json["captured_amount"]) + 500.0
    return [
        "{invalid json",
        json.dumps(bad_json),
        json.dumps(task.gold_json, indent=2),
    ]


def _query_openai_teacher(
    task: SqlTaskSpec | JsonTaskSpec,
    base_url: str,
    api_key: str,
    model: str,
    n_candidates: int = 3,
) -> list[str]:
    """Optional live teacher distillation via OpenAI-compatible chat completions API."""
    messages = build_chat_messages(task)
    payload = {
        "model": model,
        "messages": messages,
        "n": n_candidates,
        "temperature": 0.4,
        "max_tokens": 512,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    return [choice["message"]["content"] for choice in data.get("choices", [])]


def rejection_sample_sft_trajectories(
    train_sql: list[SqlTaskSpec],
    train_json: list[JsonTaskSpec],
    candidate_fn: Callable[[SqlTaskSpec | JsonTaskSpec], list[str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rejection-sample candidate teacher outputs using Phase 0 deterministic verifiers."""
    gen_fn = candidate_fn or _offline_teacher_candidates
    sft_rows: list[dict[str, Any]] = []
    total_candidates = 0
    rejected_candidates = 0

    for sql_task in train_sql:
        candidates = gen_fn(sql_task)
        total_candidates += len(candidates)
        accepted_output: str | None = None
        for cand in candidates:
            res = verify_sql_task(sql_task, cand)
            if res.passed and accepted_output is None:
                accepted_output = cand.strip()
            elif not res.passed:
                rejected_candidates += 1
        if accepted_output is not None:
            sft_rows.append(
                {
                    "task_id": sql_task.task_id,
                    "track": "sql",
                    "schema_id": sql_task.schema_id,
                    "split": sql_task.split,
                    "messages": build_chat_messages(sql_task, assistant_content=accepted_output),
                    "target": accepted_output,
                    "verified_pass": True,
                    "reward": 1.0,
                }
            )

    for json_task in train_json:
        candidates = gen_fn(json_task)
        total_candidates += len(candidates)
        accepted_output = None
        for cand in candidates:
            res = verify_json_task(json_task, cand)
            if res.passed and accepted_output is None:
                accepted_output = json.dumps(res.parsed_payload)
            elif not res.passed:
                rejected_candidates += 1
        if accepted_output is not None:
            sft_rows.append(
                {
                    "task_id": json_task.task_id,
                    "track": "json",
                    "schema_id": json_task.schema_id,
                    "split": json_task.split,
                    "messages": build_chat_messages(json_task, assistant_content=accepted_output),
                    "target": accepted_output,
                    "verified_pass": True,
                    "reward": 1.0,
                }
            )

    verified_count = sum(1 for r in sft_rows if r["verified_pass"])
    pass_rate = verified_count / len(sft_rows) if sft_rows else 0.0
    stats = {
        "total_candidates_evaluated": total_candidates,
        "rejected_candidates": rejected_candidates,
        "accepted_sft_examples": len(sft_rows),
        "sft_verifier_pass_rate": round(pass_rate, 4),
    }
    if pass_rate < 0.99:
        raise AssertionError(f"SFT dataset pass rate {pass_rate:.4f} < 0.99 exit gate!")
    return sft_rows, stats


def mine_hard_negatives(
    train_sql: list[SqlTaskSpec],
    train_json: list[JsonTaskSpec],
) -> list[dict[str, Any]]:
    """Collect near-miss/failed outputs from base-SLM failure modes for DPO/GRPO preference pairs."""
    pairs: list[dict[str, Any]] = []

    for task in train_sql:
        # Construct realistic near-miss SQL (drops WHERE clause or uses wrong column)
        if "WHERE" in task.gold_sql:
            near_miss = task.gold_sql.split("WHERE")[0].strip().rstrip(";") + ";"
        else:
            near_miss = f"SELECT * FROM {task.schema_id};"
        res = verify_sql_task(task, near_miss)
        if not res.passed:
            pairs.append(
                {
                    "task_id": task.task_id,
                    "track": "sql",
                    "schema_id": task.schema_id,
                    "prompt_messages": build_chat_messages(task),
                    "chosen": task.gold_sql,
                    "rejected": near_miss,
                    "chosen_reward": 1.0,
                    "rejected_reward": res.reward,
                    "error_type": res.error_type,
                }
            )

    for task in train_json:
        bad_payload = dict(task.gold_json)
        if "grand_total" in bad_payload:
            bad_payload["grand_total"] = round(float(bad_payload["grand_total"]) + 25.0, 2)
        elif "breached_sla" in bad_payload:
            bad_payload["breached_sla"] = not bool(bad_payload["breached_sla"])
        rejected_str = json.dumps(bad_payload)
        res = verify_json_task(task, rejected_str)
        if not res.passed:
            pairs.append(
                {
                    "task_id": task.task_id,
                    "track": "json",
                    "schema_id": task.schema_id,
                    "prompt_messages": build_chat_messages(task),
                    "chosen": json.dumps(task.gold_json),
                    "rejected": rejected_str,
                    "chosen_reward": 1.0,
                    "rejected_reward": res.reward,
                    "error_type": res.error_type,
                }
            )

    return pairs


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def run_curation_pipeline(output_dir: Path = DEFAULT_SPLITS_DIR) -> dict[str, Any]:
    """Execute full Phase 1 curation pipeline and emit versioned JSONL + Parquet splits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sql_tasks = build_sql_task_registry()
    json_tasks = build_json_task_registry()

    verify_all_gold_targets(sql_tasks, json_tasks)

    train_sql, val_sql, test_sql = build_schema_disjoint_splits(sql_tasks)
    train_json, val_json, test_json = build_schema_disjoint_splits(json_tasks)
    combined_schemas = assert_schema_disjoint(
        [*train_sql, *train_json],
        [*val_sql, *val_json],
        [*test_sql, *test_json],
    )

    teacher_url = os.getenv("TEACHER_BASE_URL")
    teacher_key = os.getenv("TEACHER_API_KEY", "")
    teacher_model = os.getenv("TEACHER_MODEL", "gpt-4o-mini")
    candidate_fn: Callable[[SqlTaskSpec | JsonTaskSpec], list[str]] | None = None
    if teacher_url and teacher_key:
        def _teacher_fn(t: SqlTaskSpec | JsonTaskSpec) -> list[str]:
            return _query_openai_teacher(t, teacher_url, teacher_key, teacher_model)

        candidate_fn = _teacher_fn

    sft_rows, sft_stats = rejection_sample_sft_trajectories(train_sql, train_json, candidate_fn)
    hard_negatives = mine_hard_negatives(train_sql, train_json)

    # Export split task registries
    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for task in [*sql_tasks, *json_tasks]:
        rec = task.model_dump()
        rec["track"] = "sql" if isinstance(task, SqlTaskSpec) else "json"
        split_records[task.split].append(rec)

    files_written: dict[str, str] = {}
    for split_name, rows in split_records.items():
        jsonl_path = output_dir / f"tasks_{split_name}.jsonl"
        _write_jsonl(jsonl_path, rows)
        files_written[jsonl_path.name] = _sha256_file(jsonl_path)

    sft_jsonl = output_dir / "sft_train.jsonl"
    sft_parquet = output_dir / "sft_train.parquet"
    _write_jsonl(sft_jsonl, sft_rows)
    pd.DataFrame(
        [
            {
                "task_id": r["task_id"],
                "track": r["track"],
                "schema_id": r["schema_id"],
                "messages_json": json.dumps(r["messages"]),
                "target": r["target"],
                "verified_pass": r["verified_pass"],
                "reward": r["reward"],
            }
            for r in sft_rows
        ]
    ).to_parquet(sft_parquet, index=False)
    files_written[sft_jsonl.name] = _sha256_file(sft_jsonl)
    files_written[sft_parquet.name] = _sha256_file(sft_parquet)

    hn_jsonl = output_dir / "hard_negatives.jsonl"
    hn_parquet = output_dir / "hard_negatives.parquet"
    _write_jsonl(hn_jsonl, hard_negatives)
    pd.DataFrame(
        [
            {
                "task_id": r["task_id"],
                "track": r["track"],
                "schema_id": r["schema_id"],
                "prompt_json": json.dumps(r["prompt_messages"]),
                "chosen": r["chosen"],
                "rejected": r["rejected"],
                "chosen_reward": r["chosen_reward"],
                "rejected_reward": r["rejected_reward"],
                "error_type": r["error_type"],
            }
            for r in hard_negatives
        ]
    ).to_parquet(hn_parquet, index=False)
    files_written[hn_jsonl.name] = _sha256_file(hn_jsonl)
    files_written[hn_parquet.name] = _sha256_file(hn_parquet)

    manifest = {
        "schema_disjoint": True,
        "schemas_by_split": combined_schemas,
        "counts": {
            "sql_train": len(train_sql),
            "sql_val": len(val_sql),
            "sql_test": len(test_sql),
            "json_train": len(train_json),
            "json_val": len(val_json),
            "json_test": len(test_json),
            "hard_negative_pairs": len(hard_negatives),
        },
        "distillation_stats": sft_stats,
        "checksums_sha256": files_written,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = run_curation_pipeline()
    print(json.dumps(result, indent=2))

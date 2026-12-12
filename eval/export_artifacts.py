"""Phase 4 -> Phase 5: Export evaluated traces and Pareto ablation bundle for Vercel Lab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from data_pipeline.schemas import build_json_task_registry, build_sql_task_registry
from eval.harness import DEFAULT_ARTIFACTS_DIR, run_evaluation_harness

DEFAULT_LAB_EXPORT_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "ml-systems-lab"
    / "services"
    / "ml-api"
    / "data"
    / "slm_eval_artifacts.json"
)


def export_vercel_lab_bundle(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    export_path: Path = DEFAULT_LAB_EXPORT_PATH,
) -> dict[str, Any]:
    """Export evaluated test tasks, traces, and Pareto ablation summary for `/labs/slm-eval`."""
    summary_path = artifacts_dir / "ablation_summary.json"
    traces_path = artifacts_dir / "eval_traces.jsonl"
    if not summary_path.exists() or not traces_path.exists():
        run_evaluation_harness(artifacts_dir=artifacts_dir)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    traces = [
        json.loads(line)
        for line in traces_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    test_sql = [t.model_dump() for t in build_sql_task_registry() if t.split == "test"]
    test_json = [t.model_dump() for t in build_json_task_registry() if t.split == "test"]

    bundle = {
        "schemas_evaluated": summary["schemas_evaluated"],
        "pareto": summary["ablation"],
        "sql_tasks": test_sql,
        "json_tasks": test_json,
        "traces": traces,
    }
    export_path.parent.mkdir(parents=True, exist_ok=True)
    export_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return {"export_path": str(export_path), "traces_exported": len(traces), "pareto_rows": len(bundle["pareto"])}


if __name__ == "__main__":
    print(json.dumps(export_vercel_lab_bundle(), indent=2))

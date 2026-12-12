"""Typed data contracts for tasks, deterministic verification, and eval traces."""

from typing import Any, Literal

from pydantic import BaseModel, Field

TrackType = Literal["sql", "json"]
SplitName = Literal["train", "val", "test"]
Difficulty = Literal["easy", "medium", "hard"]
ErrorType = Literal[
    "none",
    "forbidden_keyword",
    "multi_statement",
    "syntax_error",
    "runtime_error",
    "timeout",
    "result_mismatch",
    "invalid_json",
    "schema_violation",
    "invariant_violation",
    "runaway_length",
]


class SqlTaskSpec(BaseModel):
    """Specification for a multi-table SQL generation task."""

    task_id: str
    schema_id: str
    split: SplitName
    title: str
    prompt: str
    schema_ddl: str
    seed_sql: str
    gold_sql: str
    requires_order: bool = False
    max_output_chars: int = 2000
    difficulty: Difficulty = "medium"


class JsonTaskSpec(BaseModel):
    """Specification for a strict nested JSON extraction + invariants task."""

    task_id: str
    schema_id: str
    split: SplitName
    title: str
    prompt: str
    raw_text: str
    json_schema: dict[str, Any]
    invariant_names: list[str] = Field(default_factory=list)
    gold_json: dict[str, Any]
    max_output_chars: int = 4000
    difficulty: Difficulty = "medium"


class SqlVerificationResult(BaseModel):
    """Deterministic outcome of executing candidate SQL against gold SQL."""

    passed: bool
    syntax_valid: bool
    reward: float
    error_type: ErrorType
    error_message: str | None = None
    candidate_rows: list[list[Any]] = Field(default_factory=list)
    gold_rows: list[list[Any]] = Field(default_factory=list)
    elapsed_ms: float = 0.0


class JsonVerificationResult(BaseModel):
    """Deterministic outcome of validating JSON Schema and business invariants."""

    passed: bool
    syntax_valid: bool
    schema_valid: bool
    reward: float
    error_type: ErrorType
    violations: list[str] = Field(default_factory=list)
    parsed_payload: dict[str, Any] | None = None
    elapsed_ms: float = 0.0


class EvalTrace(BaseModel):
    """Full per-sample evaluation trace persisted across stages and quantizations."""

    prompt_id: str
    track: TrackType
    schema_id: str
    split: SplitName
    stage: str
    quantization: str
    decoding_mode: Literal["unconstrained", "fsm_grammar"]
    raw_output: str
    verified_pass: bool
    syntax_valid: bool
    reward: float
    error_type: ErrorType
    ttft_ms: float
    total_ms: float
    tokens_generated: int
    cost_per_1m: float

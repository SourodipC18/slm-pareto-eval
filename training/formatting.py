"""Shared prompt formatting and completion-only loss masking utilities."""

from __future__ import annotations

import json
from typing import Any

from verifier.models import JsonTaskSpec, SqlTaskSpec

SQL_SYSTEM_PROMPT = (
    "You are an expert read-only SQLite query generator. "
    "Given the DDL schema and question, output ONLY a single valid read-only SELECT (or WITH ... SELECT) query. "
    "Do not emit mutating statements or explanations."
)

JSON_SYSTEM_PROMPT = (
    "You are a strict structured-extraction engine. "
    "Extract entities from the input text into a single valid JSON object conforming strictly to the JSON Schema "
    "and all cross-field invariants. Output ONLY raw JSON."
)


def format_sql_user_prompt(task: SqlTaskSpec) -> str:
    """Format a Track A SQL task prompt including full DDL."""
    order_note = "Preserve exact ORDER BY ranking." if task.requires_order else "Row order is flexible."
    return (
        f"### Schema ({task.schema_id})\n"
        f"```sql\n{task.schema_ddl.strip()}\n```\n\n"
        f"### Question\n{task.prompt}\n"
        f"### Constraints\n- Read-only SQLite SELECT only.\n- {order_note}"
    )


def format_json_user_prompt(task: JsonTaskSpec) -> str:
    """Format a Track B JSON extraction task prompt including JSON Schema and invariants."""
    invariants = ", ".join(task.invariant_names) if task.invariant_names else "none"
    return (
        f"### Schema ({task.schema_id})\n"
        f"```json\n{json.dumps(task.json_schema, indent=2)}\n```\n\n"
        f"### Required Business Invariants\n{invariants}\n\n"
        f"### Source Text\n{task.raw_text}\n\n"
        f"### Task\n{task.prompt}"
    )


def build_chat_messages(
    task: SqlTaskSpec | JsonTaskSpec,
    assistant_content: str | None = None,
) -> list[dict[str, str]]:
    """Build ChatML messages for SFT, GRPO, or inference."""
    if isinstance(task, SqlTaskSpec):
        sys_prompt = SQL_SYSTEM_PROMPT
        user_prompt = format_sql_user_prompt(task)
    else:
        sys_prompt = JSON_SYSTEM_PROMPT
        user_prompt = format_json_user_prompt(task)

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if assistant_content is not None:
        messages.append({"role": "assistant", "content": assistant_content})
    return messages


def render_chatml(messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
    """Render ChatML text deterministically without requiring a HuggingFace download."""
    chunks: list[str] = []
    for msg in messages:
        chunks.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
    if add_generation_prompt:
        chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def mask_prompt_labels(
    input_ids: list[int],
    prompt_token_count: int,
    ignore_index: int = -100,
) -> list[int]:
    """Mask prompt/system/schema tokens with -100 so SFT loss only trains assistant completion tokens."""
    if prompt_token_count < 0 or prompt_token_count > len(input_ids):
        raise ValueError(f"Invalid prompt_token_count={prompt_token_count} for seq len {len(input_ids)}")
    return [ignore_index] * prompt_token_count + list(input_ids[prompt_token_count:])


def make_completion_only_example(
    tokenize_fn: Any,
    task: SqlTaskSpec | JsonTaskSpec,
    assistant_output: str,
) -> dict[str, list[int]]:
    """Tokenize full example and apply -100 loss mask over all prompt/schema tokens."""
    prompt_text = render_chatml(build_chat_messages(task), add_generation_prompt=True)
    full_text = render_chatml(build_chat_messages(task, assistant_content=assistant_output))

    prompt_ids: list[int] = list(tokenize_fn(prompt_text))
    full_ids: list[int] = list(tokenize_fn(full_text))
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Tokenizer prefix mismatch between prompt and full ChatML sequence.")
    labels = mask_prompt_labels(full_ids, prompt_token_count=len(prompt_ids))
    return {"input_ids": full_ids, "labels": labels}

"""Phase 4: Quantization hardware profiles, cost/1M-token modeling, and Pareto frontier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HardwareProfile:
    """GPU / API serving profile for amortized $/1M-token and VRAM calculations."""

    quantization: str
    gpu_name: str
    hourly_rate_usd: float
    vram_gb: float
    tokens_per_sec: float
    base_ttft_ms: float
    grammar_overhead_ms: float


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "FP16": HardwareProfile(
        quantization="FP16",
        gpu_name="A10G-24GB",
        hourly_rate_usd=1.10,
        vram_gb=7.4,
        tokens_per_sec=68.0,
        base_ttft_ms=42.0,
        grammar_overhead_ms=11.0,
    ),
    "AWQ-4bit": HardwareProfile(
        quantization="AWQ-4bit",
        gpu_name="L4-24GB",
        hourly_rate_usd=0.80,
        vram_gb=2.9,
        tokens_per_sec=128.0,
        base_ttft_ms=26.0,
        grammar_overhead_ms=9.0,
    ),
    "GGUF-Q4_K_M": HardwareProfile(
        quantization="GGUF-Q4_K_M",
        gpu_name="L4-24GB",
        hourly_rate_usd=0.80,
        vram_gb=2.6,
        tokens_per_sec=142.0,
        base_ttft_ms=23.0,
        grammar_overhead_ms=10.0,
    ),
    "GGUF-Q8_0": HardwareProfile(
        quantization="GGUF-Q8_0",
        gpu_name="L4-24GB",
        hourly_rate_usd=0.80,
        vram_gb=4.1,
        tokens_per_sec=96.0,
        base_ttft_ms=31.0,
        grammar_overhead_ms=9.5,
    ),
    "Cloud": HardwareProfile(
        quantization="Cloud",
        gpu_name="Frontier-API",
        hourly_rate_usd=0.0,
        vram_gb=0.0,
        tokens_per_sec=52.0,
        base_ttft_ms=280.0,
        grammar_overhead_ms=0.0,
    ),
}


def estimate_cost_per_1m_tokens(
    quantization: str,
    measured_tokens_per_sec: float | None = None,
    utilization: float = 0.65,
    continuous_batch_streams: int = 16,
) -> float:
    """Compute amortized USD per 1M generated tokens under continuous-batching GPU serving."""
    if quantization == "Cloud":
        return 3.00
    profile = HARDWARE_PROFILES[quantization]
    tps = measured_tokens_per_sec or profile.tokens_per_sec
    effective_tokens_per_hour = max(tps * continuous_batch_streams * 3600.0 * utilization, 1.0)
    return round((profile.hourly_rate_usd / effective_tokens_per_hour) * 1_000_000.0, 4)


def mark_pareto_frontier(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag rows that are non-dominated on (exec_acc ↑, p95_ms ↓, cost_per_1m ↓)."""
    annotated: list[dict[str, Any]] = []
    for i, candidate in enumerate(rows):
        dominated = False
        for j, other in enumerate(rows):
            if i == j:
                continue
            no_worse = (
                other["exec_acc"] >= candidate["exec_acc"]
                and other["p95_ms"] <= candidate["p95_ms"]
                and other["cost_per_1m"] <= candidate["cost_per_1m"]
            )
            strictly_better = (
                other["exec_acc"] > candidate["exec_acc"]
                or other["p95_ms"] < candidate["p95_ms"]
                or other["cost_per_1m"] < candidate["cost_per_1m"]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        updated = dict(candidate)
        updated["is_pareto_optimal"] = not dominated
        annotated.append(updated)
    return annotated

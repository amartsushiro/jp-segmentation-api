"""Pure numerical diagnostic functions.

Receives tensors or lists and returns data. Does not load models or print,
so they can be reused from bench.py, numerics.py, and pytest.
"""

from typing import Any, TypedDict

import torch


class StepStats(TypedDict):
    """Statistics collected for a single decoding step."""

    top_ids: list[int]
    margin: float  # top-1 logit minus top-2 logit
    top1_logit: float
    entropy: float  # in nats; low = model is confident


class TraceStep(StepStats):
    """Trace step containing step index and chosen token ID."""

    step: int
    chosen: int


def step_stats(logits: torch.Tensor, k: int = 5) -> StepStats:
    """Statistics of a decoding step.

    `logits` has shape [V] or [B, V]; if batched, only the first row is used.
    Everything is calculated in float32 to avoid adding noise to logits.
    """
    row = logits.reshape(-1, logits.shape[-1])[0].float()
    top = torch.topk(row, k)
    log_probs = torch.log_softmax(row, dim=-1)
    entropy = -(log_probs.exp() * log_probs).sum().item()
    return {
        "top_ids": [int(i) for i in top.indices.tolist()],
        "margin": float(top.values[0] - top.values[1]),
        "top1_logit": float(top.values[0]),
        "entropy": float(entropy),
    }


def make_trace_step(
    step: int, chosen: int, logits: torch.Tensor
) -> TraceStep:
    """Construct a trace element ready for JSON serialization."""
    stats = step_stats(logits)
    return {
        "step": step,
        "chosen": chosen,
        "top_ids": stats["top_ids"],
        "margin": stats["margin"],
        "top1_logit": stats["top1_logit"],
        "entropy": stats["entropy"],
    }


def first_divergence(
    a: list[TraceStep], b: list[TraceStep]
) -> int | None:
    """First step where two traces choose a different token.

    - Returns None if identical (same length and same tokens).
    - If one is a prefix of the other, returns the length of the shorter
      one (the step where one finished and the other continued).
    """
    for x, y in zip(a, b):
        if x["chosen"] != y["chosen"]:
            return x["step"]
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def divergence_report(
    a: list[TraceStep], b: list[TraceStep]
) -> dict[str, Any] | None:
    """Context of the divergence step: margins and candidates of both runs.

    Interpretation: margin ~0 and same top_ids in different order =>
    numerical tie.
    Large margin and still diverges => not noise; check input.
    """
    step = first_divergence(a, b)
    if step is None:
        return None
    if step >= len(a) or step >= len(b):
        return {"step": step, "reason": "one run finished early"}
    x, y = a[step], b[step]
    return {
        "step": step,
        "margin_a": x["margin"],
        "margin_b": y["margin"],
        "top_ids_a": x["top_ids"],
        "top_ids_b": y["top_ids"],
        "same_candidates": (
            set(x["top_ids"][:2]) == set(y["top_ids"][:2])
        ),
    }


def risky_steps(
    trace: list[TraceStep], threshold: float = 0.25
) -> int:
    """Number of steps with margin less than the threshold.

    The threshold should be comparable to the noise measured in
    numerics.py.
    """
    return sum(1 for t in trace if t["margin"] < threshold)


def risky_pct(
    trace: list[TraceStep], threshold: float = 0.25
) -> float:
    """Percentage of risky steps (0.0 if trace is empty)."""
    if not trace:
        return 0.0
    return 100.0 * risky_steps(trace, threshold) / len(trace)


def margin_histogram(
    trace: list[TraceStep],
    edges: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0),
) -> dict[str, int]:
    """Margin histogram.

    Useful as a comparative column bf16 vs int8 vs int4.
    """
    labels = [f"<{e}" for e in edges] + [f">={edges[-1]}"]
    counts = dict.fromkeys(labels, 0)
    for t in trace:
        for e in edges:
            if t["margin"] < e:
                counts[f"<{e}"] += 1
                break
        else:
            counts[f">={edges[-1]}"] += 1
    return counts


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    """Maximum absolute difference between two tensors.

    Calculated in float32 on CPU.
    """
    return float(
        (a.detach().float().cpu() - b.detach().float().cpu())
        .abs()
        .max()
    )

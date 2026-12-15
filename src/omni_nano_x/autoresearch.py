"""Karpathy-style autonomous hypothesis -> experiment -> val_bpb keep/revert loop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentProposal:
    name: str
    params: dict[str, object]


@dataclass(frozen=True)
class ExperimentDecision:
    name: str
    val_bpb: float
    best_val_bpb_after: float
    action: str  # "commit" or "revert"


def run_autoresearch_loop(
    baseline_val_bpb: float,
    proposals: list[ExperimentProposal],
    runner_fn: Callable[[ExperimentProposal], float],
) -> list[ExperimentDecision]:
    """Commits improvements to scalar `val_bpb` and reverts regressions automatically."""
    best = baseline_val_bpb
    history: list[ExperimentDecision] = []

    for prop in proposals:
        score = runner_fn(prop)
        if score < best - 1e-5:
            best = score
            action = "commit"
        else:
            action = "revert"
        history.append(
            ExperimentDecision(
                name=prop.name,
                val_bpb=round(score, 4),
                best_val_bpb_after=round(best, 4),
                action=action,
            )
        )
    return history

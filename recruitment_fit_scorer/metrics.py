from __future__ import annotations

from typing import List

from schemas import CandidateResult, RunMetrics


def compute_run_metrics(results: List[CandidateResult]) -> RunMetrics:
    """
    Aggregate candidate fit scores into run-level metrics.
    """
    if not results:
        return RunMetrics(
            average_score=0.0,
            highest_score=0.0,
            lowest_score=0.0,
            num_candidates=0,
        )

    scores = [r.fit.final_score for r in results]
    avg = sum(scores) / len(scores)
    highest = max(scores)
    lowest = min(scores)

    return RunMetrics(
        average_score=round(avg, 2),
        highest_score=round(highest, 2),
        lowest_score=round(lowest, 2),
        num_candidates=len(results),
    )


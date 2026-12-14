"""Pure scoring: weighted criteria minus deterministic penalties."""

from .errors import DatasetError

MAX_SCORE = 10.0


def clamp(value: float) -> float:
    return max(0.0, min(float(value), MAX_SCORE))


def final_score(criteria: list[dict], evaluations: list[dict], penalty: float) -> float:
    """Weighted mean of successful evaluations, minus penalties, clamped to 0-10."""
    weights = {criterion["id"]: criterion["weight"] for criterion in criteria}
    scores = {
        evaluation["criterion_id"]: evaluation["score"]
        for evaluation in evaluations
        if evaluation.get("status") == "ok"
    }
    if set(scores) != set(weights):
        missing = sorted(set(weights) - set(scores))
        raise DatasetError(f"Cannot score, missing evaluations: {', '.join(missing)}")
    weighted = sum(weights[criterion_id] * score for criterion_id, score in scores.items())
    return round(clamp(weighted - penalty), 2)

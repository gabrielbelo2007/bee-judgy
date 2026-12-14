"""Deterministic, config-driven eligibility rules. No LLM involved."""

from .text import normalize

NUMERIC_OPS = {"lt", "lte", "gt", "gte"}
STRING_OPS = {"eq", "contains", "in"}

COMPARATORS = {
    "lt": lambda a, b: a < b,
    "lte": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "gte": lambda a, b: a >= b,
}


def _number(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _matches(candidate: dict, rule: dict) -> bool:
    raw = str(candidate.get(rule["field"], "")).strip()
    op, expected = rule["op"], rule["value"]
    if op in NUMERIC_OPS:
        actual = _number(raw)
        return actual is not None and COMPARATORS[op](actual, float(expected))
    if op == "eq":
        return normalize(raw) == normalize(expected)
    if op == "contains":
        return normalize(expected) in normalize(raw)
    if op == "in":
        return normalize(raw) in {normalize(item) for item in expected}
    raise ValueError(f"Unknown operator: {op}")


def check_eligibility(candidate: dict, rules: list[dict]) -> dict:
    """Apply every rule and collect blocks and penalties.

    A candidate with at least one block is ineligible. Penalties always apply
    to the final score, whether or not the candidate is eligible.
    """
    blocking_reasons, penalties = [], []
    for rule in rules:
        if not _matches(candidate, rule):
            continue
        if rule["action"] == "block":
            blocking_reasons.append(rule["reason"])
        else:
            penalties.append({"reason": rule["reason"], "points": rule["points"]})
    return {
        "eligible": not blocking_reasons,
        "blocking_reasons": blocking_reasons,
        "penalty": round(sum(item["points"] for item in penalties), 2),
        "penalties": penalties,
    }

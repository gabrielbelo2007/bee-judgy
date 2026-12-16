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


def normalize_rule(rule: dict) -> dict:
    """Pre-normalize expected values so they are not recomputed per candidate."""
    if rule["op"] not in STRING_OPS:
        return rule
    value = rule["value"]
    if rule["op"] == "in":
        normalized = frozenset(normalize(item) for item in value)
    else:
        normalized = normalize(value)
    return {**rule, "_normalized": normalized}


def _matches(candidate: dict, rule: dict, normalized_fields: dict) -> bool:
    field = rule["field"]
    raw = str(candidate.get(field, "")).strip()
    op, expected = rule["op"], rule["value"]
    if op in NUMERIC_OPS:
        actual = _number(raw)
        return actual is not None and COMPARATORS[op](actual, float(expected))
    if field not in normalized_fields:
        normalized_fields[field] = normalize(raw)
    value = normalized_fields[field]
    if op == "eq":
        target = rule["_normalized"] if "_normalized" in rule else normalize(expected)
        return value == target
    if op == "contains":
        target = rule["_normalized"] if "_normalized" in rule else normalize(expected)
        return target in value
    if op == "in":
        targets = rule["_normalized"] if "_normalized" in rule else {normalize(item) for item in expected}
        return value in targets
    raise ValueError(f"Unknown operator: {op}")


def check_eligibility(candidate: dict, rules: list[dict]) -> dict:
    """Apply every rule and collect blocks and penalties.

    A candidate with at least one block is ineligible. Penalties always apply
    to the final score, whether or not the candidate is eligible.
    """
    blocking_reasons, penalties = [], []
    normalized_fields = {}
    for rule in rules:
        if not _matches(candidate, rule, normalized_fields):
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

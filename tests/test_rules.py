import pytest

from judgy.rules import check_eligibility, normalize_rule

RULES = [
    {"field": "status", "op": "eq", "value": "Withdrawn", "action": "block", "reason": "Withdrawn", "points": 0.0},
    {"field": "years", "op": "lt", "value": 1, "action": "block", "reason": "Too junior", "points": 0.0},
    {"field": "notes", "op": "contains", "value": "missing cv", "action": "penalty", "reason": "Missing CV", "points": 0.5},
    {"field": "notes", "op": "contains", "value": "late", "action": "penalty", "reason": "Late", "points": 1.0},
    {"field": "track", "op": "in", "value": ["data", "ai"], "action": "block", "reason": "Wrong track", "points": 0.0},
]


def test_clean_candidate_is_eligible():
    result = check_eligibility({"status": "ACTIVE", "years": "3", "notes": "", "track": "backend"}, RULES)
    assert result["eligible"] is True
    assert result["penalty"] == 0.0


def test_blocking_rules_are_case_and_accent_insensitive():
    result = check_eligibility({"status": " withdrawN ", "years": "5", "track": "backend"}, RULES)
    assert result["eligible"] is False
    assert result["blocking_reasons"] == ["Withdrawn"]


def test_numeric_and_in_rules():
    assert not check_eligibility({"years": "0"}, RULES)["eligible"]
    assert check_eligibility({"years": "1"}, RULES)["eligible"] is True
    assert check_eligibility({"track": "AI"}, RULES)["eligible"] is False


def test_penalties_add_up():
    result = check_eligibility({"years": "2", "notes": "Late, missing CV"}, RULES)
    assert result["eligible"] is True
    assert result["penalty"] == 1.5
    assert [item["reason"] for item in result["penalties"]] == ["Missing CV", "Late"]


def test_missing_field_does_not_match():
    result = check_eligibility({"status": "", "years": "", "track": ""}, RULES)
    assert result["eligible"] is True


def test_missing_field_does_not_match_the_literal_none():
    rule = {"field": "missing", "op": "eq", "value": "none", "action": "block",
            "reason": "blocked", "points": 0.0}
    result = check_eligibility({}, [rule])
    assert result["eligible"] is True


def test_unknown_operator_is_an_error():
    rule = {"field": "status", "op": "nope", "value": "x", "action": "block",
            "reason": "blocked", "points": 0.0}
    with pytest.raises(ValueError, match="Unknown operator: nope"):
        check_eligibility({"status": "x"}, [rule])


def test_penalty_rounds_to_two_decimals():
    rule = {"field": "status", "op": "eq", "value": "active", "action": "penalty",
            "reason": "penalty", "points": 0.126}
    assert check_eligibility({"status": "active"}, [rule])["penalty"] == 0.13


def test_pre_normalized_rules_match_the_same():
    prepared = [normalize_rule(rule) for rule in RULES]
    candidates = [
        {"status": " withdrawN ", "years": "5", "track": "AI"},
        {"status": "active", "years": "2", "notes": "Late, missing CV", "track": "backend"},
        {"status": "", "years": "0", "notes": "", "track": ""},
    ]
    for candidate in candidates:
        assert check_eligibility(candidate, prepared) == check_eligibility(candidate, RULES)

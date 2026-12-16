"""Property-based tests for the pure, shared logic."""

import html
import json
from collections import Counter

import pytest
from hypothesis import given, strategies as st

from judgy.dataset import candidate_id, format_profile, redact_candidate
from judgy.decision import decide, rank
from judgy.llm import parse_evaluation
from judgy.reports import _cell, _csv_value
from judgy.rules import check_eligibility, normalize_rule
from judgy.scoring import final_score
from judgy.text import escape_html, normalize, short_hash

TEXT = st.text(max_size=30)
WORD = st.text(alphabet="abcABC- ", min_size=1, max_size=10)
LABELS = {
    "selected": "Selected",
    "not_selected": "Not selected",
    "ineligible": "Ineligible",
    "error": "Error",
}
ANY_FLOAT = st.floats(allow_nan=False, allow_infinity=False)
SCORE = st.floats(
    min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False
)


@st.composite
def string_rules(draw):
    op = draw(st.sampled_from(["eq", "contains", "in"]))
    value = (
        draw(st.lists(st.text(max_size=10), max_size=4))
        if op == "in"
        else draw(st.text(max_size=10))
    )
    return {
        "field": "f",
        "op": op,
        "value": value,
        "action": "block",
        "reason": "blocked",
        "points": 0.0,
    }


@st.composite
def numeric_rules(draw):
    return {
        "field": "n",
        "op": draw(st.sampled_from(["lt", "lte", "gt", "gte"])),
        "value": draw(st.integers(-10, 10)),
        "action": "penalty",
        "reason": "penalty",
        "points": 0.5,
    }


@st.composite
def weighted_scores(draw):
    count = draw(st.integers(min_value=1, max_value=4))
    weights = draw(st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=count,
        max_size=count,
    ))
    scores = draw(st.lists(SCORE, min_size=count, max_size=count))
    penalty = draw(st.floats(
        min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False
    ))
    return weights, scores, penalty


@st.composite
def result_sets(draw):
    count = draw(st.integers(min_value=0, max_value=8))
    order = draw(st.permutations(range(count)))
    results = []
    for index in order:
        status = draw(st.sampled_from(["ok", "error"]))
        eligible = draw(st.booleans())
        score = draw(SCORE) if status == "ok" and eligible else None
        results.append(
            {
                "id": f"c{index}",
                "status": status,
                "eligible": eligible,
                "final_score": score,
                "criteria_scores": {"a": score},
                "candidate": {
                    "submitted": f"2026-01-{1 + index:02d}",
                    "group": draw(st.sampled_from(["G1", "G2", "G3"])),
                },
            }
        )
    return results


@given(TEXT)
def test_normalize_is_idempotent_and_ignores_surrounding_whitespace(text):
    normalized = normalize(text)
    assert normalize(normalized) == normalized
    assert normalize(f" \t{text}\n") == normalized


@given(TEXT)
def test_escape_html_round_trips_and_removes_angle_brackets(text):
    escaped = escape_html(text)
    assert "<" not in escaped and ">" not in escaped
    assert html.unescape(escaped) == text


@given(TEXT)
def test_short_hash_is_stable_and_hex(text):
    digest = short_hash(text)
    assert digest == short_hash(text)
    assert len(digest) == 12
    assert set(digest) <= set("0123456789abcdef")


@given(ANY_FLOAT, TEXT, st.lists(TEXT, max_size=4), st.lists(TEXT, max_size=4))
def test_parse_evaluation_clamps_and_preserves_fields(
    score, rationale, evidence, red_flags
):
    payload = json.dumps(
        {
            "score": score,
            "rationale": rationale,
            "evidence": evidence,
            "red_flags": red_flags,
        }
    )
    parsed = parse_evaluation(payload)
    assert parsed == {
        "score": max(0.0, min(float(score), 10.0)),
        "rationale": rationale.strip(),
        "evidence": evidence,
        "red_flags": red_flags,
    }


@given(
    st.sampled_from([None, True, False, "8", [8], {"value": 8}]),
    TEXT,
    st.lists(TEXT, max_size=2),
)
def test_parse_evaluation_rejects_non_numeric_score(score, rationale, evidence):
    payload = json.dumps({"score": score, "rationale": rationale, "evidence": evidence})
    with pytest.raises(ValueError, match="score"):
        parse_evaluation(payload)


@given(weighted_scores())
def test_final_score_matches_weighted_sum_and_stays_bounded(data):
    weights, scores, penalty = data
    criteria = [{"id": str(i), "weight": weight} for i, weight in enumerate(weights)]
    evaluations = [
        {"criterion_id": str(i), "score": score, "status": "ok"}
        for i, score in enumerate(scores)
    ]
    result = final_score(criteria, evaluations, penalty)
    expected = round(
        max(0.0, min(10.0, sum(w * s for w, s in zip(weights, scores)) - penalty)),
        2,
    )
    assert result == expected
    assert 0.0 <= result <= 10.0


@given(
    st.one_of(string_rules(), numeric_rules()),
    st.text(max_size=20),
    st.text(max_size=20),
)
def test_normalize_rule_preserves_behavior(rule, text, number_text):
    candidate = {"f": text, "n": number_text}
    assert check_eligibility(candidate, [normalize_rule(rule)]) == check_eligibility(
        candidate, [rule]
    )


@given(
    st.lists(st.one_of(string_rules(), numeric_rules()), max_size=5),
    st.text(max_size=10),
    st.text(max_size=10),
)
def test_eligibility_blocks_and_penalties_are_consistent(rules, text, number_text):
    candidate = {"f": text, "n": number_text}
    result = check_eligibility(candidate, rules)
    assert result["eligible"] == (not result["blocking_reasons"])
    assert result["penalty"] == round(
        sum(item["points"] for item in result["penalties"]), 2
    )
    matched_blocking = [
        rule["reason"]
        for rule in rules
        if rule["action"] == "block"
        and check_eligibility(candidate, [rule])["blocking_reasons"]
    ]
    assert result["blocking_reasons"] == matched_blocking


@given(result_sets())
def test_rank_keeps_only_eligible_ok_results_in_score_order(results):
    ranked = rank(results, ["-final_score"])
    assert all(r["status"] == "ok" and r["eligible"] for r in ranked)
    expected_ids = {r["id"] for r in results if r["status"] == "ok" and r["eligible"]}
    assert {r["id"] for r in ranked} == expected_ids
    scores = [r["final_score"] for r in ranked]
    assert scores == sorted(scores, reverse=True)


@given(result_sets(), st.integers(min_value=0, max_value=8))
def test_top_k_selects_at_most_k_from_the_ranked_prefix(results, k):
    ranking = decide(
        results,
        {"strategy": "top_k", "k": k, "tiebreak": ["-final_score"]},
        LABELS,
    )
    expected_ranked = [r for r in results if r["status"] == "ok" and r["eligible"]]
    ranked = [r for r in ranking if r["rank"] is not None]
    selected = [r for r in ranked if r["selected"]]
    assert len(ranked) == len(expected_ranked)
    assert [r["rank"] for r in ranked] == list(range(1, len(ranked) + 1))
    assert selected == ranked[:k]
    assert all(r["decision"] == LABELS["selected"] for r in selected)
    assert all(
        r["decision"] == LABELS["not_selected"] and r["selected"] is False
        for r in ranked[k:]
    )
    assert all(
        r["rank"] is None and r["selected"] is False
        for r in ranking
        if r["status"] != "ok" or not r["eligible"]
    )


@given(result_sets(), SCORE)
def test_threshold_selects_exactly_results_at_or_above_the_cutoff(results, min_score):
    ranking = decide(
        results,
        {"strategy": "threshold", "min_score": min_score, "tiebreak": ["-final_score"]},
        LABELS,
    )
    expected_ranked = [r for r in results if r["status"] == "ok" and r["eligible"]]
    ranked = [r for r in ranking if r["rank"] is not None]
    selected = [r for r in ranked if r["selected"]]
    expected = [r for r in ranked if r["final_score"] >= min_score]
    assert len(ranked) == len(expected_ranked)
    assert selected == expected
    assert all(
        r["selected"] is False and r["decision"] == LABELS["not_selected"]
        for r in ranked
        if r not in selected
    )
    assert all(
        r["rank"] is None and r["selected"] is False
        for r in ranking
        if r["status"] != "ok" or not r["eligible"]
    )


@given(result_sets(), st.integers(min_value=1, max_value=3), st.integers(min_value=0, max_value=5))
def test_quota_respects_per_group_and_total_caps(results, max_per_group, limit):
    strategy = {
        "strategy": "quota",
        "group_by": "group",
        "max_per_group": max_per_group,
        "k": limit,
        "tiebreak": ["-final_score"],
    }
    ranking = decide(results, strategy, LABELS)
    selected = [r for r in ranking if r["selected"]]
    assert len(selected) <= limit
    counts = Counter(r["candidate"]["group"] for r in selected)
    assert all(count <= max_per_group for count in counts.values())

    expected = []
    per_group = {}
    for result in rank(results, ["-final_score"]):
        if len(expected) >= limit:
            break
        group = result["candidate"]["group"]
        if per_group.get(group, 0) >= max_per_group:
            continue
        per_group[group] = per_group.get(group, 0) + 1
        expected.append(result["id"])
    assert [r["id"] for r in selected] == expected
    assert all(
        r["rank"] is None and r["selected"] is False
        for r in ranking
        if r["status"] != "ok" or not r["eligible"]
    )


@given(st.text())
def test_csv_value_neutralizes_formula_prefixes(value):
    sanitized = _csv_value(value)
    if value.startswith(("=", "+", "-", "@", "\t", "\r")):
        assert sanitized == "'" + value
    else:
        assert sanitized == value


@given(st.text())
def test_cell_removes_raw_html_and_newlines(text):
    cell = _cell(text)
    assert "<" not in cell and ">" not in cell
    assert "\n" not in cell and "\r" not in cell


@given(WORD)
def test_candidate_id_is_case_insensitive(name):
    expected = candidate_id({"name": name}, ["name"])
    assert expected == candidate_id({"name": name.upper()}, ["name"])
    assert expected == candidate_id({"name": name.lower()}, ["name"])


@given(TEXT)
def test_format_profile_escapes_candidate_values(value):
    rendered = format_profile({"summary": value}, [{"key": "summary", "label": "Summary"}])
    assert "<" not in rendered and ">" not in rendered
    if value:
        assert escape_html(value) in rendered
    else:
        assert "(not provided)" in rendered


@given(st.text(alphabet="0123456789", min_size=1, max_size=10), st.text(max_size=10))
def test_redact_candidate_keeps_only_allowed_fields_and_id(digits, summary):
    secret = f"SECRET-{digits}"
    config = {
        "dataset": {
            "id_fields": ["name"],
            "profile_fields": [{"key": "summary", "label": "Summary"}],
        },
        "output": {"redact_non_profile": True},
    }
    candidate = {
        "id": "abc",
        "name": "Alice",
        "summary": summary,
        "email": secret,
        "duplicates_of": [{"email": secret, "name": "Alice"}],
    }
    redacted = redact_candidate(candidate, config)
    assert redacted == {
        "id": "abc",
        "name": "Alice",
        "summary": summary,
        "duplicates_of": [{"name": "Alice"}],
    }
    assert secret not in json.dumps(redacted)

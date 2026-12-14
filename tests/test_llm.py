import pytest

from judgy.llm import parse_evaluation


def test_parses_fenced_json():
    evaluation = parse_evaluation('```json\n{"score": 8.5, "rationale": "good"}\n```')
    assert evaluation["score"] == 8.5
    assert evaluation["rationale"] == "good"
    assert evaluation["evidence"] == []


def test_clamps_score():
    assert parse_evaluation('{"score": 42}')["score"] == 10.0
    assert parse_evaluation('{"score": -1}')["score"] == 0.0


@pytest.mark.parametrize("body", ['{"rationale": "no score"}', '{"score": true}', '{"score": "8"}'])
def test_missing_or_invalid_score_is_an_error(body):
    with pytest.raises(ValueError, match="score"):
        parse_evaluation(body)


def test_invalid_evidence_is_an_error():
    with pytest.raises(ValueError, match="evidence"):
        parse_evaluation('{"score": 8, "evidence": "not a list"}')

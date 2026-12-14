import pytest

from judgy.errors import DatasetError
from judgy.scoring import final_score

CRITERIA = [{"id": "a", "weight": 0.6}, {"id": "b", "weight": 0.4}]


def evaluations(a=8.0, b=6.0):
    return [{"criterion_id": "a", "score": a, "status": "ok"}, {"criterion_id": "b", "score": b, "status": "ok"}]


def test_weighted_score():
    assert final_score(CRITERIA, evaluations(), 0.0) == 7.2


def test_penalty_applies_and_clamps_at_zero():
    assert final_score(CRITERIA, evaluations(), 2.2) == 5.0
    assert final_score(CRITERIA, evaluations(), 99.0) == 0.0


def test_missing_evaluation_is_an_error():
    with pytest.raises(DatasetError, match="missing evaluations"):
        final_score(CRITERIA, evaluations()[:1], 0.0)

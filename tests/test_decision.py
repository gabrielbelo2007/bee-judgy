import sys
from types import ModuleType

import pytest

from judgy.decision import decide
from judgy.errors import DecisionError

LABELS = {"selected": "Selected", "not_selected": "Not selected", "ineligible": "Ineligible", "error": "Error"}


def make_result(pid, score, eligible=True, status="ok", a=None, submitted="2026-01-01", group="G1"):
    return {
        "id": pid,
        "status": status,
        "eligible": eligible,
        "final_score": score,
        "criteria_scores": {"a": score if a is None else a},
        "candidate": {"submitted": submitted, "group": group},
    }


def strategy(**overrides):
    return {"strategy": "top_k", "k": 2, "tiebreak": ["-final_score"], **overrides}


def test_top_k_ranks_and_labels():
    results = [make_result("low", 6.0), make_result("high", 9.0), make_result("gone", 10.0, eligible=False),
               make_result("broken", 10.0, status="error")]
    ranking = decide(results, strategy(k=1), LABELS)
    assert [result["id"] for result in ranking] == ["high", "low", "broken", "gone"]
    assert ranking[0]["selected"] is True
    assert ranking[1]["decision"] == "Not selected"
    assert ranking[2]["decision"] == "Error"
    assert ranking[3]["decision"] == "Ineligible"


def test_threshold():
    results = [make_result("a", 7.0), make_result("b", 6.9)]
    ranking = decide(results, strategy(strategy="threshold", min_score=7.0), LABELS)
    assert [result["selected"] for result in ranking] == [True, False]


def test_quota_per_group():
    results = [make_result("a1", 9.0, group="G1"), make_result("a2", 8.0, group="G1"),
               make_result("b1", 1.0, group="G2")]
    ranking = decide(results, strategy(strategy="quota", group_by="group", max_per_group=1), LABELS)
    assert [result["id"] for result in ranking] == ["a1", "b1", "a2"]
    assert [result["selected"] for result in ranking] == [True, True, False]


def test_custom_hook_controls_order(monkeypatch):
    module = ModuleType("judgy_test_hook")
    module.pick = lambda results, options: [results[-1]["id"], results[0]["id"]][: options["limit"]]
    monkeypatch.setitem(sys.modules, "judgy_test_hook", module)
    results = [make_result("a", 9.0), make_result("b", 8.0), make_result("c", 7.0)]
    custom = {"entrypoint": "judgy_test_hook:pick", "options": {"limit": 2}}
    ranking = decide(results, strategy(strategy="custom", custom=custom), LABELS)
    assert [result["id"] for result in ranking] == ["c", "a", "b"]
    assert [result["selected"] for result in ranking] == [True, True, False]


def test_custom_hook_is_imported_relative_to_config_dir(tmp_path, monkeypatch):
    (tmp_path / "judgy_local_hook.py").write_text(
        "def pick(results, options):\n    return [results[0]['id']]\n",
        encoding="utf-8",
    )
    monkeypatch.delitem(sys.modules, "judgy_local_hook", raising=False)
    custom = {"entrypoint": "judgy_local_hook:pick", "options": {}}
    results = [make_result("a", 9.0), make_result("b", 8.0)]
    ranking = decide(
        results, strategy(strategy="custom", custom=custom), LABELS, base_dir=tmp_path
    )
    assert [result["id"] for result in ranking] == ["a", "b"]


def test_custom_hook_cannot_select_unknown_ids(monkeypatch):
    module = ModuleType("judgy_bad_hook")
    module.pick = lambda results, options: ["ghost"]
    monkeypatch.setitem(sys.modules, "judgy_bad_hook", module)
    custom = {"entrypoint": "judgy_bad_hook:pick", "options": {}}
    with pytest.raises(DecisionError, match="unknown or ineligible"):
        decide([make_result("a", 9.0)], strategy(strategy="custom", custom=custom), LABELS)


def test_tiebreak_uses_criterion_then_column():
    results = [
        make_result("alpha", 8.0, a=7.0, submitted="2026-02-01"),
        make_result("beta", 8.0, a=7.0, submitted="2026-01-01"),
        make_result("gamma", 8.0, a=9.0, submitted="2026-03-01"),
    ]
    ranking = decide(results, strategy(tiebreak=["-final_score", "-a", "submitted"]), LABELS)
    assert [result["id"] for result in ranking] == ["gamma", "beta", "alpha"]

import importlib
import sys
from types import ModuleType

import pytest

from judgy.decision import decide, rank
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


def test_quota_counts_multiple_picks_in_a_group():
    results = [
        make_result("a1", 9.0, group="G1"),
        make_result("a2", 8.0, group="G1"),
        make_result("a3", 7.0, group="G1"),
    ]
    ranking = decide(
        results,
        strategy(strategy="quota", group_by="group", max_per_group=2, k=None),
        LABELS,
    )
    assert [result["id"] for result in ranking] == ["a1", "a2", "a3"]
    assert [result["selected"] for result in ranking] == [True, True, False]


def test_quota_treats_missing_group_as_empty_string():
    results = [
        {"id": "missing", "status": "ok", "eligible": True, "final_score": 9.0,
         "criteria_scores": {}, "candidate": {}},
        {"id": "empty", "status": "ok", "eligible": True, "final_score": 8.0,
         "criteria_scores": {}, "candidate": {"group": ""}},
    ]
    ranking = decide(results, strategy(strategy="quota", group_by="group", max_per_group=1), LABELS)
    assert [result["id"] for result in ranking] == ["missing", "empty"]
    assert [result["selected"] for result in ranking] == [True, False]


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
    assert str(tmp_path.resolve()) not in sys.path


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


def test_tiebreak_treats_missing_scores_as_zero_and_missing_fields_as_empty():
    missing_score = {"id": "missing", "status": "ok", "eligible": True,
                     "criteria_scores": {"a": None}, "candidate": {}}
    low = {"id": "low", "status": "ok", "eligible": True, "final_score": 0.5,
           "criteria_scores": {"a": 0.5}, "candidate": {"submitted": "a"}}
    assert [r["id"] for r in rank([missing_score, low], ["-final_score"])] == ["low", "missing"]
    assert [r["id"] for r in rank([low, missing_score], ["a"])] == ["missing", "low"]
    assert [r["id"] for r in rank([low, missing_score], ["submitted"])] == ["missing", "low"]


def test_custom_hook_errors_are_wrapped(monkeypatch):
    module = ModuleType("judgy_error_hook")
    module.crash = lambda results, options: 1 / 0
    module.string = lambda results, options: "not a list"
    module.ints = lambda results, options: [1]
    module.dupes = lambda results, options: ["a", "a"]
    module.not_callable = 42
    monkeypatch.setitem(sys.modules, "judgy_error_hook", module)
    results = [make_result("a", 9.0)]

    for entrypoint, message in [
        ("judgy_error_hook:crash", "Decision hook failed"),
        ("judgy_error_hook:string", "list of candidate ids"),
        ("judgy_error_hook:ints", "list of candidate ids"),
        ("judgy_error_hook:dupes", "duplicate ids"),
        ("judgy_error_hook:not_callable", "not callable"),
        ("judgy_error_hook:missing", "Cannot load decision hook"),
        ("no_such_module_xyz:pick", "Cannot load decision hook"),
    ]:
        custom = {"entrypoint": entrypoint, "options": {}}
        with pytest.raises(DecisionError, match=message):
            decide(results, strategy(strategy="custom", custom=custom), LABELS)

    with pytest.raises(DecisionError, match="Unknown decision strategy: nope"):
        decide(results, strategy(strategy="nope"), LABELS)


def test_hook_attribute_can_be_nested(monkeypatch):
    module = ModuleType("judgy_nested_hook")
    module.picker = ModuleType("judgy_nested_hook.picker")
    module.picker.pick = lambda results, options: ["a"]
    monkeypatch.setitem(sys.modules, "judgy_nested_hook", module)
    custom = {"entrypoint": "judgy_nested_hook:picker.pick", "options": {}}
    ranking = decide([make_result("a", 9.0)], strategy(strategy="custom", custom=custom), LABELS)
    assert ranking[0]["selected"] is True


def test_hook_without_base_dir_does_not_touch_sys_path(monkeypatch):
    module = ModuleType("judgy_no_base_hook")
    module.pick = lambda results, options: [results[0]["id"]]
    monkeypatch.setitem(sys.modules, "judgy_no_base_hook", module)
    real_import = importlib.import_module
    observed = []

    def spy(name):
        observed.append(None in sys.path)
        return real_import(name)

    monkeypatch.setattr("judgy.decision.importlib.import_module", spy)
    custom = {"entrypoint": "judgy_no_base_hook:pick", "options": {}}
    ranking = decide([make_result("a", 9.0)], strategy(strategy="custom", custom=custom), LABELS)
    assert ranking[0]["selected"] is True
    assert observed == [False]


def test_hook_loading_keeps_existing_and_prepends_local_path(tmp_path, monkeypatch):
    (tmp_path / "judgy_existing_hook.py").write_text(
        "def pick(results, options):\n    return [results[0]['id']]\n", encoding="utf-8"
    )
    monkeypatch.delitem(sys.modules, "judgy_existing_hook", raising=False)
    original_path = list(sys.path)
    sys.path.append(str(tmp_path.resolve()))
    try:
        ranking = decide(
            [make_result("a", 9.0)],
            strategy(strategy="custom", custom={"entrypoint": "judgy_existing_hook:pick", "options": {}}),
            LABELS,
            base_dir=tmp_path,
        )
        assert ranking[0]["selected"] is True
        assert str(tmp_path.resolve()) in sys.path
    finally:
        sys.path[:] = original_path
        sys.modules.pop("judgy_existing_hook", None)

    decoy_dir = tmp_path / "decoy"
    decoy_dir.mkdir()
    (decoy_dir / "judgy_shadow_hook.py").write_text(
        "def pick(results, options):\n    return []\n", encoding="utf-8"
    )
    (tmp_path / "judgy_shadow_hook.py").write_text(
        "def pick(results, options):\n    return [results[0]['id']]\n", encoding="utf-8"
    )
    monkeypatch.delitem(sys.modules, "judgy_shadow_hook", raising=False)
    sys.path.insert(0, str(decoy_dir))
    try:
        ranking = decide(
            [make_result("a", 9.0)],
            strategy(strategy="custom", custom={"entrypoint": "judgy_shadow_hook:pick", "options": {}}),
            LABELS,
            base_dir=tmp_path,
        )
        assert ranking[0]["selected"] is True
    finally:
        sys.path[:] = original_path
        sys.modules.pop("judgy_shadow_hook", None)

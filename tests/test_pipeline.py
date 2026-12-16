import json

from judgy.config import load_config
from judgy.pipeline import Pipeline
from support import DEFAULT_ROWS, FakeClient, make_project, write_csv


def _config(tmp_path):
    return load_config(make_project(tmp_path))


def test_run_selects_and_marks_ineligible(tmp_path):
    config = _config(tmp_path)
    client = FakeClient()
    ranking = Pipeline(config, client, use_cache=False).run()

    assert len(ranking) == 3
    assert [result["candidate"]["name"] for result in ranking] == ["Bob", "Alice", "Cara"]
    assert [result["selected"] for result in ranking] == [True, True, False]
    assert ranking[0]["final_score"] == 7.2
    assert ranking[2]["decision"] == "Ineligible"
    assert ranking[2]["blocking_reasons"] == ["Withdrawn"]
    assert len(client.calls) == 4  # 2 eligible candidates x 2 criteria


def test_cache_skips_second_run(tmp_path):
    config = _config(tmp_path)
    first = FakeClient()
    first_ranking = Pipeline(config, first).run()
    assert len(first.calls) == 4

    second = FakeClient()
    second_ranking = Pipeline(config, second).run()
    assert second.calls == []
    assert [(r["id"], r["final_score"]) for r in second_ranking] == [
        (r["id"], r["final_score"]) for r in first_ranking
    ]


def test_cache_invalidates_when_a_candidate_changes(tmp_path):
    config = _config(tmp_path)
    Pipeline(config, FakeClient()).run()

    rows = [list(row) for row in DEFAULT_ROWS]
    rows[0][5] = "Alice rewrote her summary"
    write_csv(config["dataset"]["path"], rows)

    second = FakeClient()
    Pipeline(config, second).run()
    assert len(second.calls) == 2  # only Alice's two criteria are re-evaluated


def test_malformed_judge_output_is_retried_once(tmp_path):
    class RepairingClient:
        def __init__(self):
            self.calls = []
            self.repaired = False

        def complete(self, system, user):
            self.calls.append(user)
            if not self.repaired and 'Evaluate criterion "a"' in user and "Alice summary" in user:
                self.repaired = True
                return '{"rationale": "missing score"}'
            score = 8.0 if 'Evaluate criterion "a"' in user else 6.0
            return json.dumps({"score": score, "rationale": "because", "evidence": ["e"], "red_flags": []})

    config = _config(tmp_path)
    client = RepairingClient()
    ranking = Pipeline(config, client, use_cache=False).run(max_concurrency=1)
    assert all(result["status"] == "ok" for result in ranking)
    alice = next(result for result in ranking if result["candidate"]["name"] == "Alice")
    assert alice["final_score"] == 7.2
    assert len(client.calls) == 5
    assert any("previous output was rejected" in call for call in client.calls)


def test_repeated_malformed_output_fails_after_the_retry(tmp_path):
    class BadClient:
        def __init__(self):
            self.calls = 0

        def complete(self, system, user):
            self.calls += 1
            return '{"rationale": "missing score"}'

    config = _config(tmp_path)
    client = BadClient()
    ranking = Pipeline(config, client, use_cache=False).run(max_concurrency=1)
    failed = [result for result in ranking if result["status"] == "error"]
    assert len(failed) == 2
    assert client.calls == 8  # 2 eligible candidates x 2 criteria x 2 attempts


def test_cache_ignores_unused_candidate_columns(tmp_path):
    config = _config(tmp_path)
    Pipeline(config, FakeClient()).run()

    rows = [list(row) for row in DEFAULT_ROWS]
    rows[0][1] = "alice-new@example.com"
    write_csv(config["dataset"]["path"], rows)

    second = FakeClient()
    ranking = Pipeline(config, second).run()
    assert second.calls == []
    alice = next(result for result in ranking if result["candidate"]["name"] == "Alice")
    assert alice["candidate"]["email"] == "alice-new@example.com"


def test_cached_results_keep_distinct_candidate_ids(tmp_path):
    rows = [list(row) for row in DEFAULT_ROWS]
    rows[1][5] = "Alice summary"
    config = load_config(make_project(tmp_path, rows=rows))
    first = Pipeline(config, FakeClient()).run()
    assert len({result["id"] for result in first}) == 3

    second = FakeClient()
    ranking = Pipeline(config, second).run()
    assert second.calls == []
    assert len({result["id"] for result in ranking}) == 3
    assert {result["id"] for result in ranking} == {result["id"] for result in first}
    assert {result["candidate"]["name"] for result in ranking} == {"Alice", "Bob", "Cara"}


def test_cache_invalidates_when_an_eligibility_field_changes(tmp_path):
    config = _config(tmp_path)
    Pipeline(config, FakeClient()).run()

    rows = [list(row) for row in DEFAULT_ROWS]
    rows[1][4] = "withdrawn"
    write_csv(config["dataset"]["path"], rows)

    second = FakeClient()
    ranking = Pipeline(config, second).run()
    assert second.calls == []
    bob = next(result for result in ranking if result["candidate"]["name"] == "Bob")
    assert bob["decision"] == "Ineligible" and bob["selected"] is False


def test_duplicate_profiles_share_one_evaluation_within_a_run(tmp_path):
    rows = [list(row) for row in DEFAULT_ROWS]
    rows[0][5] = "Same summary"
    rows[1][5] = "Same summary"
    config = load_config(make_project(tmp_path, rows=rows))
    client = FakeClient()
    ranking = Pipeline(config, client, use_cache=False).run(max_concurrency=2)

    eligible = [result for result in ranking if result["eligible"]]
    assert {result["candidate"]["name"] for result in eligible} == {"Alice", "Bob"}
    assert len({result["id"] for result in eligible}) == 2
    assert all(result["status"] == "ok" for result in eligible)
    assert len(client.calls) == 2  # one candidate x two criteria


def test_failed_duplicate_profiles_are_not_reused_within_a_run(tmp_path):
    class BadClient:
        def __init__(self):
            self.calls = 0

        def complete(self, system, user):
            self.calls += 1
            return '{"rationale": "missing score"}'

    rows = [list(row) for row in DEFAULT_ROWS]
    rows[0][5] = "Same summary"
    rows[1][5] = "Same summary"
    config = load_config(make_project(tmp_path, rows=rows))
    client = BadClient()
    ranking = Pipeline(config, client, use_cache=False).run(max_concurrency=1)
    assert len([result for result in ranking if result["status"] == "error"]) == 2
    assert client.calls == 8  # both candidates x two criteria x two attempts


def test_failed_evaluations_are_errors_and_not_cached(tmp_path):
    config = _config(tmp_path)
    ranking = Pipeline(config, FakeClient(fail=True)).run()
    failed = [result for result in ranking if result["status"] == "error"]
    assert len(failed) == 2
    assert all(result["decision"] == "Error" for result in failed)
    assert all(result["final_score"] is None for result in failed)
    cached = [json.loads(path.read_text(encoding="utf-8")) for path in config["cache"]["dir"].glob("**/*.json")]
    assert all(result["status"] == "ok" for result in cached)  # only the ineligible candidate was cached

    retry = FakeClient()
    retried = Pipeline(config, retry).run()
    assert len(retry.calls) == 4
    assert [result["status"] for result in retried] == ["ok", "ok", "ok"]

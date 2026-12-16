import csv
import hashlib
import json

import pytest

from judgy import __version__
from judgy.config import PROMPT_TEMPLATE_VERSION, load_config
from judgy.errors import DatasetError
from judgy.pipeline import Pipeline
from judgy.reports import write_reports
from support import CONFIG, DEFAULT_ROWS, FakeClient, make_project


def _ranking(tmp_path):
    config = load_config(make_project(tmp_path))
    return config, Pipeline(config, FakeClient(), use_cache=False).run()


def test_reports_are_written(tmp_path):
    config, ranking = _ranking(tmp_path)
    output = write_reports(ranking, config)

    for name in ("ranking.csv", "selected.csv", "ranking.md", "summary.json"):
        assert (output / name).is_file()

    with (output / "selected.csv").open(encoding="utf-8-sig", newline="") as handle:
        selected = list(csv.DictReader(handle))
    assert [row["name"] for row in selected] == ["Bob", "Alice"]
    assert selected[0]["decision"] == "Selected"

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_candidates"] == 3
    assert summary["decisions"]["Selected"] == 2
    assert summary["groups"]["G1"] == {"total": 2, "eligible": 2, "selected": 2}
    assert summary["cutoff_score"] == 7.2
    assert summary["package_version"] == __version__
    assert summary["prompt_template_version"] == PROMPT_TEMPLATE_VERSION
    assert len(summary["config_hash"]) == 12
    assert summary["provider"] == "openai"
    assert summary["model"] == "fake-model"
    assert summary["temperature"] == 0.1
    assert summary["base_url"] is None
    assert summary["criteria"]["a"]["rubric_sha256"] == hashlib.sha256(
        b"Rubric A: judged on evidence."
    ).hexdigest()

    markdown = (output / "ranking.md").read_text(encoding="utf-8")
    assert "Bob" in markdown and "Cara" in markdown

    details = list((output / "candidates").glob("*.json"))
    assert len(details) == 3


def test_reports_escape_formulas_and_markdown(tmp_path):
    rows = [list(row) for row in DEFAULT_ROWS]
    rows[0][0] = "=HYPERLINK <script>x</script>"
    rows[0][5] = "=1+1"
    rows[1][0] = "[evil](http://evil)"
    config = load_config(make_project(tmp_path, rows=rows))
    output = write_reports(Pipeline(config, FakeClient(), use_cache=False).run(), config)

    with (output / "ranking.csv").open(encoding="utf-8-sig", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    alice_row = next(row for row in csv_rows if row["summary"] == "'=1+1")
    assert alice_row["name"].startswith("'=HYPERLINK")

    markdown = (output / "ranking.md").read_text(encoding="utf-8")
    assert "<script>" not in markdown
    assert "&lt;script&gt;" in markdown
    assert "](http://evil)" not in markdown
    assert "\\[evil\\]\\(http://evil\\)" in markdown


def test_empty_run_is_refused(tmp_path):
    config = load_config(make_project(tmp_path))
    with pytest.raises(DatasetError, match="empty run"):
        write_reports([], config)


def test_redaction_keeps_non_profile_fields_out_of_persisted_artifacts(tmp_path):
    config_text = CONFIG.replace(
        '[output]\ndir = "out"',
        '[output]\ndir = "out"\nredact_non_profile = true',
    )
    rows = [list(row) for row in DEFAULT_ROWS]
    rows[0][1] = "alice.secret@example.com"
    rows.append(["Alice", "alice.secret@example.com", "G1", "2026-01-01", "active", "Older summary", ""])
    config = load_config(make_project(tmp_path, rows=rows, config=config_text))
    ranking = Pipeline(config, FakeClient()).run()
    output = write_reports(ranking, config)

    cache_files = list((output / "cache").rglob("*.json"))
    assert cache_files
    for path in cache_files + list((output / "candidates").glob("*.json")):
        text = path.read_text(encoding="utf-8")
        assert "alice.secret@example.com" not in text
        assert "Older summary" not in text

    with (output / "ranking.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        csv_rows = list(reader)
    assert "email" not in reader.fieldnames
    assert "group" not in reader.fieldnames
    assert {"name", "summary"} <= set(reader.fieldnames)
    alice = next(row for row in csv_rows if row["name"] == "Alice")
    assert alice["summary"] == "Alice summary"
    assert "alice.secret@example.com" not in alice["duplicates_of"]
    assert "Alice" in (output / "ranking.md").read_text(encoding="utf-8")


def test_redaction_is_off_by_default(tmp_path):
    config = load_config(make_project(tmp_path))
    output = write_reports(Pipeline(config, FakeClient(), use_cache=False).run(), config)
    assert "email" in (output / "ranking.csv").read_text(encoding="utf-8").splitlines()[0]


def test_mapped_artifacts_column_is_not_overwritten_when_disabled(tmp_path):
    config_text = CONFIG.replace('summary = "Summary"', 'summary = "Summary"\nartifacts = "Artifacts"')
    rows = [list(row) for row in DEFAULT_ROWS]
    rows[1][6] = "project.txt"
    config = load_config(make_project(tmp_path, rows=rows, config=config_text))
    output = write_reports(Pipeline(config, FakeClient(), use_cache=False).run(), config)

    with (output / "ranking.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert "artifact_sources" not in reader.fieldnames
    bob = next(row for row in rows if row["name"] == "Bob")
    assert bob["artifacts"] == "project.txt"

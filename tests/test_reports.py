import csv
import json

import pytest

from judgy.config import load_config
from judgy.errors import DatasetError
from judgy.pipeline import Pipeline
from judgy.reports import write_reports
from support import FakeClient, make_project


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

    markdown = (output / "ranking.md").read_text(encoding="utf-8")
    assert "Bob" in markdown and "Cara" in markdown

    details = list((output / "candidates").glob("*.json"))
    assert len(details) == 3


def test_empty_run_is_refused(tmp_path):
    config = load_config(make_project(tmp_path))
    with pytest.raises(DatasetError, match="empty run"):
        write_reports([], config)

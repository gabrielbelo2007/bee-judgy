from pathlib import Path

import pytest

from judgy.config import config_hash, evaluation_version, load_config
from judgy.errors import ConfigError
from support import CONFIG, make_project


def test_example_config_is_valid():
    config = load_config(Path(__file__).resolve().parents[1] / "config.example.toml")
    assert [criterion["id"] for criterion in config["criteria"]] == ["c1", "c2", "c3"]
    assert abs(sum(criterion["weight"] for criterion in config["criteria"]) - 1.0) < 1e-9


def test_weights_must_sum_to_one(tmp_path):
    path = make_project(tmp_path, config=CONFIG.replace("weight = 0.6", "weight = 0.7"))
    with pytest.raises(ConfigError, match="sum to 1.0"):
        load_config(path)


def test_unknown_column_is_rejected(tmp_path):
    path = make_project(tmp_path, config=CONFIG.replace('dedupe_by = ["email"]', 'dedupe_by = ["missing"]'))
    with pytest.raises(ConfigError, match="unknown column"):
        load_config(path)


def test_version_changes_when_a_rubric_changes(tmp_path):
    path = make_project(tmp_path)
    before = evaluation_version(load_config(path))
    (tmp_path / "rubrics" / "a.md").write_text("Different rubric.", encoding="utf-8")
    assert evaluation_version(load_config(path)) != before


def test_version_changes_when_base_url_changes(tmp_path):
    path = make_project(tmp_path)
    before = evaluation_version(load_config(path))
    path.write_text(
        CONFIG.replace('model = "fake-model"', 'model = "fake-model"\nbase_url = "https://example.test/v1"'),
        encoding="utf-8",
    )
    assert evaluation_version(load_config(path)) != before


def test_config_hash_changes_when_a_rubric_changes(tmp_path):
    path = make_project(tmp_path)
    before = config_hash(load_config(path))
    (tmp_path / "rubrics" / "a.md").write_text("Different rubric.", encoding="utf-8")
    assert config_hash(load_config(path)) != before


def test_unknown_tiebreak_key_is_rejected(tmp_path):
    path = make_project(tmp_path, config=CONFIG.replace('tiebreak = ["-final_score", "a", "submitted"]', 'tiebreak = ["-final_score", "nope"]'))
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(path)

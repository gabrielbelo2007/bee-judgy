import importlib.util
import json
from pathlib import Path

from judgy.config import load_config

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = ROOT / "examples" / "desafio-em-grupo-ia"
CONFIG_PATH = EXAMPLE_DIR / "desafio-em-grupo-ia.toml"


def _load_run_mock():
    spec = importlib.util.spec_from_file_location("run_mock", EXAMPLE_DIR / "run_mock.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_desafio_em_grupo_config_has_ten_criteria_summing_to_one():
    config = load_config(CONFIG_PATH)

    assert len(config["criteria"]) == 10
    assert abs(sum(c["weight"] for c in config["criteria"]) - 1.0) < 1e-9
    assert config["decision"]["strategy"] == "top_k"
    assert config["decision"]["k"] == 3
    assert len(config["eligibility"]) == 5


def test_desafio_em_grupo_mock_pipeline_and_reports(tmp_path):
    run_mock_module = _load_run_mock()
    ranking, output, client = run_mock_module.run_mock(output_dir=tmp_path)

    assert len(ranking) == 6
    assert len(client.calls) == 40  # 4 eligible teams x 10 criteria; 2 blocked in triage

    assert [item["candidate"]["equipe"] for item in ranking] == [
        "Equipe Capivara",
        "Equipe Mangue",
        "Equipe Frevo",
        "Equipe Recife-AI",
        "Equipe PromptZero",
        "Equipe Atraso",
    ]
    assert [item["decision"] for item in ranking] == [
        "Aprovada",
        "Aprovada",
        "Aprovada",
        "Não aprovada",
        "Eliminada na triagem",
        "Eliminada na triagem",
    ]
    assert [item["selected"] for item in ranking] == [True, True, True, False, False, False]

    for filename in ("ranking.md", "ranking.csv", "selected.csv", "summary.json"):
        path = output / filename
        assert path.is_file()
        assert path.read_text(encoding="utf-8").strip()

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_candidates"] == 6
    assert summary["decisions"] == {"Aprovada": 3, "Não aprovada": 1, "Eliminada na triagem": 2}
    assert summary["cutoff_score"] == 7.15
    assert len(list((output / "candidates").glob("*.json"))) == 6

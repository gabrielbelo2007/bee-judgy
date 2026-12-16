"""Shared fixtures: a tiny, self-contained project on disk and a fake judge."""

import csv
import json
from pathlib import Path

FIELDS = ["Name", "Email", "Group", "Submitted", "Status", "Summary", "Artifacts"]
DEFAULT_ROWS = [
    ["Alice", "alice@example.com", "G1", "2026-01-02", "active", "Alice summary", ""],
    ["Bob", "bob@example.com", "G1", "2026-01-01", "active", "Bob summary", ""],
    ["Cara", "cara@example.com", "G2", "2026-01-03", "withdrawn", "Cara summary", ""],
]

CONFIG = """\
[dataset]
path = "candidates.csv"
id_fields = ["name"]
dedupe_by = ["email"]
submitted_at = "submitted"
group = "group"

[dataset.columns]
name = "Name"
email = "Email"
group = "Group"
submitted = "Submitted"
status = "Status"
summary = "Summary"

[[dataset.profile_fields]]
key = "summary"
label = "Summary"

[[criteria]]
id = "a"
description = "Criterion A"
weight = 0.6
rubric = "rubrics/a.md"

[[criteria]]
id = "b"
description = "Criterion B"
weight = 0.4
rubric = "rubrics/b.md"

[[eligibility]]
field = "status"
op = "eq"
value = "withdrawn"
action = "block"
reason = "Withdrawn"

[[eligibility]]
field = "status"
op = "eq"
value = "incomplete"
action = "penalty"
points = 0.5
reason = "Incomplete"

[llm]
provider = "openai"
model = "fake-model"

[decision]
strategy = "top_k"
k = 2
tiebreak = ["-final_score", "a", "submitted"]

[output]
dir = "out"
"""


def write_csv(path: Path, rows) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    return path


def make_project(tmp_path: Path, rows=None, config: str = CONFIG) -> Path:
    (tmp_path / "rubrics").mkdir(exist_ok=True)
    (tmp_path / "rubrics" / "a.md").write_text("Rubric A: judged on evidence.", encoding="utf-8")
    (tmp_path / "rubrics" / "b.md").write_text("Rubric B: judged on evidence.", encoding="utf-8")
    write_csv(tmp_path / "candidates.csv", DEFAULT_ROWS if rows is None else rows)
    path = tmp_path / "config.toml"
    path.write_text(config, encoding="utf-8")
    return path


class FakeClient:
    """Deterministic judge. Scores 8 for criterion A and 6 for criterion B."""

    def __init__(self, fail: bool = False):
        self.calls = []
        self.fail = fail

    def complete(self, system: str, user: str) -> str:
        self.calls.append(user)
        if self.fail:
            raise RuntimeError("provider exploded")
        score = 8.0 if 'Evaluate criterion "a"' in user else 6.0
        return json.dumps({"score": score, "rationale": "because", "evidence": ["e"], "red_flags": []})

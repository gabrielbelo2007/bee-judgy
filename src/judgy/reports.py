"""Write CSV, Markdown and JSON reports. Refuses to write an empty run."""

import csv
import html
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, brand
from .config import PROMPT_TEMPLATE_VERSION, config_hash
from .dataset import redact_candidate, visible_columns
from .errors import DatasetError


_MARKDOWN_RE = re.compile(r"([\\`*_{}\[\]()#+!|])")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _cell(value) -> str:
    text = html.escape(str(value or ""), quote=False)
    text = text.replace("\r", " ").replace("\n", " ")
    return _MARKDOWN_RE.sub(r"\\\1", text)


def _csv_value(value):
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def _score(result: dict, criterion_id: str):
    return (result.get("criteria_scores") or {}).get(criterion_id)


def _label(result: dict, config: dict) -> str:
    """Join the configured id fields into the human-readable name used in reports."""
    candidate = result.get("candidate") or {}
    fields = config["dataset"]["id_fields"]
    return " / ".join(str(candidate.get(field, "")) for field in fields if candidate.get(field))


def _rows(results: list[dict], config: dict) -> list[dict]:
    rows = []
    criteria = config["criteria"]
    for result in results:
        candidate = redact_candidate(result.get("candidate") or {}, config)
        row = {
            "rank": result.get("rank") or "",
            "decision": result["decision"],
            "final_score": "" if result.get("final_score") is None else result["final_score"],
            "id": result["id"],
        }
        for criterion in criteria:
            row[f"{criterion['id']}_score"] = _score(result, criterion["id"])
            evaluation = next(
                (item for item in result.get("evaluations", []) if item["criterion_id"] == criterion["id"]), {}
            )
            row[f"{criterion['id']}_rationale"] = evaluation.get("rationale", "")
        for key in visible_columns(config):
            row[key] = candidate.get(key, "")
        row["blocking_reasons"] = "; ".join(result.get("blocking_reasons", []))
        row["penalties"] = "; ".join(f"{item['reason']} (-{item['points']:.2f})" for item in result.get("penalties", []))
        row["error"] = "; ".join(
            f"{item['criterion_id']}: {item.get('message', '')}"
            for item in result.get("evaluations", [])
            if item.get("status") != "ok"
        )
        if config["artifacts"]["enabled"]:
            artifacts = result.get("artifacts", [])
            row["artifact_sources"] = "; ".join(record.get("source", "") for record in artifacts)
            row["artifact_errors"] = "; ".join(
                f"{record.get('source', '')}: {record['error']}" for record in artifacts if record.get("error")
            )
        row["duplicates_of"] = json.dumps(candidate.get("duplicates_of", []), ensure_ascii=False)
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {key: _csv_value(value) for key, value in row.items()} for row in rows
        )


def group_coverage(results: list[dict], group_field: str | None) -> dict:
    """Per-group totals, useful to spot split teams or lopsided quotas."""
    if not group_field:
        return {}
    groups = defaultdict(lambda: {"total": 0, "eligible": 0, "selected": 0})
    for result in results:
        group = str((result.get("candidate") or {}).get(group_field, "")) or "(none)"
        groups[group]["total"] += 1
        if result.get("status") == "ok" and result.get("eligible"):
            groups[group]["eligible"] += 1
        if result.get("selected"):
            groups[group]["selected"] += 1
    return dict(sorted(groups.items()))


def _write_markdown(path: Path, results: list[dict], config: dict, counts: dict, group_field: str | None) -> None:
    criteria = config["criteria"]
    lines = [f"# {brand.BEE} {brand.NAME}: selection ranking\n\n"]
    weights = ", ".join(f"{criterion['id']}: {criterion['description']} ({criterion['weight']:.0%})" for criterion in criteria)
    lines.append(f"**Criteria:** {weights}\n\n")
    lines.append(" | ".join(f"**{label}:** {count}" for label, count in counts.items()) + "\n\n")

    header = ["#", "Candidate", "Score"] + [c["id"] for c in criteria] + ["Decision", "Notes"]
    if group_field:
        header.insert(2, group_field)
    lines.append("| " + " | ".join(header) + " |\n")
    lines.append("|" + "---|" * len(header) + "\n")
    for result in results:
        scores = " | ".join("-" if _score(result, c["id"]) is None else f"{_score(result, c['id']):.1f}" for c in criteria)
        notes = result.get("blocking_reasons", []) + [item["reason"] for item in result.get("penalties", [])]
        notes += [item.get("message", "") for item in result.get("evaluations", []) if item.get("status") != "ok"]
        notes += [
            f"artifact {record.get('source', '')}: {record['error']}"
            for record in result.get("artifacts", [])
            if record.get("error")
        ]
        cells = [str(result.get("rank") or "-"), _cell(_label(result, config)), f"{result['final_score']:.2f}"
                 if result.get("final_score") is not None else "-"]
        if group_field:
            cells.append(_cell((result.get("candidate") or {}).get(group_field)))
        cells += [scores, result["decision"], _cell("; ".join(note for note in notes if note))]
        lines.append("| " + " | ".join(cells) + " |\n")

    coverage = group_coverage(results, group_field)
    partial = {name: stats for name, stats in coverage.items() if 0 < stats["selected"] < stats["eligible"]}
    if partial:
        lines.append("\n## Partially selected groups\n\n")
        lines.extend(
            f"- **{_cell(name)}**: {stats['selected']}/{stats['eligible']} eligible selected\n"
            for name, stats in partial.items()
        )

    path.write_text("".join(lines), encoding="utf-8")


def write_reports(results: list[dict], config: dict, output_dir=None) -> Path:
    """Write ranking.csv, selected.csv, ranking.md, summary.json and per-candidate JSON."""
    if not results:
        raise DatasetError("Refusing to write reports for an empty run")

    output = Path(output_dir or config["output"]["dir"])
    output.mkdir(parents=True, exist_ok=True)
    criteria = config["criteria"]
    rows = _rows(results, config)
    fieldnames = list(rows[0].keys())

    _write_csv(output / "ranking.csv", rows, fieldnames)
    selected = [row for row, result in zip(rows, results) if result.get("selected")]
    _write_csv(output / "selected.csv", selected, fieldnames)

    counts = dict(Counter(result["decision"] for result in results))
    group_field = config["decision"].get("group_by") or config["dataset"]["group"]
    _write_markdown(output / "ranking.md", results, config, counts, group_field)

    scores = [result["final_score"] for result in results if result.get("selected") and result.get("final_score") is not None]
    summary = {
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "config_hash": config_hash(config),
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "model": config["llm"]["model"],
        "provider": config["llm"]["provider"],
        "temperature": config["llm"]["temperature"],
        "base_url": config["llm"]["base_url"],
        "version": results[0].get("version"),
        "total_candidates": len(results),
        "decisions": counts,
        "cutoff_score": min(scores) if scores else None,
        "criteria": {
            criterion["id"]: {
                "description": criterion["description"],
                "weight": criterion["weight"],
                "rubric_sha256": criterion["rubric_sha256"],
            }
            for criterion in criteria
        },
        "groups": group_coverage(results, group_field),
    }
    if config["artifacts"]["enabled"]:
        records = [record for result in results for record in result.get("artifacts", [])]
        summary["artifacts"] = {
            "total": len(records),
            "extracted": sum(1 for record in records if record.get("ontology")),
            "errors": sum(1 for record in records if record.get("error")),
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    details = output / "candidates"
    details.mkdir(exist_ok=True)
    for result in results:
        detail = result
        if config["output"].get("redact_non_profile"):
            detail = {
                **result,
                "candidate": redact_candidate(result.get("candidate") or {}, config),
            }
        (details / f"{result['id']}.json").write_text(json.dumps(detail, indent=2, ensure_ascii=False), encoding="utf-8")
    return output

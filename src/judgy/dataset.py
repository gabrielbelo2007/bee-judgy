"""Load a CSV into candidate dicts: id, dedupe, profile text."""

import csv
from pathlib import Path

from .errors import DatasetError
from .text import escape_html, normalize, short_hash


def _read_rows(path: Path, columns: dict) -> list[dict]:
    if not path.is_file():
        raise DatasetError(f"Dataset not found: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise DatasetError(f"Dataset has no header: {path}")
            missing = [header for header in columns.values() if header not in reader.fieldnames]
            if missing:
                raise DatasetError(f"Dataset is missing columns: {', '.join(missing)}")
            return list(reader)
    except UnicodeDecodeError as exc:
        raise DatasetError(f"Dataset is not UTF-8: {path}") from exc
    except csv.Error as exc:
        raise DatasetError(f"Dataset is not valid CSV: {path} ({exc})") from exc


def candidate_id(candidate: dict, id_fields: list[str]) -> str:
    key = "\x1f".join(normalize(str(candidate.get(field, ""))) for field in id_fields)
    return short_hash(key)


def _dedupe_key(candidate: dict, dedupe_by: list[str]) -> list[str]:
    return [normalize(str(candidate.get(field, ""))) for field in dedupe_by if candidate.get(field)]


def load_candidates(path, dataset: dict) -> list[dict]:
    """Read mapped columns, drop blank rows and duplicate submissions.

    Duplicates are rows sharing any dedupe key; the most recent one is kept
    (by `submitted_at`, input order otherwise).
    """
    path = Path(path)
    columns = dataset["columns"]
    rows = _read_rows(path, columns)

    candidates = []
    for row in rows:
        candidate = {key: (row.get(header) or "").strip() for key, header in columns.items()}
        if not any(candidate.get(field) for field in dataset["id_fields"]):
            continue
        candidate["id"] = candidate_id(candidate, dataset["id_fields"])
        candidate["duplicates_of"] = []
        candidates.append(candidate)

    if not candidates:
        raise DatasetError(f"Dataset has no usable rows: {path}")

    dedupe_by = dataset["dedupe_by"]
    submitted_at = dataset["submitted_at"]
    if submitted_at:
        candidates.sort(key=lambda c: c.get(submitted_at, ""), reverse=True)

    kept, index = [], {}
    for candidate in candidates:
        keys = _dedupe_key(candidate, dedupe_by)
        match = next((index[key] for key in keys if key in index), None)
        if match is not None:
            match["duplicates_of"].append({field: candidate.get(field, "") for field in dedupe_by})
            continue
        kept.append(candidate)
        for key in keys:
            index[key] = candidate

    if submitted_at:
        kept.sort(key=lambda c: c.get(submitted_at, ""))
    return kept


def format_profile(candidate: dict, profile_fields: list[dict]) -> str:
    """Render the fields the judge is allowed to see, with prompt-safe escaping."""
    lines = []
    for field in profile_fields:
        value = candidate.get(field["key"]) or "(not provided)"
        lines.append(f"- {field['label']}: {escape_html(str(value))}")
    return "\n".join(lines)


def candidate_label(candidate: dict, id_fields: list[str]) -> str:
    """Join the configured id fields into the human-readable report/CLI label."""
    return " / ".join(str(candidate.get(field, "")) for field in id_fields if candidate.get(field))


def visible_fields(config: dict) -> set[str]:
    """Fields allowed in persisted candidate data: report labels and profile fields."""
    return set(config["dataset"]["id_fields"]) | {
        field["key"] for field in config["dataset"]["profile_fields"]
    }


def visible_columns(config: dict) -> dict:
    """Mapped CSV columns that may be persisted for reports."""
    columns = config["dataset"]["columns"]
    if not config["output"].get("redact_non_profile"):
        return columns
    allowed = visible_fields(config)
    return {key: header for key, header in columns.items() if key in allowed}


def redact_candidate(candidate: dict, config: dict) -> dict:
    """Drop non-profile columns from a candidate before persisting it."""
    if not config["output"].get("redact_non_profile"):
        return candidate
    allowed = visible_fields(config)
    redacted = {key: value for key, value in candidate.items() if key in allowed or key == "id"}
    redacted["duplicates_of"] = [
        {key: value for key, value in entry.items() if key in allowed}
        for entry in candidate.get("duplicates_of", [])
        if any(key in allowed for key in entry)
    ]
    return redacted


def persisted_result(result: dict, config: dict) -> dict:
    """Result shape written to cache/per-candidate JSON, with optional redaction."""
    if not config["output"].get("redact_non_profile"):
        return result
    return {**result, "candidate": redact_candidate(result.get("candidate") or {}, config)}

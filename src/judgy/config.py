"""Load and validate the TOML configuration."""

import hashlib
import json
import re
import tomllib
from pathlib import Path

from .errors import ConfigError
from .text import short_hash

DEFAULT_FAIRNESS = [
    "Judge only the written evidence; do not assume what a link contains.",
    "Do not reward or penalize institutional prestige, gender, region, age, or a non-tech background.",
    "Specificity beats volume and jargon; do not reward long answers for being long.",
    "Do not penalize grammar mistakes, informal tone, or short precise answers.",
    "When the evidence sits between two rubric bands, choose the lower one.",
]

PROVIDERS = {"gemini", "openai", "openai_compatible"}
OPS = {"lt", "lte", "gt", "gte", "eq", "contains", "in"}
STRATEGIES = {"top_k", "threshold", "quota", "custom"}
PROMPT_TEMPLATE_VERSION = 2  # bump when prompt text in pipeline.py changes

DEFAULT_LABELS = {
    "selected": "Selected",
    "not_selected": "Not selected",
    "ineligible": "Ineligible",
    "error": "Error",
}


def _require(condition, message):
    if not condition:
        raise ConfigError(message)


def _table(data, key, where):
    value = data.get(key)
    _require(isinstance(value, dict), f"{where}.{key} must be a table")
    return value


def _list(data, key, where, default=None):
    value = data.get(key, default)
    _require(isinstance(value, list), f"{where}.{key} must be a list")
    return value


def _string(data, key, where, default=None):
    value = data.get(key, default)
    _require(isinstance(value, str) and value.strip(), f"{where}.{key} must be a non-empty string")
    return value.strip()


def _integer(data, key, where, default=None, minimum=None):
    value = data.get(key, default)
    _require(isinstance(value, int) and not isinstance(value, bool), f"{where}.{key} must be an integer")
    if minimum is not None:
        _require(value >= minimum, f"{where}.{key} must be >= {minimum}")
    return value


def _number(data, key, where, default=None, low=None, high=None):
    value = data.get(key, default)
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{where}.{key} must be a number")
    value = float(value)
    if low is not None:
        _require(value >= low, f"{where}.{key} must be >= {low}")
    if high is not None:
        _require(value <= high, f"{where}.{key} must be <= {high}")
    return value


def _path(base: Path, raw, where: str) -> Path:
    _require(isinstance(raw, str) and raw.strip(), f"{where} must be a path string")
    path = Path(raw)
    return (path if path.is_absolute() else base / path).resolve()


def load_config(path) -> dict:
    """Read a TOML file, apply defaults and validate every section."""
    config_path = Path(path).resolve()
    _require(config_path.is_file(), f"Config file not found: {config_path}")
    try:
        data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {config_path}: {exc}") from exc
    base = config_path.parent

    dataset = _table(data, "dataset", "config")
    columns = dataset.get("columns")
    _require(isinstance(columns, dict) and columns, "dataset.columns must be a non-empty table")
    for key, header in columns.items():
        _require(isinstance(key, str) and key, "dataset.columns keys must be non-empty strings")
        _require(isinstance(header, str) and header, f"dataset.columns.{key} must be a column header")

    id_fields = _list(dataset, "id_fields", "dataset")
    _require(id_fields, "dataset.id_fields must list at least one column")
    for field in id_fields:
        _require(field in columns, f"dataset.id_fields: unknown column {field!r}")

    dedupe_by = _list(dataset, "dedupe_by", "dataset", default=id_fields)
    for field in dedupe_by:
        _require(field in columns, f"dataset.dedupe_by: unknown column {field!r}")

    submitted_at = dataset.get("submitted_at")
    if submitted_at is not None:
        _require(isinstance(submitted_at, str) and submitted_at in columns, "dataset.submitted_at must be a mapped column")
    group = dataset.get("group")
    if group is not None:
        _require(isinstance(group, str) and group in columns, "dataset.group must be a mapped column")

    profile_fields = _list(dataset, "profile_fields", "dataset")
    _require(profile_fields, "dataset.profile_fields must list at least one field")
    parsed_profile = []
    for item in profile_fields:
        _require(isinstance(item, dict), "dataset.profile_fields entries must be tables with key/label")
        key = _string(item, "key", "dataset.profile_fields")
        _require(key in columns, f"dataset.profile_fields: unknown column {key!r}")
        label = item.get("label", key)
        _require(isinstance(label, str) and label, f"dataset.profile_fields.{key}.label must be a string")
        parsed_profile.append({"key": key, "label": label})

    dataset_path = _path(base, dataset.get("path"), "dataset.path")
    _require(dataset_path.is_file(), f"Dataset not found: {dataset_path}")

    criteria_data = _list(data, "criteria", "config")
    _require(criteria_data, "At least one criterion is required")
    criteria = []
    seen = set()
    total_weight = 0.0
    for index, item in enumerate(criteria_data):
        where = f"criteria[{index}]"
        _require(isinstance(item, dict), f"{where} must be a table")
        criterion_id = _string(item, "id", where)
        _require(bool(re.fullmatch(r"[a-z0-9_]+", criterion_id)), f"{where}.id must match [a-z0-9_]+")
        _require(criterion_id not in seen, f"Duplicate criterion id: {criterion_id}")
        seen.add(criterion_id)
        weight = _number(item, "weight", where, low=0.0)
        total_weight += weight
        rubric_path = _path(base, item.get("rubric"), f"{where}.rubric")
        _require(rubric_path.is_file(), f"Rubric not found: {rubric_path}")
        description = item.get("description", criterion_id)
        _require(isinstance(description, str) and description, f"{where}.description must be a string")
        rubric_text = rubric_path.read_text(encoding="utf-8")
        criteria.append({
            "id": criterion_id,
            "weight": weight,
            "rubric": rubric_path,
            "rubric_text": rubric_text,
            "rubric_sha256": hashlib.sha256(rubric_text.encode("utf-8")).hexdigest(),
            "description": description,
        })
    _require(abs(total_weight - 1.0) < 1e-6, f"Criterion weights must sum to 1.0 (got {total_weight:.4f})")

    eligibility = []
    for index, item in enumerate(_list(data, "eligibility", "config", default=[])):
        where = f"eligibility[{index}]"
        _require(isinstance(item, dict), f"{where} must be a table")
        field = _string(item, "field", where)
        _require(field in columns, f"{where}.field: unknown column {field!r}")
        op = _string(item, "op", where)
        _require(op in OPS, f"{where}.op must be one of {sorted(OPS)}")
        _require("value" in item, f"{where}.value is required")
        value = item["value"]
        if op == "in":
            _require(isinstance(value, list) and value, f"{where}.value must be a non-empty list for 'in'")
        elif op in {"lt", "lte", "gt", "gte"}:
            _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{where}.value must be a number")
        else:
            _require(isinstance(value, str) and value, f"{where}.value must be a non-empty string")
        action = _string(item, "action", where)
        _require(action in {"block", "penalty"}, f"{where}.action must be 'block' or 'penalty'")
        reason = item.get("reason", f"{field} {op} {value}")
        _require(isinstance(reason, str) and reason, f"{where}.reason must be a string")
        points = _number(item, "points", where, default=0.0, low=0.01) if action == "penalty" else 0.0
        eligibility.append({"field": field, "op": op, "value": value, "action": action, "reason": reason, "points": points})

    llm = _table(data, "llm", "config")
    provider = _string(llm, "provider", "llm")
    _require(provider in PROVIDERS, f"llm.provider must be one of {sorted(PROVIDERS)}")
    model = _string(llm, "model", "llm")
    temperature = _number(llm, "temperature", "llm", default=0.1, low=0.0, high=2.0)
    max_concurrency = _integer(llm, "max_concurrency", "llm", default=4, minimum=1)
    max_retries = _integer(llm, "max_retries", "llm", default=6, minimum=0)
    validate = llm.get("validate", True)
    _require(isinstance(validate, bool), "llm.validate must be true or false")
    base_url = llm.get("base_url")
    if provider == "openai_compatible":
        _require(isinstance(base_url, str) and base_url, "llm.base_url is required for openai_compatible")
    api_key_env = llm.get("api_key_env", "GOOGLE_API_KEY" if provider == "gemini" else "OPENAI_API_KEY")
    _require(isinstance(api_key_env, str) and api_key_env, "llm.api_key_env must be a string")

    prompt_data = data.get("prompt", {})
    _require(isinstance(prompt_data, dict), "prompt must be a table")
    role = prompt_data.get("role", "You are an evaluator for a selection process.")
    _require(isinstance(role, str) and role, "prompt.role must be a string")
    language = prompt_data.get("language", "English")
    _require(isinstance(language, str) and language, "prompt.language must be a string")
    fairness = prompt_data.get("fairness", DEFAULT_FAIRNESS)
    _require(isinstance(fairness, list) and fairness and all(isinstance(x, str) and x for x in fairness),
             "prompt.fairness must be a non-empty list of strings")

    decision = _table(data, "decision", "config")
    strategy = _string(decision, "strategy", "decision")
    _require(strategy in STRATEGIES, f"decision.strategy must be one of {sorted(STRATEGIES)}")
    tiebreak = _list(decision, "tiebreak", "decision", default=["-final_score"])
    _require(tiebreak, "decision.tiebreak must not be empty")
    known_keys = {"final_score", *seen, *columns}
    for spec in tiebreak:
        _require(isinstance(spec, str) and spec, "decision.tiebreak entries must be strings")
        key = spec[1:] if spec.startswith("-") else spec
        _require(key in known_keys, f"decision.tiebreak: unknown key {key!r}")
    _require(any(spec.lstrip("-") == "final_score" for spec in tiebreak),
             "decision.tiebreak must include final_score")

    decision_cfg = {"strategy": strategy, "tiebreak": tiebreak}
    if strategy == "top_k":
        decision_cfg["k"] = _integer(decision, "k", "decision", minimum=0)
    elif strategy == "threshold":
        decision_cfg["min_score"] = _number(decision, "min_score", "decision", low=0.0, high=10.0)
    elif strategy == "quota":
        group_by = _string(decision, "group_by", "decision")
        _require(group_by in columns, "decision.group_by must be a mapped column")
        decision_cfg["group_by"] = group_by
        decision_cfg["max_per_group"] = _integer(decision, "max_per_group", "decision", minimum=1)
        if "k" in decision:
            decision_cfg["k"] = _integer(decision, "k", "decision", minimum=0)
    else:
        custom = _table(decision, "custom", "decision")
        entrypoint = _string(custom, "entrypoint", "decision.custom")
        _require(bool(re.fullmatch(r"[\w.]+:[\w.]+", entrypoint)), "decision.custom.entrypoint must look like 'module:function'")
        options = custom.get("options", {})
        _require(isinstance(options, dict), "decision.custom.options must be a table")
        decision_cfg["custom"] = {"entrypoint": entrypoint, "options": options}

    output_data = data.get("output", {})
    _require(isinstance(output_data, dict), "output must be a table")
    output_dir = _path(base, output_data.get("dir", "results"), "output.dir")
    redact_non_profile = output_data.get("redact_non_profile", False)
    _require(isinstance(redact_non_profile, bool), "output.redact_non_profile must be true or false")
    labels = dict(DEFAULT_LABELS)
    if "labels" in output_data:
        _require(isinstance(output_data["labels"], dict), "output.labels must be a table")
        for key, value in output_data["labels"].items():
            _require(key in labels, f"output.labels: unknown label {key!r}")
            _require(isinstance(value, str) and value, f"output.labels.{key} must be a string")
            labels[key] = value

    cache = data.get("cache", {})
    _require(isinstance(cache, dict), "cache must be a table")
    cache_enabled = cache.get("enabled", True)
    _require(isinstance(cache_enabled, bool), "cache.enabled must be true or false")
    cache_dir = _path(base, cache["dir"], "cache.dir") if "dir" in cache else output_dir / "cache"

    artifacts = data.get("artifacts", {})
    _require(isinstance(artifacts, dict), "artifacts must be a table")
    artifacts_enabled = artifacts.get("enabled", False)
    _require(isinstance(artifacts_enabled, bool), "artifacts.enabled must be true or false")
    artifacts_field = artifacts.get("field")
    if artifacts_field is not None:
        _require(isinstance(artifacts_field, str) and artifacts_field in columns,
                 "artifacts.field must be a mapped column")
    if artifacts_enabled:
        _require(artifacts_field is not None, "artifacts.field is required when artifacts are enabled")
    artifacts_command = artifacts.get("command", "ontology-anything")
    _require(isinstance(artifacts_command, str) and artifacts_command.strip(),
             "artifacts.command must be a non-empty string")
    artifacts_dir = _path(base, artifacts.get("dir", "artifacts"), "artifacts.dir")
    artifacts_offline = artifacts.get("offline", True)
    _require(isinstance(artifacts_offline, bool), "artifacts.offline must be true or false")
    artifacts_timeout = _integer(artifacts, "timeout", "artifacts", default=120, minimum=1)
    artifacts_max_bytes = _integer(artifacts, "max_bytes", "artifacts", default=20_000_000, minimum=1)
    artifacts_max_files = _integer(artifacts, "max_files", "artifacts", default=2, minimum=1)

    return {
        "config_path": config_path,
        "base_dir": base,
        "dataset": {
            "path": dataset_path,
            "id_fields": id_fields,
            "dedupe_by": dedupe_by,
            "submitted_at": submitted_at,
            "group": group,
            "columns": columns,
            "profile_fields": parsed_profile,
        },
        "criteria": criteria,
        "eligibility": eligibility,
        "llm": {
            "provider": provider,
            "model": model,
            "temperature": temperature,
            "max_concurrency": max_concurrency,
            "max_retries": max_retries,
            "validate": validate,
            "base_url": base_url,
            "api_key_env": api_key_env,
        },
        "prompt": {"role": role, "language": language, "fairness": fairness},
        "decision": decision_cfg,
        "output": {"dir": output_dir, "labels": labels, "redact_non_profile": redact_non_profile},
        "cache": {"enabled": cache_enabled, "dir": cache_dir},
        "artifacts": {
            "enabled": artifacts_enabled,
            "field": artifacts_field,
            "dir": artifacts_dir,
            "command": artifacts_command.strip(),
            "offline": artifacts_offline,
            "timeout": artifacts_timeout,
            "max_bytes": artifacts_max_bytes,
            "max_files": artifacts_max_files,
        },
    }


def config_hash(config: dict) -> str:
    """Stable digest of the non-secret configuration that defines a run."""
    payload = {
        "dataset": {
            key: config["dataset"][key]
            for key in ("id_fields", "dedupe_by", "submitted_at", "group", "columns", "profile_fields")
        },
        "criteria": [
            {key: criterion[key] for key in ("id", "weight", "description", "rubric_sha256")}
            for criterion in config["criteria"]
        ],
        "eligibility": config["eligibility"],
        "llm": {
            key: config["llm"][key]
            for key in (
                "provider", "model", "temperature", "max_concurrency",
                "max_retries", "validate", "base_url", "api_key_env",
            )
        },
        "prompt": config["prompt"],
        "decision": config["decision"],
        "output": {
            "labels": config["output"]["labels"],
            "redact_non_profile": config["output"].get("redact_non_profile", False),
        },
        "cache": {"enabled": config["cache"]["enabled"]},
        "artifacts": {
            key: config["artifacts"][key]
            for key in ("enabled", "field", "command", "offline", "timeout", "max_bytes", "max_files")
        },
    }
    return short_hash(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def evaluation_version(config: dict) -> str:
    """Fingerprint of everything that changes a score, so the cache can invalidate itself."""
    payload = {
        "schema": 3,
        "prompt_template": PROMPT_TEMPLATE_VERSION,
        "llm": {key: config["llm"][key] for key in ("provider", "model", "temperature", "base_url")},
        "criteria": [
            {"id": c["id"], "weight": c["weight"], "description": c["description"], "rubric": c["rubric_text"]}
            for c in config["criteria"]
        ],
        "prompt": config["prompt"],
        "profile_fields": config["dataset"]["profile_fields"],
        "eligibility": config["eligibility"],
    }
    return short_hash(json.dumps(payload, sort_keys=True, ensure_ascii=False))

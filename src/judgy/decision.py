"""Decision strategies: turn scored candidates into a ranked, labelled list."""

import importlib
import sys
from pathlib import Path

from .errors import DecisionError
from .text import normalize


def _sort_value(result: dict, key: str):
    if key == "final_score":
        return result.get("final_score") or 0.0
    scores = result.get("criteria_scores") or {}
    if key in scores:
        return scores[key] or 0.0
    value = (result.get("candidate") or {}).get(key)
    return normalize(str(value)) if value is not None else ""


def rank(results: list[dict], tiebreak: list[str]) -> list[dict]:
    """Stable multi-key sort; a leading '-' sorts that key descending."""
    ordered = [result for result in results if result.get("status") == "ok" and result.get("eligible")]
    specs = []
    for spec in reversed(tiebreak):
        descending = spec.startswith("-")
        specs.append((spec[1:] if descending else spec, descending))
    decorated = [
        (result, {key: _sort_value(result, key) for key, _ in specs})
        for result in ordered
    ]
    for key, descending in specs:
        decorated.sort(key=lambda pair, k=key: pair[1][k], reverse=descending)
    return [pair[0] for pair in decorated]


def _load_hook(entrypoint: str, base_dir=None):
    module_name, _, attribute = entrypoint.partition(":")
    search_dir = str(Path(base_dir).resolve()) if base_dir is not None else None
    added = search_dir is not None and search_dir not in sys.path
    if added:
        sys.path.insert(0, search_dir)
        importlib.invalidate_caches()
    try:
        try:
            target = importlib.import_module(module_name)
            for part in attribute.split("."):
                target = getattr(target, part)
        except (ImportError, AttributeError) as exc:
            raise DecisionError(f"Cannot load decision hook {entrypoint!r}: {exc}") from exc
    finally:
        if added:
            try:
                sys.path.remove(search_dir)
            except ValueError:
                pass
    if not callable(target):
        raise DecisionError(f"Decision hook {entrypoint!r} is not callable")
    return target


def _choose(strategy: dict, ranked: list[dict], base_dir=None) -> list[str]:
    """Return the ids to select, in rank order."""
    kind = strategy["strategy"]
    if kind == "top_k":
        return [result["id"] for result in ranked[: strategy["k"]]]
    if kind == "threshold":
        return [result["id"] for result in ranked if result["final_score"] >= strategy["min_score"]]
    if kind == "quota":
        selected, per_group = [], {}
        limit = strategy.get("k")
        for result in ranked:
            if limit is not None and len(selected) >= limit:
                break
            group = str((result.get("candidate") or {}).get(strategy["group_by"], ""))
            if per_group.get(group, 0) >= strategy["max_per_group"]:
                continue
            per_group[group] = per_group.get(group, 0) + 1
            selected.append(result["id"])
        return selected
    if kind == "custom":
        hook = _load_hook(strategy["custom"]["entrypoint"], base_dir)
        try:
            chosen = hook([dict(result) for result in ranked], dict(strategy["custom"]["options"]))
        except Exception as exc:
            raise DecisionError(f"Decision hook failed: {exc}") from exc
        if not isinstance(chosen, (list, tuple)) or not all(isinstance(item, str) for item in chosen):
            raise DecisionError("Decision hook must return a list of candidate ids")
        if len(set(chosen)) != len(chosen):
            raise DecisionError("Decision hook returned duplicate ids")
        known = {result["id"] for result in ranked}
        unknown = [item for item in chosen if item not in known]
        if unknown:
            raise DecisionError(f"Decision hook returned unknown or ineligible ids: {unknown}")
        return list(chosen)
    raise DecisionError(f"Unknown decision strategy: {kind}")


def decide(results: list[dict], strategy: dict, labels: dict, base_dir=None) -> list[dict]:
    """Attach `rank` and `decision` to every result, selected ones first."""
    ranked = rank(results, strategy["tiebreak"])
    chosen = _choose(strategy, ranked, base_dir)
    chosen_set = set(chosen)
    # A custom hook may choose its own order; selected ids lead the ranking.
    by_id = {result["id"]: result for result in ranked}
    ordered_ranked = [by_id[candidate_id] for candidate_id in chosen]
    ordered_ranked += [result for result in ranked if result["id"] not in chosen_set]

    ordered = []
    for position, result in enumerate(ordered_ranked, 1):
        item = dict(result)
        item["rank"] = position
        item["selected"] = result["id"] in chosen_set
        item["decision"] = labels["selected"] if item["selected"] else labels["not_selected"]
        ordered.append(item)

    rest = []
    for result in results:
        if result.get("status") == "ok" and result.get("eligible"):
            continue
        item = dict(result)
        item["rank"] = None
        item["selected"] = False
        item["decision"] = labels["error"] if item.get("status") != "ok" else labels["ineligible"]
        rest.append(item)

    rest.sort(key=lambda result: result["id"])
    return ordered + rest

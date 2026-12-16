"""Candidate artifacts: download or copy files, extract ontologies, render prompt evidence.

The extractor is the external `ontology-anything` CLI
(https://github.com/gogoymh/ontology-anything), called as a subprocess. Blobs are
content-addressed under `artifacts.dir/blobs`; metadata and ontology JSON live in
`artifacts.dir/artifacts.sqlite3`. Failures are recorded per artifact and never
abort the run.
"""

import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from .artifact_store import CHUNK_SIZE, SUFFIX_RE, ArtifactStore, sha256_file
from .errors import ArtifactError
from .locks import KeyedLocks
from .text import escape_html, short_hash

MAX_ENTITIES = 15
MAX_RELATIONS = 20
MAX_PROPERTIES = 3


def _clean(value, limit: int = 80) -> str:
    text = re.sub(r"\s+", " ", str("" if value is None else value)).strip()
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return escape_html(text)


def _split_url(url: str):
    try:
        return urllib.parse.urlsplit(url)
    except ValueError as exc:
        raise ArtifactError(f"Invalid artifact URL: {exc}") from exc


def _check_url(url: str) -> None:
    """Allow only http(s) URLs that resolve exclusively to public addresses."""
    parts = _split_url(url)
    if parts.scheme not in ("http", "https"):
        raise ArtifactError(f"Unsupported artifact URL scheme: {parts.scheme or '(none)'}")
    host = parts.hostname
    if not host:
        raise ArtifactError("Artifact URL has no host")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError as exc:
        raise ArtifactError(f"Invalid artifact URL port: {exc}") from exc
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ArtifactError(f"Cannot resolve {host}: {exc}") from exc
    for info in addresses:
        raw_ip = str(info[4][0]).split("%", 1)[0]
        try:
            address = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise ArtifactError(f"Invalid address for {host}: {raw_ip}") from exc
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
        if not address.is_global:
            raise ArtifactError(f"Artifact URL resolves to a non-public address: {host}")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, check):
        self._check = check

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        self._check(target)
        return super().redirect_request(req, fp, code, msg, headers, target)


def _download(url: str, destination: Path, timeout: int, max_bytes: int) -> None:
    _check_url(url)
    opener = urllib.request.build_opener(_SafeRedirectHandler(_check_url))
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "bee-judgy/0.1"})
    except ValueError as exc:
        raise ArtifactError(f"Invalid artifact URL: {exc}") from exc
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        handle = destination.open("wb")
    except OSError as exc:
        raise ArtifactError(f"Download failed: {exc}") from exc
    total = 0
    try:
        with handle:
            with opener.open(request, timeout=timeout) as response:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ArtifactError(f"Artifact exceeds max_bytes ({max_bytes})")
                    handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
    except ArtifactError:
        destination.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        destination.unlink(missing_ok=True)
        raise ArtifactError(f"Download failed: {exc}") from exc


def _safe_suffix(raw: str) -> str:
    return raw if SUFFIX_RE.fullmatch(raw) else ".bin"


def summarize_ontology(ontology: dict, source: str) -> str:
    """Render a bounded, escaped text view of a property_graph ontology."""
    entities = ontology.get("entities") if isinstance(ontology.get("entities"), list) else []
    relations = ontology.get("relations") if isinstance(ontology.get("relations"), list) else []

    by_id, rows = {}, []
    for entity in entities:
        if not isinstance(entity, dict):
            continue
        props = entity.get("properties") if isinstance(entity.get("properties"), dict) else {}
        name = str(props.get("name") or props.get("title") or entity.get("id") or "(unnamed)")
        entity_type = str(entity.get("type") or "Thing")
        by_id[str(entity.get("id", ""))] = (name, entity_type)
        rows.append((name, entity_type, props))

    lines = [f"Artifact: {_clean(source, 200)}"]
    if rows:
        counts = Counter(entity_type for _, entity_type, _ in rows)
        lines.append(
            "Entity types: " + ", ".join(f"{_clean(kind, 40)} ({count})" for kind, count in sorted(counts.items()))
        )
        for name, entity_type, props in rows[:MAX_ENTITIES]:
            extras = []
            for key, value in props.items():
                if key in ("name", "title") or isinstance(value, (dict, list)) or value in (None, ""):
                    continue
                extras.append(f"{_clean(key, 30)}={_clean(value, 40)}")
                if len(extras) >= MAX_PROPERTIES:
                    break
            suffix = f" [{'; '.join(extras)}]" if extras else ""
            lines.append(f"- {_clean(name)} ({_clean(entity_type, 40)}){suffix}")
        if len(rows) > MAX_ENTITIES:
            lines.append(f"- ... {len(rows) - MAX_ENTITIES} more entities")
    else:
        lines.append("No entities extracted.")

    relation_lines = []
    for relation in relations:
        if not isinstance(relation, dict):
            continue
        source_name = by_id.get(str(relation.get("source_id", "")), ("?", "?"))[0]
        target_name = by_id.get(str(relation.get("target_id", "")), ("?", "?"))[0]
        relation_type = relation.get("type", "")
        relation_lines.append(f"- {_clean(source_name)} -{_clean(relation_type, 60)}-> {_clean(target_name)}")
    if relation_lines:
        lines.append("Relations:")
        lines.extend(relation_lines[:MAX_RELATIONS])
        if len(relation_lines) > MAX_RELATIONS:
            lines.append(f"- ... {len(relation_lines) - MAX_RELATIONS} more relations")
    return "\n".join(lines)


class Artifacts:
    """Fetch candidate artifacts and extract one ontology per file."""

    def __init__(self, config: dict, use_cache: bool = True):
        settings = config["artifacts"]
        self.field = settings["field"]
        self.offline = settings["offline"]
        self.timeout = settings["timeout"]
        self.max_bytes = settings["max_bytes"]
        self.max_files = settings["max_files"]
        self.use_cache = use_cache
        raw_command = settings["command"]
        if os.sep in raw_command or (os.altsep and os.altsep in raw_command):
            command_path = Path(raw_command)
            if not command_path.is_absolute():
                command_path = Path(config["base_dir"]) / command_path
            command = shutil.which(str(command_path))
        else:
            command = shutil.which(raw_command)
        if not command:
            raise ArtifactError(
                f"Artifact extractor not found: {raw_command}. "
                "Install ontology-anything or set artifacts.command."
            )
        self.command = command
        binary = Path(command).resolve()
        stat = binary.stat()
        self.view_tag = short_hash(
            f"{binary}\x1f{stat.st_mtime_ns}\x1f{stat.st_size}\x1f{self.offline}"
        )
        self.store = ArtifactStore(settings["dir"])
        self._extract_locks = KeyedLocks()
        self._ontologies: dict[tuple[str, str], dict] = {}
        self._summaries: dict[tuple[str, str, str], str] = {}

    @staticmethod
    def _sources(raw: str) -> list[str]:
        seen, sources = set(), []
        for item in re.split(r"[;\n]+", raw or ""):
            item = item.strip()
            if item and item not in seen:
                seen.add(item)
                sources.append(item)
        return sources

    def _store_source(self, source: str) -> tuple[str, Path]:
        parts = _split_url(source)
        scheme = parts.scheme.lower()
        if scheme in ("http", "https"):
            if self.use_cache:
                cached = self.store.find_blob_for_source(source)
                if cached is not None:
                    return cached
            suffix = _safe_suffix(Path(parts.path).suffix)
            temp_path = self.store.temp_file(suffix)
            try:
                _download(source, temp_path, self.timeout, self.max_bytes)
                return self.store.put_blob(temp_path, suffix)
            finally:
                temp_path.unlink(missing_ok=True)

        if scheme and len(scheme) > 1:
            raise ArtifactError(f"Unsupported artifact URL scheme: {scheme}")

        root = self.store.root
        path = Path(source)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ArtifactError("Local artifact must be inside artifacts.dir")
        if not path.is_file():
            raise ArtifactError(f"Local artifact not found: {source}")
        before = path.stat()
        if before.st_size > self.max_bytes:
            raise ArtifactError(f"Artifact exceeds max_bytes ({self.max_bytes})")
        digest = sha256_file(path)
        existing = self.store.get_blob(digest)
        if existing is not None:
            return digest, existing
        suffix = _safe_suffix(path.suffix)
        temp_path = self.store.temp_file(suffix)
        try:
            shutil.copyfile(path, temp_path)
            after = path.stat()
            known = (
                digest
                if after.st_size == before.st_size and after.st_mtime_ns == before.st_mtime_ns
                else None
            )
            return self.store.put_blob(temp_path, suffix, known)
        except OSError as exc:
            raise ArtifactError(f"Cannot store artifact: {exc}") from exc
        finally:
            temp_path.unlink(missing_ok=True)

    def _extract(self, digest: str) -> tuple[dict, bool]:
        key = (digest, self.view_tag)
        cached = self._ontologies.get(key)
        if cached is not None:
            return cached, False
        with self._extract_locks.get(key):
            cached = self._ontologies.get(key)
            if cached is not None:
                return cached, False
            if self.use_cache:
                cached = self.store.get_ontology(digest, self.view_tag)
                if cached is not None:
                    self._ontologies[key] = cached
                    return cached, False
            artifact_path = self.store.get_blob(digest)
            if artifact_path is None:
                raise ArtifactError("Stored artifact is missing")
            args = [self.command, "extract", str(artifact_path), "-f", "property_graph"]
            if self.offline:
                args.append("--offline")
            try:
                process = subprocess.run(
                    args, capture_output=True, text=True, timeout=self.timeout, check=False
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ArtifactError(f"ontology-anything could not run: {exc}") from exc
            if process.returncode != 0:
                detail = (process.stderr or process.stdout or "").strip().splitlines()
                message = detail[-1][:200] if detail else "no output"
                raise ArtifactError(f"ontology-anything failed ({process.returncode}): {message}")
            try:
                ontology = json.loads(process.stdout)
            except json.JSONDecodeError as exc:
                raise ArtifactError(f"ontology-anything returned invalid JSON: {exc}") from exc
            if (
                not isinstance(ontology, dict)
                or not isinstance(ontology.get("entities"), list)
                or not isinstance(ontology.get("relations"), list)
            ):
                raise ArtifactError("ontology-anything JSON is missing entities or relations")
            self._ontologies[key] = ontology
            return ontology, True

    def collect(self, candidate: dict) -> dict:
        """Return `{"text": prompt evidence, "records": per-artifact metadata}`."""
        raw = candidate.get(self.field) if self.field else ""
        sources = self._sources(str(raw or ""))[: self.max_files]
        records, summaries = [], []
        for source in sources:
            record = {"source": source}
            digest = None
            try:
                digest, artifact_path = self._store_source(source)
                ontology, fresh = self._extract(digest)
                self.store.record_artifact(
                    candidate["id"],
                    source,
                    digest,
                    None,
                    self.view_tag if fresh else None,
                    ontology if fresh else None,
                )
                record.update(
                    {
                        "file": str(artifact_path),
                        "ontology": {"sha256": digest, "view": self.view_tag},
                        "sha256": digest,
                        "entities": len(ontology["entities"]),
                        "relations": len(ontology["relations"]),
                    }
                )
                summary_key = (digest, self.view_tag, source)
                summary = self._summaries.get(summary_key)
                if summary is None:
                    summary = summarize_ontology(ontology, source)
                    self._summaries[summary_key] = summary
                summaries.append(summary)
            except (ArtifactError, OSError) as exc:
                record["error"] = str(exc)
                try:
                    self.store.record_artifact(candidate["id"], source, digest, record["error"])
                except ArtifactError:
                    pass
            records.append(record)
        return {"text": "\n\n".join(summaries), "records": records}

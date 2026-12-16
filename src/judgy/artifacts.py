"""Candidate artifacts: download or copy files, extract ontologies, render prompt evidence.

The extractor is the external `ontology-anything` CLI
(https://github.com/gogoymh/ontology-anything), called as a subprocess. Artifacts
are cached under `artifacts.dir`; failures are recorded per artifact and never
abort the run.
"""

import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from .errors import ArtifactError
from .text import escape_html, short_hash

CHUNK_SIZE = 64 * 1024
MAX_ENTITIES = 15
MAX_RELATIONS = 20
MAX_PROPERTIES = 3
SUFFIX_RE = re.compile(r"^\.[A-Za-z0-9]{1,10}$")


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
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "wb", dir=destination.parent, prefix=".download.", suffix=".tmp", delete=False
    )
    total = 0
    try:
        try:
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
            handle.close()
            os.replace(handle.name, destination)
        except ArtifactError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise ArtifactError(f"Download failed: {exc}") from exc
    finally:
        handle.close()
        try:
            os.unlink(handle.name)
        except OSError:
            pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    try:
        with handle as stream:
            json.dump(data, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(handle.name, path)
    except BaseException:
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise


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
        self.directory = Path(settings["dir"])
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

    @staticmethod
    def _sources(raw: str) -> list[str]:
        seen, sources = set(), []
        for item in re.split(r"[;\n]+", raw or ""):
            item = item.strip()
            if item and item not in seen:
                seen.add(item)
                sources.append(item)
        return sources

    def _store_source(self, source: str, candidate_dir: Path) -> Path:
        parts = _split_url(source)
        scheme = parts.scheme.lower()
        if scheme in ("http", "https"):
            suffix = Path(parts.path).suffix
            if not SUFFIX_RE.fullmatch(suffix):
                suffix = ".bin"
            destination = candidate_dir / f"{short_hash(source)}{suffix}"
            if not (self.use_cache and destination.is_file()):
                _download(source, destination, self.timeout, self.max_bytes)
            return destination

        if scheme and len(scheme) > 1:
            raise ArtifactError(f"Unsupported artifact URL scheme: {scheme}")

        root = self.directory.resolve()
        path = Path(source)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ArtifactError("Local artifact must be inside artifacts.dir")
        if not path.is_file():
            raise ArtifactError(f"Local artifact not found: {source}")
        if path.stat().st_size > self.max_bytes:
            raise ArtifactError(f"Artifact exceeds max_bytes ({self.max_bytes})")
        suffix = path.suffix if SUFFIX_RE.fullmatch(path.suffix) else ".bin"
        destination = candidate_dir / f"{short_hash(str(path))}{suffix}"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile("wb", dir=candidate_dir, prefix=".copy.", suffix=".tmp", delete=False)
        handle.close()
        try:
            shutil.copyfile(path, handle.name)
            os.replace(handle.name, destination)
        except OSError as exc:
            try:
                os.unlink(handle.name)
            except OSError:
                pass
            raise ArtifactError(f"Cannot store artifact: {exc}") from exc
        return destination

    def _extract(self, artifact_path: Path, digest: str) -> tuple[Path, dict]:
        ontology_path = artifact_path.parent / f"{digest}-{self.view_tag}.ontology.json"
        if self.use_cache and ontology_path.is_file():
            try:
                cached = json.loads(ontology_path.read_text(encoding="utf-8"))
                if (
                    isinstance(cached, dict)
                    and isinstance(cached.get("entities"), list)
                    and isinstance(cached.get("relations"), list)
                ):
                    return ontology_path, cached
            except (OSError, json.JSONDecodeError):
                pass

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
        try:
            _write_json_atomic(ontology_path, ontology)
        except OSError as exc:
            raise ArtifactError(f"Cannot store ontology: {exc}") from exc
        return ontology_path, ontology

    def collect(self, candidate: dict) -> dict:
        """Return `{"text": prompt evidence, "records": per-artifact metadata}`."""
        raw = candidate.get(self.field) if self.field else ""
        sources = self._sources(str(raw or ""))[: self.max_files]
        records, summaries = [], []
        for source in sources:
            record = {"source": source}
            try:
                candidate_dir = self.directory / candidate["id"]
                artifact_path = self._store_source(source, candidate_dir)
                digest = _sha256(artifact_path)
                ontology_path, ontology = self._extract(artifact_path, digest)
                entities, relations = ontology["entities"], ontology["relations"]
                record.update(
                    {
                        "file": str(artifact_path),
                        "ontology": str(ontology_path),
                        "sha256": digest,
                        "entities": len(entities),
                        "relations": len(relations),
                    }
                )
                summaries.append(summarize_ontology(ontology, source))
            except (ArtifactError, OSError) as exc:
                record["error"] = str(exc)
            records.append(record)
        return {"text": "\n\n".join(summaries), "records": records}

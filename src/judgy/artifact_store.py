"""Content-addressed artifact storage backed by SQLite."""

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .errors import ArtifactError

CHUNK_SIZE = 64 * 1024
SUFFIX_RE = re.compile(r"^\.[A-Za-z0-9]{1,10}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS blobs (
    sha256 TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    size INTEGER NOT NULL,
    suffix TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ontologies (
    sha256 TEXT NOT NULL REFERENCES blobs(sha256) ON DELETE CASCADE,
    view TEXT NOT NULL,
    entities INTEGER NOT NULL,
    relations INTEGER NOT NULL,
    ontology_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (sha256, view)
);

CREATE TABLE IF NOT EXISTS artifacts (
    candidate_id TEXT NOT NULL,
    source TEXT NOT NULL,
    sha256 TEXT REFERENCES blobs(sha256),
    error TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (candidate_id, source)
);

CREATE INDEX IF NOT EXISTS idx_artifacts_source ON artifacts(source, updated_at);
CREATE INDEX IF NOT EXISTS idx_artifacts_sha256 ON artifacts(sha256);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ArtifactStore:
    """Store file blobs once on disk and their metadata/ontologies in SQLite."""

    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.database = self.root / "artifacts.sqlite3"
        self.blobs_dir = self.root / "blobs"
        self.temp_dir = self.root / ".tmp"
        self._lock = threading.RLock()
        try:
            self.blobs_dir.mkdir(parents=True, exist_ok=True)
            self.temp_dir.mkdir(exist_ok=True)
            with self._lock, self._session() as conn:
                conn.executescript(SCHEMA)
        except OSError as exc:
            raise ArtifactError(f"Cannot create artifact store {self.root}: {exc}") from exc
        self.clean_temp()

    @contextlib.contextmanager
    def _session(self):
        try:
            conn = sqlite3.connect(self.database, timeout=30)
        except sqlite3.Error as exc:
            raise ArtifactError(f"Cannot open artifact database: {exc}") from exc
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn
        except sqlite3.Error as exc:
            raise ArtifactError(f"Artifact database error: {exc}") from exc
        finally:
            conn.close()

    def temp_file(self, suffix: str) -> Path:
        suffix = suffix if SUFFIX_RE.fullmatch(suffix) else ".bin"
        try:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.temp_dir, prefix=".ingest.", suffix=suffix, delete=False
            ) as handle:
                return Path(handle.name)
        except OSError as exc:
            raise ArtifactError(f"Cannot create artifact temp file: {exc}") from exc

    def clean_temp(self, max_age: int = 3600) -> int:
        """Remove temp files left behind by crashed downloads/extractions."""
        cutoff = time.time() - max_age
        removed = 0
        try:
            entries = list(self.temp_dir.iterdir())
        except OSError:
            return 0
        for path in entries:
            try:
                if path.is_file() and path.stat().st_mtime <= cutoff:
                    path.unlink()
                    removed += 1
            except OSError:
                pass
        return removed

    def prune(self) -> dict:
        """Delete blobs and ontologies no artifact row references, plus untracked blob files."""
        removed_paths = []
        with self._lock, self._session() as conn:
            rows = conn.execute(
                """SELECT b.sha256, b.path FROM blobs b
                   WHERE NOT EXISTS (
                       SELECT 1 FROM artifacts a WHERE a.sha256 = b.sha256
                   )"""
            ).fetchall()
            digests = [row["sha256"] for row in rows]
            removed_paths = [self.root / row["path"] for row in rows]
            ontologies = 0
            if digests:
                marks = ",".join("?" * len(digests))
                ontologies = conn.execute(
                    f"SELECT COUNT(*) FROM ontologies WHERE sha256 IN ({marks})", digests
                ).fetchone()[0]
                conn.execute(f"DELETE FROM ontologies WHERE sha256 IN ({marks})", digests)
                conn.execute(f"DELETE FROM blobs WHERE sha256 IN ({marks})", digests)
            tracked = {
                (self.root / row["path"]).resolve()
                for row in conn.execute("SELECT path FROM blobs").fetchall()
            }
        for path in removed_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        stray = 0
        try:
            files = [path for path in self.blobs_dir.rglob("*") if path.is_file()]
        except OSError:
            files = []
        for path in files:
            if path.resolve() not in tracked:
                try:
                    path.unlink()
                    stray += 1
                except OSError:
                    pass
        return {"blobs": len(digests), "ontologies": ontologies, "files": stray}

    def _blob_path(self, digest: str, suffix: str) -> Path:
        return self.blobs_dir / digest[:2] / f"{digest}{suffix}"

    def get_blob(self, digest: str) -> Path | None:
        with self._lock, self._session() as conn:
            row = conn.execute("SELECT path FROM blobs WHERE sha256 = ?", (digest,)).fetchone()
        if row is None:
            return None
        path = self.root / row["path"]
        return path if path.is_file() else None

    def put_blob(self, temp_path: Path, suffix: str, digest: str | None = None) -> tuple[str, Path]:
        suffix = suffix if SUFFIX_RE.fullmatch(suffix) else ".bin"
        try:
            if digest is None:
                digest = sha256_file(temp_path)
            size = temp_path.stat().st_size
        except OSError as exc:
            raise ArtifactError(f"Cannot read artifact: {exc}") from exc

        with self._lock, self._session() as conn:
            row = conn.execute("SELECT path FROM blobs WHERE sha256 = ?", (digest,)).fetchone()
            if row is not None:
                existing = self.root / row["path"]
                if existing.is_file():
                    try:
                        temp_path.unlink()
                    except OSError:
                        pass
                    return digest, existing

            final = self._blob_path(digest, suffix)
            try:
                final.parent.mkdir(parents=True, exist_ok=True)
                os.replace(temp_path, final)
            except OSError as exc:
                raise ArtifactError(f"Cannot store artifact: {exc}") from exc
            conn.execute(
                """INSERT INTO blobs (sha256, path, size, suffix, created_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(sha256) DO UPDATE SET
                     path = excluded.path,
                     size = excluded.size,
                     suffix = excluded.suffix,
                     created_at = excluded.created_at""",
                (
                    digest,
                    final.relative_to(self.root).as_posix(),
                    size,
                    suffix,
                    _now(),
                ),
            )
        return digest, final

    def find_blob_for_source(self, source: str) -> tuple[str, Path] | None:
        with self._lock, self._session() as conn:
            row = conn.execute(
                """SELECT a.sha256, b.path
                   FROM artifacts a
                   JOIN blobs b ON b.sha256 = a.sha256
                   WHERE a.source = ? AND a.sha256 IS NOT NULL
                   ORDER BY a.updated_at DESC
                   LIMIT 1""",
                (source,),
            ).fetchone()
        if row is None:
            return None
        path = self.root / row["path"]
        return (row["sha256"], path) if path.is_file() else None

    def get_ontology(self, digest: str, view: str) -> dict | None:
        with self._lock, self._session() as conn:
            row = conn.execute(
                "SELECT ontology_json FROM ontologies WHERE sha256 = ? AND view = ?",
                (digest, view),
            ).fetchone()
        if row is None:
            return None
        try:
            ontology = json.loads(row["ontology_json"])
        except json.JSONDecodeError:
            return None
        if (
            not isinstance(ontology, dict)
            or not isinstance(ontology.get("entities"), list)
            or not isinstance(ontology.get("relations"), list)
        ):
            return None
        return ontology

    @staticmethod
    def _upsert_ontology(conn, digest: str, view: str, ontology: dict) -> None:
        payload = json.dumps(ontology, ensure_ascii=False)
        conn.execute(
            """INSERT INTO ontologies
                   (sha256, view, entities, relations, ontology_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(sha256, view) DO UPDATE SET
                 entities = excluded.entities,
                 relations = excluded.relations,
                 ontology_json = excluded.ontology_json,
                 created_at = excluded.created_at""",
            (
                digest,
                view,
                len(ontology["entities"]),
                len(ontology["relations"]),
                payload,
                _now(),
            ),
        )

    def put_ontology(self, digest: str, view: str, ontology: dict) -> None:
        with self._lock, self._session() as conn:
            self._upsert_ontology(conn, digest, view, ontology)

    def record_artifact(
        self,
        candidate_id: str,
        source: str,
        digest: str | None,
        error: str | None,
        view: str | None = None,
        ontology: dict | None = None,
    ) -> None:
        with self._lock, self._session() as conn:
            if ontology is not None:
                self._upsert_ontology(conn, digest, view, ontology)
            conn.execute(
                """INSERT INTO artifacts (candidate_id, source, sha256, error, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(candidate_id, source) DO UPDATE SET
                     sha256 = excluded.sha256,
                     error = excluded.error,
                     updated_at = excluded.updated_at
                   WHERE artifacts.sha256 IS NOT excluded.sha256
                      OR artifacts.error IS NOT excluded.error""",
                (candidate_id, source, digest, error, _now()),
            )

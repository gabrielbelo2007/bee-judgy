"""Content-addressed evaluation cache with atomic writes.

The cache is an optimization, not pipeline state: keys cover everything that
can change a score (model, prompt, rubric, eligibility rules, profile fields).
"""

import json
import os
import tempfile
from pathlib import Path


class Cache:
    def __init__(self, directory, version: str, enabled: bool = True):
        self.directory = Path(directory) / version
        self.enabled = enabled

    def _path(self, candidate_id: str) -> Path:
        return self.directory / f"{candidate_id}.json"

    def get(self, candidate_id: str) -> dict | None:
        """Return a cached result, or None if missing, stale or unreadable."""
        if not self.enabled:
            return None
        path = self._path(candidate_id)
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(result, dict) or result.get("status") != "ok":
            return None
        return result

    def put(self, candidate_id: str, result: dict) -> None:
        """Write via a temp file in the same directory so a crash cannot leave half a file."""
        if not self.enabled or result.get("status") != "ok":
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(candidate_id)
        handle = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.directory, prefix=f".{candidate_id}.", suffix=".tmp", delete=False
        )
        try:
            with handle as stream:
                json.dump(result, stream, indent=2, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(handle.name, path)
        except BaseException:
            try:
                os.unlink(handle.name)
            except OSError:
                pass
            raise

"""Per-key locks shared by artifact extraction and in-run evaluation."""

import threading


class KeyedLocks:
    def __init__(self):
        self._guard = threading.Lock()
        self._locks = {}

    def get(self, key) -> threading.Lock:
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = self._locks[key] = threading.Lock()
            return lock

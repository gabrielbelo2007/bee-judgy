"""Text helpers shared by the dataset, the rules and the cache."""

import hashlib
import re
import unicodedata


def normalize(text: str) -> str:
    """Casefold, strip accents and collapse whitespace for comparisons."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", text).strip().casefold()


def short_hash(text: str) -> str:
    """A stable, short fingerprint for ids and cache keys."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def escape_html(text: str) -> str:
    """Keep candidate text from closing the <profile> block in the prompt."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

"""Small, transparent retrieval over curated knowledge entries."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[a-z0-9']+")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
    "does", "for", "from", "how", "i", "in", "is", "it", "me", "my", "of",
    "on", "or", "the", "this", "to", "what", "when", "where", "which",
    "who", "why", "with", "you", "your", "use", "uses", "tell", "about",
}


def load_knowledge(path: Path) -> list[dict[str, Any]]:
    """Load validated entries from a JSON array; ignore malformed files safely."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    entries: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        answer = item.get("answer")
        keywords = item.get("keywords", [])
        if (
            isinstance(title, str) and title.strip()
            and isinstance(answer, str) and answer.strip()
            and isinstance(keywords, list)
            and all(isinstance(word, str) for word in keywords)
        ):
            entries.append({
                "title": title.strip(),
                "answer": answer.strip(),
                "keywords": [word.strip().lower() for word in keywords if word.strip()],
            })
    return entries


def retrieve_answer(
    query: str,
    entries: list[dict[str, Any]],
    threshold: float = 0.34,
) -> dict[str, str] | None:
    """Return a curated answer only when query/entry keyword overlap is strong."""
    query_words = {
        word for word in _WORD_RE.findall(query.lower())
        if word not in _STOP_WORDS and len(word) > 1
    }
    if not query_words:
        return None

    best_score = 0.0
    best_entry: dict[str, Any] | None = None
    for entry in entries:
        searchable = " ".join(
            [entry.get("title", ""), *entry.get("keywords", [])]
        )
        entry_words = set(_WORD_RE.findall(searchable.lower()))
        if not entry_words:
            continue
        intersection = query_words & entry_words
        # Measure query coverage: a concise question can match a richer entry.
        score = len(intersection) / len(query_words)
        if score > best_score:
            best_score, best_entry = score, entry

    if best_entry is None or best_score < max(threshold, 0.60):
        return None
    return {
        "title": best_entry["title"],
        "answer": best_entry["answer"],
    }

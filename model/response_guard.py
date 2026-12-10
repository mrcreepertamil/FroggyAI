"""Guard FCT output so malformed byte-level generations are never shown as chat replies."""
from __future__ import annotations

import json
import re
from pathlib import Path

_WORD_RE = re.compile(r"[a-z']+")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can",
    "do", "does", "for", "from", "how", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "please", "the", "this", "to", "what",
    "when", "where", "who", "why", "with", "you", "your",
}
_COMMON_WORDS = set("""
a about above after again all also am an and any are as at be because been before
being below between both but by can could did do does doing down during each few
for from further get give go good had has have he her here hers him his how i if
in into is it its just know like may me more most my no not now of off on once
only or other our out over own same she should so some such than that the their
them then there these they this those through to too under until up us very was
we were what when where which while who why will with would you your hello hi
hey thanks thank welcome goodbye good morning morning help today please computer
cold left windows open froggy froggyai model means transformer neural network
architecture uses attention process sequence language data text answer question
learn learning patterns examples training model weights user assistant small experimental could still form reliable yet try rephrasing asking language models
created developed project current uses byte tokenizer utf8 randomly initialized
trained scratch not yes no useful accurate varied relevant examples improve
""".split())


def is_readable_response(reply: str) -> bool:
    """Conservative check for byte-noise; it does not claim factual correctness."""
    if not isinstance(reply, str):
        return False
    text = reply.strip()
    if not text or "\ufffd" in text:
        return False
    words = _WORD_RE.findall(text.lower())
    if not words:
        return False
    if len(words) == 1:
        return words[0] in _COMMON_WORDS
    known_ratio = sum(word in _COMMON_WORDS for word in words) / len(words)
    alphabetic_ratio = sum(ch.isalpha() for ch in text) / max(1, len(text))
    return known_ratio >= 0.42 and alphabetic_ratio >= 0.55


def load_response_examples(path: Path | str) -> list[tuple[str, str]]:
    """Load reviewed prompt/response pairs from a path or path-like string."""
    examples: list[tuple[str, str]] = []
    try:
        path = Path(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            prompt, response = item.get("prompt"), item.get("response")
            if isinstance(prompt, str) and isinstance(response, str):
                examples.append((prompt, response))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []
    return examples


def fallback_response(user_text: str, examples: list[tuple[str, str]]) -> str:
    """Retrieve a known answer when possible; otherwise be transparent."""
    query_words = {
        word for word in _WORD_RE.findall(user_text.lower())
        if word not in _STOP_WORDS and len(word) > 1
    }
    normalized = " ".join(_WORD_RE.findall(user_text.lower()))
    if normalized in {"hi", "hello", "hey", "hi there", "hello there"}:
        return "Hi! What would you like to talk about?"
    if normalized in {"thanks", "thank you", "thanks froggy"}:
        return "You're welcome!"
    if normalized in {"bye", "goodbye", "see you"}:
        return "Goodbye! Have a great day."

    best_score, best_response = 0.0, None
    for prompt, response in examples:
        prompt_words = {
            word for word in _WORD_RE.findall(prompt.lower())
            if word not in _STOP_WORDS and len(word) > 1
        }
        if not query_words or not prompt_words:
            continue
        score = len(query_words & prompt_words) / len(query_words | prompt_words)
        if score > best_score:
            best_score, best_response = score, response.strip()
    if best_score >= 0.20 and best_response:
        return best_response
    return (
        "I don't know that yet. Can we talk about something else?"
    )

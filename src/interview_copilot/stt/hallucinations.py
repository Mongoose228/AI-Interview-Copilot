"""Phrases Whisper invents on silence or noise, per transcription language."""

from __future__ import annotations

import re

# Whole-phrase matches (lowercase, trailing punctuation ignored).
_EXACT: dict[str, set[str]] = {
    "en": {
        "thank you",
        "thanks for watching",
        "bye",
        "you",
        "okay",
        "so",
    },
    "uk": {
        "дякую",
        "дякую за перегляд",
        "дякуємо за перегляд",
        "дякую за увагу",
        "підписуйтесь на канал",
        "підписуйтеся на канал",
        "продовження буде",
        "продовження в наступній серії",
        # Whisper sometimes slips into Russian on Ukrainian audio.
        "спасибо за просмотр",
        "продолжение следует",
    },
}

# Substrings that only ever come from subtitle credits in Whisper's training data.
_CREDITS = re.compile(
    r"субтитр|amara\.org|редактор субтитрів|dimatorzok|подписывайтесь на канал",
    re.IGNORECASE,
)
_TRAILING = re.compile(r"[\s.!?…,]+$")


def is_hallucination(text: str, language: str) -> bool:
    """True for empty text or a known silence/noise hallucination."""
    clean = _TRAILING.sub("", (text or "").strip().lower())
    if not clean or set(clean) <= set(".… "):
        return True
    if clean in _EXACT.get(language, set()):
        return True
    return language != "en" and bool(_CREDITS.search(clean))

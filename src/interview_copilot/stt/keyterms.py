"""Extract keyterms / initial prompts from candidate profiles and lesson materials."""

from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+.#/-]{1,40}")
_CYR = "А-ЩЬЮЯҐЄІЇа-щьюяґєії"
# Latin or Cyrillic words (Ukrainian apostrophe inside a word: м'яч, п’ять).
_WORD_UK = re.compile(rf"[A-Za-z{_CYR}][A-Za-z{_CYR}0-9+#/'’ʼ-]{{1,40}}")
_SENTENCE_END = re.compile(r"[.!?…:\n#*-]\s*$")
_STOP = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "have",
    "been",
    "will",
    "your",
    "about",
    "into",
    "over",
    "under",
    "skills",
    "experience",
    "education",
    "profile",
    "summary",
    "achievements",
}


def extract_keyterms(
    profile_text: str, *, limit: int = 50, language: str = "en"
) -> list[str]:
    """Pull likely tech tokens / proper nouns from markdown profile text."""
    if not profile_text:
        return []
    if language != "en":
        return _extract_keyterms_cyrillic(profile_text, limit=limit)
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _WORD.finditer(profile_text):
        token = match.group(0)
        lower = token.lower()
        if lower in _STOP:
            continue
        # Prefer CamelCase, ALLCAPS, or tokens with digits / punctuation.
        interesting = (
            any(c.isupper() for c in token[1:])
            or token.isupper()
            or any(c.isdigit() for c in token)
            or any(c in "+.#/-" for c in token)
            or len(token) >= 6
        )
        if not interesting:
            continue
        if lower in seen:
            continue
        seen.add(lower)
        ordered.append(token)
        if len(ordered) >= limit:
            break
    return ordered


def _extract_keyterms_cyrillic(text: str, *, limit: int) -> list[str]:
    """Names, abbreviations and Latin/numeric terms from Ukrainian text.

    Ukrainian words are long and inflected, so word length says nothing here:
    a term is capitalized mid-sentence (a name), all caps (an abbreviation),
    Latin, or contains a digit.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _WORD_UK.finditer(text):
        token = match.group(0).strip("-'’ʼ")
        if len(token) < 2:
            continue
        lower = token.lower()
        if lower in seen or lower in _STOP:
            continue
        before = text[: match.start()]
        sentence_start = not before.strip() or bool(_SENTENCE_END.search(before))
        interesting = (
            (token.isupper() and len(token) >= 2)
            or any(c.isdigit() for c in token)
            or token.isascii() and len(token) >= 3
            or (token[0].isupper() and not sentence_start)
        )
        if not interesting:
            continue
        seen.add(lower)
        ordered.append(token)
        if len(ordered) >= limit:
            break
    return ordered


def build_initial_prompt(profile_text: str, *, limit: int = 30, language: str = "en") -> str:
    if language != "en":
        terms = extract_keyterms(profile_text, limit=limit, language=language)
        # A Ukrainian prompt also steers Whisper's spelling and punctuation.
        if not terms:
            return "Урок українською мовою."
        return f"Урок українською мовою. Терміни: {', '.join(terms)}."
    terms = extract_keyterms(profile_text, limit=limit)
    if not terms:
        return (
            "Technical software engineering interview. "
            "Prefer correct spelling of APIs, databases, and frameworks."
        )
    joined = ", ".join(terms)
    return (
        "Technical software engineering interview vocabulary: "
        f"{joined}."
    )

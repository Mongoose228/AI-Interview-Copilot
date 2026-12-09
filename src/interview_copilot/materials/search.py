"""BM25 search over material chunks, for materials too big to send whole.

Ukrainian is heavily inflected («опір», «опору», «опором»), so words are reduced
to a comparable form before matching. Three analyzers are available and compared
by ``eval.retrieval``: light suffix stripping, truncation to the first 5 letters,
and character 4-grams.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .loader import MaterialFile
from .render import estimate_tokens

Analyzer = Literal["stem", "trunc5", "ngram4"]
DEFAULT_ANALYZER: Analyzer = "trunc5"

_APOSTROPHES = re.compile(r"[’ʼ`´′‘]")
_WORD = re.compile(r"[\w']+")
_SENTENCE = re.compile(r"(?<=[.!?…])\s+")

# Function words and classroom phrases that say nothing about the topic.
_STOPWORDS = frozenset(
    """
    а або адже але б би бо був була були було бути буде будь в вам вас ваш вже ви все
    всі вся де для до дуже є же ж з за зі із й і їх їхній його її коли котрий кожен лише
    між мене мені ми може можна на над нам нас не ні ніж ну о об от ось отже по під після
    перед при про раз саме свій своя свої себе та так також там теж те тепер ти тобі той
    тоді тому треба тут у хто це цей ці ця через чи чому що щоб як яка яке який які якого
    яких якій якщо я він вона воно вони навіть ще тільки скажіть назвіть поясніть
    розкажіть давайте ласка добре далі подивимось пам'ятає хтось питання запитання
    скільки таке такий така такі
    """.split()
)

# Ukrainian endings, longest first (noun/adjective cases, verb forms, suffixes).
_ENDINGS = sorted(
    set(
        """
        ування ювання ністю ності ність ення ання іння ться ються ується ували ував
        ими ого ому ами ями ові еві єві ій ий ої ою ею ах ях ам ям ів їв ей ом ем єм
        им ім их іх ую юю ая яя ти ть ла ло ли а я о е є и і ї у ю ь
        """.split()
    ),
    key=len,
    reverse=True,
)
_MIN_STEM = 3


def _normalize(text: str) -> str:
    return _APOSTROPHES.sub("'", text.lower()).replace("ґ", "г")


def _words(text: str) -> list[str]:
    words = (w.strip("'") for w in _WORD.findall(_normalize(text)))
    return [w for w in words if w and w not in _STOPWORDS and (len(w) > 1 or w.isdigit())]


def _stem(word: str) -> str:
    if word.isdigit() or word.isascii():
        return word
    for ending in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= _MIN_STEM:
            return word[: -len(ending)]
    return word


def analyze(text: str, analyzer: Analyzer = DEFAULT_ANALYZER) -> list[str]:
    """Text -> index terms."""
    words = _words(text)
    if analyzer == "stem":
        return [_stem(w) for w in words]
    if analyzer == "trunc5":
        return [w if w.isdigit() else w[:5] for w in words]
    if analyzer == "ngram4":
        grams = []
        for w in words:
            padded = f"_{w}_"
            if len(padded) <= 4:
                grams.append(padded)
            else:
                grams.extend(padded[i : i + 4] for i in range(len(padded) - 3))
        return grams
    raise ValueError(f"Unknown analyzer: {analyzer}")


@dataclass(frozen=True)
class Chunk:
    source: str
    location: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.source}, {self.location}" if self.location else self.source


def chunk_materials(
    files: Iterable[MaterialFile], max_chars: int = 1400, overlap: int = 200
) -> list[Chunk]:
    """Split sections into chunks of up to ``max_chars`` along paragraphs/sentences.

    Each chunk after the first in a section starts with the last ``overlap``
    characters of the previous one, so a fact split across a boundary stays findable.
    """
    chunks: list[Chunk] = []
    for file in files:
        for section in file.sections:
            pieces = _pieces(section.text, max_chars - overlap)
            current = ""
            previous_tail = ""
            for piece in pieces:
                if current and len(current) + len(piece) + 1 > max_chars - overlap:
                    chunks.append(Chunk(section.source, section.location, current))
                    previous_tail = _tail(current, overlap)
                    current = ""
                if not current and previous_tail:
                    current = previous_tail
                current = f"{current}\n{piece}" if current else piece
            if current:
                chunks.append(Chunk(section.source, section.location, current))
    return chunks


def _pieces(text: str, limit: int) -> list[str]:
    """Paragraphs, with over-long paragraphs split into sentences (then hard-cut)."""
    out = []
    for paragraph in (p.strip() for p in text.split("\n") if p.strip()):
        if len(paragraph) <= limit:
            out.append(paragraph)
            continue
        for sentence in _SENTENCE.split(paragraph):
            while len(sentence) > limit:
                out.append(sentence[:limit])
                sentence = sentence[limit:]
            if sentence:
                out.append(sentence)
    return out


def _tail(text: str, size: int) -> str:
    if len(text) <= size:
        return text
    tail = text[-size:]
    space = tail.find(" ")
    return "…" + (tail[space + 1 :] if 0 <= space < size // 2 else tail)


def weighted_query(fragment: str, last_sentences: int = 2, boost: int = 2) -> list[str]:
    """Sentences of the lesson fragment; the last ones (the question) count ``boost`` times."""
    sentences = [s for s in _SENTENCE.split(fragment.strip()) if s.strip()]
    head, tail = sentences[:-last_sentences], sentences[-last_sentences:]
    return head + tail * boost


class MaterialsIndex:
    """BM25 (Okapi) over material chunks."""

    def __init__(
        self,
        files: Sequence[MaterialFile],
        *,
        analyzer: Analyzer = DEFAULT_ANALYZER,
        k1: float = 1.5,
        b: float = 0.75,
        max_chars: int = 1400,
    ):
        self.analyzer = analyzer
        self.chunks = chunk_materials(files, max_chars=max_chars)
        self._k1 = k1
        self._b = b
        self._postings: dict[str, list[tuple[int, int]]] = {}
        lengths = []
        for i, chunk in enumerate(self.chunks):
            # The location (a heading) describes the chunk: index it too.
            counts = Counter(analyze(f"{chunk.location}\n{chunk.text}", analyzer))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self._postings.setdefault(term, []).append((i, tf))
        self._lengths = np.asarray(lengths, dtype=np.float64)
        self._avg_length = float(self._lengths.mean()) if lengths else 0.0
        n = len(self.chunks)
        self._idf = {
            term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self._postings.items()
        }

    def __len__(self) -> int:
        return len(self.chunks)

    def scores(self, query: str | Sequence[str]) -> np.ndarray:
        texts = [query] if isinstance(query, str) else list(query)
        weights = Counter(t for text in texts for t in analyze(text, self.analyzer))
        scores = np.zeros(len(self.chunks))
        if not self.chunks:
            return scores
        norm = self._k1 * (1 - self._b + self._b * self._lengths / (self._avg_length or 1))
        for term, weight in weights.items():
            postings = self._postings.get(term)
            if not postings:
                continue
            ids = np.fromiter((i for i, _ in postings), dtype=np.int64, count=len(postings))
            tfs = np.fromiter((tf for _, tf in postings), dtype=np.float64, count=len(postings))
            scores[ids] += (
                weight * self._idf[term] * tfs * (self._k1 + 1) / (tfs + norm[ids])
            )
        return scores

    def search(self, query: str | Sequence[str], k: int = 5) -> list[tuple[Chunk, float]]:
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]

    def render(self, fragment: str, budget_tokens: int) -> str:
        """The best-matching chunks for the lesson fragment, within the token budget."""
        scores = self.scores(weighted_query(fragment))
        blocks = []
        used = 0
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] <= 0:
                break
            chunk = self.chunks[i]
            block = f"[Джерело: {chunk.label}]\n{chunk.text}"
            cost = estimate_tokens(block) + 1
            if used + cost > budget_tokens:
                if blocks:
                    break
                continue  # a single over-long chunk: try the next one
            blocks.append(block)
            used += cost
        return "\n\n".join(blocks)

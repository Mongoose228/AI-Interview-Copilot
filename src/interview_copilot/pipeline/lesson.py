"""Lesson mode: the running transcript the hotkey answers from."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass

from ..models import Transcript


@dataclass(frozen=True)
class LessonLine:
    phrase_id: uuid.UUID
    text: str
    started_at: float
    ended_at: float


class LessonTranscript:
    """Final phrases of the last ``keep_s`` seconds; read from the event loop,
    cleared from any thread."""

    def __init__(self, keep_s: float):
        self._keep_s = keep_s
        self._lines: deque[LessonLine] = deque()
        self._lock = threading.Lock()

    def add(self, transcript: Transcript) -> LessonLine | None:
        text = (transcript.text_en or "").strip()
        if not text:
            return None
        ended = transcript.speech_ended_at or transcript.stt_ended_at or time.time()
        started = transcript.speech_started_at or ended
        line = LessonLine(transcript.phrase_id, text, started, ended)
        with self._lock:
            self._lines.append(line)
            cutoff = ended - self._keep_s
            while self._lines and self._lines[0].ended_at < cutoff:
                self._lines.popleft()
        return line

    def window(self, seconds: float, now: float | None = None) -> list[LessonLine]:
        """Lines that ended within ``seconds`` of ``now``; at least the last line.

        The last line is kept even when older: after a pause the question is
        still the most recent thing said.
        """
        now = time.time() if now is None else now
        cutoff = now - seconds
        with self._lock:
            lines = [line for line in self._lines if line.ended_at >= cutoff]
            if not lines and self._lines:
                lines = [self._lines[-1]]
        return lines

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._lines)

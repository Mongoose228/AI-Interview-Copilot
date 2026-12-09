"""STT thread: queued VAD phrases → transcripts on the orchestrator's queue."""

from __future__ import annotations

import queue
from typing import TYPE_CHECKING

from .. import texts
from ..logging_config import logger
from ..models import SpeechPhrase
from ..stt.base import SttError
from ..stt.dual_path import DualPathSttEngine

if TYPE_CHECKING:
    from .core import InterviewPipeline


class SttWorker:
    """Single consumer of ``PhraseQueues``: one in-flight inference at a time."""

    def __init__(self, pipeline: InterviewPipeline):
        self._p = pipeline

    def run(self) -> None:
        p = self._p
        logger.info("STT thread started.")
        while not p._stop_event.is_set():
            try:
                phrase = p.queues.get(timeout=0.2)
            except queue.Empty:
                continue
            if phrase is None:
                break
            if not hasattr(phrase, "audio_data"):
                continue
            try:
                self.transcribe(phrase)
            except SttError as e:
                logger.error(f"STT worker error: {e}")
                p._emit_error(texts.TRANSCRIPTION_ERROR.format(error=e), transient=True)
            except Exception as e:
                logger.exception(f"STT worker error: {e}")
                p._emit_error(texts.TRANSCRIPTION_ERROR.format(error=e), transient=True)
            finally:
                p.queues.mark_done(phrase)
        logger.info("STT thread stopped.")

    def transcribe(self, phrase: SpeechPhrase) -> None:
        p = self._p
        if p.queues.is_superseded(phrase):
            return
        dual_path = isinstance(p.stt, DualPathSttEngine)
        if not phrase.is_final and not dual_path and not p.stt.is_local:
            # Partials are UI-only snapshots taken every few hundred ms: never
            # send them to a cloud engine (billed per request, rate-limited).
            return
        p._emit_status(texts.TRANSCRIBING)
        p.queues.stt_busy.set()
        try:
            if phrase.is_final:
                transcript = p.stt.transcribe(phrase)
            elif dual_path:
                # Partials are UI-only: use the fast provisional model, never the final engine.
                transcript = p.stt.maybe_provisional(phrase)
            else:
                transcript = p.stt.transcribe(phrase)
        finally:
            p.queues.stt_busy.clear()

        if not p._publish_transcript(transcript) and not p._pause_event.is_set():
            p._emit_status(texts.LISTENING)

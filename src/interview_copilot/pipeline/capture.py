"""Capture thread: audio device → DSP'd chunks → VAD phrases / streaming STT."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ..audio.dsp import float32_to_pcm16, to_mono
from ..audio.dual_capture import DualAudioCapture
from ..config import config
from ..logging_config import logger
from ..models import AudioChunk, SpeechPhrase, Transcript
from ..stt.base import SttError

if TYPE_CHECKING:
    from .core import InterviewPipeline

_MAX_AUDIO_RETRIES = 5
_AUDIO_RETRY_BASE_DELAY = 1.0
# Capture must survive this long after opening before the retry counter resets.
_HEALTHY_CAPTURE_S = 5.0
# Keep loopback suppressed briefly after the candidate stops so speaker echo dies out.
_MIC_HOLD_AFTER_SPEECH_S = 0.45
_MIC_HOLD_WHILE_SPEAKING_S = 0.15
# Share of a loopback phrase the mic must overlap for it to count as the candidate's echo.
_MIC_ECHO_OVERLAP_RATIO = 0.5


class _GiveUp(Exception):
    """Audio retries exhausted; the capture thread should exit."""


class _StreamLost(Exception):
    """Streaming STT is down for good; capture reopens in batch (VAD phrase) mode."""


class CaptureWorker:
    """
    Owns the audio device for the lifetime of the capture thread. Audio objects
    are started and stopped only here (WASAPI/COM isn't safe to tear down
    cross-thread); other threads request pause/restart via the pipeline's events.

    Reads ``audio``/``vad``/``stt`` from the pipeline on each use so components
    swapped at runtime (tests, key reload) are picked up.
    """

    def __init__(self, pipeline: InterviewPipeline):
        self._p = pipeline
        self._mic_speaking_until = 0.0
        # Chunks of the loopback phrase in progress, and how many had the mic active.
        self._phrase_chunks = 0
        self._phrase_mic_chunks = 0

    def run(self, device_id: str | None = None) -> None:
        p = self._p
        logger.info("Audio capture thread started.")
        if p._vad_init_error:
            logger.error("VAD unavailable, capture thread cannot produce results.")
            p._emit_error(
                "VAD model failed to load. "
                "Speech detection is disabled. Check logs for details."
            )
            return

        p._device_id = device_id
        retries = 0
        while not p._stop_event.is_set():
            if p._pause_event.is_set():
                p._stop_event.wait(0.2)
                continue

            # Tracked locally: reload_api_keys() may flip _streaming_stt mid-loop.
            stream_open = False
            opened_at = None
            try:
                stream_open = self._open()
                opened_at = time.monotonic()
                self._pump(stream_open)
            except _StreamLost as e:
                # ``finally`` closes the stream and audio; the loop reopens without it.
                self._fall_back_to_batch(str(e))
            except Exception as e:
                if p._stop_event.is_set():
                    break
                if p._pause_event.is_set():
                    # Keep the thread alive: the loop idles until resume reopens audio.
                    continue
                if p._restart_capture.is_set():
                    # Device change raced with a read; reopen without counting a retry.
                    p._restart_capture.clear()
                    continue
                if (
                    opened_at is not None
                    and time.monotonic() - opened_at >= _HEALTHY_CAPTURE_S
                ):
                    # Capture ran fine for a while: a fresh failure, not a retry loop.
                    # A device that opens but fails on read keeps counting instead.
                    retries = 0
                try:
                    retries = self._wait_before_retry(e, retries)
                except _GiveUp:
                    break
            finally:
                self._close(stream_open)

        logger.info("Audio capture thread stopped.")

    def _open(self) -> bool:
        """Start audio, reset VADs and open the STT stream; returns stream_open."""
        p = self._p
        p.audio.start(p._device_id)
        p.vad.reset()
        if p.mic_vad is not None:
            p.mic_vad.reset()
        self._mic_speaking_until = 0.0
        self._phrase_chunks = 0
        self._phrase_mic_chunks = 0
        p._restart_capture.clear()

        stream_open = False
        if p._streaming_stt:
            try:
                p.stt.start_stream(p._on_streaming_transcript)
                stream_open = True
            except Exception as e:
                self._fall_back_to_batch(str(e))

        if p._audio_status_callback:
            p._audio_status_callback(True, "Audio capture active")
        p._emit_status("Listening…")
        return stream_open

    def _fall_back_to_batch(self, reason: str) -> None:
        """Streaming STT is unusable: transcribe VAD phrases via ``stt.transcribe``."""
        p = self._p
        logger.error(f"Streaming STT unavailable, using phrase-by-phrase STT: {reason}")
        p._streaming_stt = False
        p._use_vad_partials = config.PARTIAL_TRANSCRIPTION_ENABLED
        p._emit_error(
            f"Live STT stream unavailable ({reason}). "
            "Switched to phrase-by-phrase transcription.",
            transient=True,
        )

    def _close(self, stream_open: bool) -> None:
        p = self._p
        if stream_open:
            try:
                p.stt.close_stream()
            except Exception as e:
                logger.debug(f"STT close_stream: {e}")
        try:
            p.audio.stop()
        except Exception as stop_err:
            logger.warning(f"Error ignored: {stop_err}")

    def _pump(self, stream_open: bool) -> None:
        """Read chunks until stop, pause or restart is requested."""
        p = self._p
        while not p._stop_event.is_set():
            if p._pause_event.is_set() or p._restart_capture.is_set():
                return
            try:
                chunk = p.audio.read_chunk()
            except RuntimeError:
                if p._stop_event.is_set() or p._pause_event.is_set():
                    return
                raise
            self._handle_chunk(chunk, stream_open)

    def _handle_chunk(self, chunk: AudioChunk, stream_open: bool) -> None:
        p = self._p
        mic_speaking = self._process_mic_chunks()

        # Feed cloud streaming STT (PCM16 @ 16 kHz mono) — loopback only.
        # While the mic is active nothing is sent; Deepgram KeepAlive holds the socket.
        if stream_open and not mic_speaking:
            try:
                mono = to_mono(chunk.data, mode=config.DSP_MONO_MODE)
                p.stt.feed_audio(float32_to_pcm16(mono), chunk.sample_rate)
            except SttError as e:
                raise _StreamLost(str(e)) from e
            except Exception as e:
                logger.debug(f"STT feed_audio error: {e}")

        # VAD still runs in streaming mode so the orchestrator knows
        # when speech is ongoing, but streaming owns finals and partials.
        was_speaking = getattr(p.vad, "is_speaking", False)
        phrases = p.vad.process_chunk(chunk)
        if stream_open:
            return

        still_speaking = getattr(p.vad, "is_speaking", False)
        if was_speaking or still_speaking or phrases:
            self._phrase_chunks += 1
            self._phrase_mic_chunks += int(mic_speaking)

        for phrase in phrases:
            if self._is_mic_echo():
                logger.debug("Suppressing loopback phrase spoken over by the candidate mic")
                self._discard_phrase(phrase)
            else:
                p.queues.put_final(phrase)
        if phrases or not still_speaking:
            self._phrase_chunks = 0
            self._phrase_mic_chunks = 0

        if p._use_vad_partials and not mic_speaking and p.queues.wants_partial():
            partial = p.vad.get_partial_snapshot()
            if partial:
                p.queues.put_partial(partial)

    def _is_mic_echo(self) -> bool:
        """True when the candidate's mic was active for most of the loopback phrase.

        The candidate's own voice echoed into loopback overlaps the mic almost
        entirely. A real question only overlaps at its edges (a "mm-hm", or the
        candidate starting to answer), so it must not be thrown away for that.
        """
        if not config.AUDIO_SUPPRESS_LOOPBACK_WHILE_MIC or not self._phrase_chunks:
            return False
        overlap = self._phrase_mic_chunks / self._phrase_chunks
        return overlap >= _MIC_ECHO_OVERLAP_RATIO

    def _discard_phrase(self, phrase: SpeechPhrase) -> None:
        """Drop a suppressed phrase and close the card its partials may have opened."""
        p = self._p
        p.queues.discard_partial(phrase.id)
        now = time.time()
        p._publish_transcript(
            Transcript(
                phrase_id=phrase.id,
                text_en="",
                language="en",
                confidence=0.0,
                stt_duration_s=0.0,
                speaker=phrase.speaker,
                stt_started_at=now,
                stt_ended_at=now,
                is_final=True,
                revision=phrase.revision,
                audio_duration_s=phrase.duration_s,
            )
        )

    def _process_mic_chunks(self) -> bool:
        """
        Drain candidate mic audio into a separate VAD (echo suppression only;
        candidate speech is never transcribed).
        Returns True while the candidate is speaking (or briefly after),
        so loopback STT/LLM can be suppressed against speaker echo.
        """
        p = self._p
        if p.mic_vad is None or not isinstance(p.audio, DualAudioCapture):
            return time.time() < self._mic_speaking_until

        try:
            mic_chunks = p.audio.drain_mic_chunks()
        except Exception as e:
            logger.debug(f"drain_mic_chunks failed: {e}")
            return time.time() < self._mic_speaking_until

        for mic_chunk in mic_chunks:
            try:
                mic_phrases = p.mic_vad.process_chunk(mic_chunk)
            except Exception as e:
                logger.debug(f"Mic VAD error: {e}")
                continue
            if p.mic_vad.is_speaking or mic_phrases:
                self._mic_speaking_until = time.time() + _MIC_HOLD_AFTER_SPEECH_S

        if p.mic_vad.is_speaking:
            self._mic_speaking_until = max(
                self._mic_speaking_until, time.time() + _MIC_HOLD_WHILE_SPEAKING_S
            )

        return time.time() < self._mic_speaking_until

    def _wait_before_retry(self, error: Exception, retries: int) -> int:
        """Back off after a capture failure; raises _GiveUp when retries run out."""
        p = self._p
        logger.error(f"Capture worker error: {error}")
        retries += 1
        if retries > _MAX_AUDIO_RETRIES:
            logger.error(
                f"Audio capture failed after {_MAX_AUDIO_RETRIES} retries. Giving up."
            )
            if p._audio_status_callback:
                p._audio_status_callback(False, f"Audio device lost: {error}")
            p._emit_error(f"Audio device lost after retries: {error}")
            raise _GiveUp

        delay = _AUDIO_RETRY_BASE_DELAY * (2 ** (retries - 1))
        logger.warning(
            f"Audio capture failed, retrying in {delay:.1f}s "
            f"(attempt {retries}/{_MAX_AUDIO_RETRIES})"
        )
        if p._audio_status_callback:
            p._audio_status_callback(
                False, f"Reconnecting... ({retries}/{_MAX_AUDIO_RETRIES})"
            )
        # Release the device during the back-off; run()'s finally only runs afterwards.
        try:
            p.audio.stop()
        except Exception as stop_err:
            logger.warning(f"Error ignored: {stop_err}")
        p._stop_event.wait(delay)
        return retries

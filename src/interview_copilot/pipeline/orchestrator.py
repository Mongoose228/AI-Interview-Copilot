"""Async orchestration: transcripts → cards, debounce/merge → one LLM task at a time.

Lesson mode: finals only extend the lesson transcript; the hotkey
(``request_answer``) turns its last seconds into a question card.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from typing import TYPE_CHECKING

from .. import texts
from ..config import config
from ..logging_config import logger
from ..models import PipelineResult, SuggestionStatus, Transcript
from ..suggestion.phrase_filter import is_filler
from .lesson import LessonLine
from .processing import process_transcript

if TYPE_CHECKING:
    from .core import InterviewPipeline

_MAX_HISTORY = 100
_HISTORY_FOR_LLM = 5
_SPEECH_POLL_S = 0.05


class TranscriptOrchestrator:
    """
    Consumes ``pipeline.transcript_queue`` on the event loop.

    One question can span several STT segments: partials and finals for all of
    them upsert a single card (``active_card_id``). Finals accumulate in
    ``pending`` until the debounce fires, then are merged and sent to the LLM.
    A newer question cancels the in-flight LLM task.
    """

    def __init__(self, pipeline: InterviewPipeline):
        self._p = pipeline
        self.pending: list[Transcript] = []
        self.active_card_id: uuid.UUID | None = None
        self._llm_task: asyncio.Task | None = None
        self._llm_card_id: uuid.UUID | None = None  # card the in-flight LLM task answers
        self._debounce_task: asyncio.Task | None = None
        self._answer_task: asyncio.Task | None = None  # lesson: waiting for question end
        self._latest_partial_revisions: dict = {}
        self._first_partial_cards: set = set()
        # STT phrase id -> card id it was displayed on (for cleanup on empty finals).
        self._phrase_card_ids: dict = {}
        # Recently finalized phrase ids: a partial still in flight when its phrase
        # was closed (e.g. discarded as mic echo) must not reopen a card.
        self._closed_phrases: deque = deque(maxlen=64)

    async def run(self) -> None:
        p = self._p
        logger.info("Async orchestrator started.")
        self._report_startup_problems()
        await p.suggester.warm_up()

        while not p._stop_event.is_set():
            try:
                transcript = await asyncio.wait_for(p.transcript_queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Orchestrator queue error: {e}")
                continue

            # Dual-channel: never send candidate mic speech to the LLM path.
            if getattr(transcript, "speaker", "interviewer") == "candidate":
                continue
            try:
                self._handle(transcript)
            except Exception as e:
                logger.error(f"Orchestrator processing error: {e}")
                p._emit_error(texts.PROCESSING_ERROR.format(error=e), transient=True)

        for task in list(p._background_tasks):
            task.cancel()
        logger.info("Async orchestrator stopped.")

    def _report_startup_problems(self) -> None:
        p = self._p
        with p._profile_lock:
            p._active_profile = p.profile_mgr.load_active_profile()
            active_profile = p._active_profile

        if not p.suggester.is_configured:
            p._suggestions_disabled_reason = "no_key"
            p._emit_error(texts.OPENROUTER_MISSING, source=texts.SRC_OPENROUTER)
        elif not active_profile and not config.is_lesson_mode:
            p._suggestions_disabled_reason = "no_profile"
            p._emit_error(texts.NO_PROFILE, source=texts.SRC_PROFILE)

        if config.is_lesson_mode:
            return  # no translation in lesson mode
        if config.TRANSLATION_BACKEND == "deepl":
            if not p.translator or not getattr(p.translator, "is_available", False):
                p._emit_error(texts.DEEPL_UNAVAILABLE, source=texts.SRC_DEEPL)
        elif (
            config.TRANSLATION_BACKEND == "nllb"
            and p.translator
            and not p.translator.is_available
        ):
            p._emit_error(texts.NLLB_UNAVAILABLE, source=texts.SRC_DEEPL)

    def reset(self) -> None:
        """Drop the question in progress and its answer (the user cleared the cards).

        Runs on the event loop. Cards shown just before the GUI cleared its view may
        still be queued in the GUI, so they are removed explicitly.
        """
        for task in (self._debounce_task, self._llm_task, self._answer_task):
            if task and not task.done():
                task.cancel()
        stale_cards = {
            card_id
            for card_id in (self.active_card_id, self._llm_card_id)
            if card_id is not None
        }
        self.pending = []
        self.active_card_id = None
        self._llm_card_id = None
        self._phrase_card_ids.clear()
        self._first_partial_cards.clear()
        for card_id in stale_cards:
            self._remove_card(card_id)

    # --- transcript handling (event loop) --------------------------------------

    def _handle(self, transcript: Transcript) -> None:
        if config.is_lesson_mode:
            self._on_lesson_transcript(transcript)
            return
        has_text = bool(transcript.text_en and transcript.text_en.strip())
        if not has_text:
            if transcript.is_final:
                self._on_empty_final(transcript)
            return
        if transcript.is_final:
            self._on_final(transcript)
        else:
            self._on_partial(transcript)

    def _on_empty_final(self, transcript: Transcript) -> None:
        """STT heard nothing: drop the provisional card unless it holds earlier segments."""
        self._closed_phrases.append(transcript.phrase_id)
        card_id = self._phrase_card_ids.pop(transcript.phrase_id, None)
        self._latest_partial_revisions.pop(transcript.phrase_id, None)
        if not self.pending and card_id is not None:
            self._remove_card(card_id)

    def _on_partial(self, transcript: Transcript) -> None:
        if transcript.phrase_id in self._closed_phrases:
            return  # late snapshot of a phrase that already got its final
        previous = self._latest_partial_revisions.get(transcript.phrase_id, -1)
        if transcript.revision <= previous:
            return  # out-of-order snapshot
        self._latest_partial_revisions[transcript.phrase_id] = transcript.revision

        if self.active_card_id is None:
            self.active_card_id = transcript.phrase_id
        card_id = self.active_card_id
        self._phrase_card_ids[transcript.phrase_id] = card_id

        prefix = " ".join(t.text_en for t in self.pending)
        display = " ".join(part for part in (prefix, transcript.text_en) if part)
        self._show_card(card_id, display, provisional=True)

        if card_id not in self._first_partial_cards:
            self._first_partial_cards.add(card_id)
            if transcript.speech_started_at:
                latency = max(0.0, time.time() - transcript.speech_started_at)
                logger.info(f"[Latency] speech_start_to_first_partial_visible={latency:.3f}s")

    def _on_final(self, transcript: Transcript) -> None:
        self._closed_phrases.append(transcript.phrase_id)
        self._latest_partial_revisions.pop(transcript.phrase_id, None)
        self._phrase_card_ids.pop(transcript.phrase_id, None)

        if is_filler(transcript.text_en):
            logger.debug(f"Dropped filler from LLM processing: '{transcript.text_en}'")
            if not self.pending and self.active_card_id is not None:
                self._remove_card(self.active_card_id)
            return

        if self.active_card_id is None:
            self.active_card_id = transcript.phrase_id
        self.pending.append(transcript)

        visible_at = self._show_card(
            self.active_card_id,
            " ".join(t.text_en for t in self.pending),
            provisional=False,
        )
        if visible_at and transcript.speech_ended_at:
            logger.info(
                "[Latency] "
                "speech_end_to_final_visible="
                f"{max(0.0, visible_at - transcript.speech_ended_at):.3f}s "
                "final_stt_to_visible="
                f"{max(0.0, visible_at - transcript.stt_ended_at):.3f}s"
            )
        self._restart_debounce()

    # --- lesson mode -------------------------------------------------------------

    def _on_lesson_transcript(self, transcript: Transcript) -> None:
        """Finals extend the lesson transcript; nothing goes to the LLM until the hotkey."""
        if not transcript.is_final:
            return
        line = self._p.lesson.add(transcript)
        if line and self._p._lesson_line_callback:
            self._p._lesson_line_callback(line)

    def request_answer(self) -> None:
        """Hotkey pressed: wait for the phrase in progress, then answer (event loop)."""
        if self._answer_task and not self._answer_task.done():
            return  # already waiting for this question to finish
        task = asyncio.create_task(self._answer_lesson_question())
        self._answer_task = task
        self._p._background_tasks.add(task)
        task.add_done_callback(self._p._background_tasks.discard)

    async def _answer_lesson_question(self) -> None:
        p = self._p
        pressed_at = time.time()
        if self._question_still_open():
            p._emit_status(texts.WAITING_FOR_QUESTION_END)
        # The teacher may still be finishing the question, or its last phrase may
        # still be in STT: include it (bounded, the lesson goes on after the question).
        await self._wait_for_question_end()

        lines = p.lesson.window(
            config.LESSON_QUESTION_WINDOW_S, now=max(pressed_at, time.time())
        )
        if not lines:
            p._emit_status(texts.NO_LESSON_SPEECH)
            return

        question = lesson_question(lines)
        card_id = question.phrase_id
        context = p.materials_context
        materials_text = context.text if context else ""
        if p.materials_index is not None:
            # Materials too big to send whole: the chunks that match the fragment.
            materials_text = p.materials_index.render(
                question.text_en, config.LESSON_RETRIEVAL_TOKEN_BUDGET
            ) or texts.NOTHING_FOUND_IN_MATERIALS
        history = p.transcript_history
        n_previous = max(0, config.LESSON_PREVIOUS_QA)
        previous = [
            (t.text_en, p.suggested_answers.get(t.phrase_id, ""))
            for t in history[max(0, len(history) - n_previous) :]
        ]
        if materials_text:
            # Unanswered presses (no materials yet) are not earlier questions.
            self._append_history(question)
        self._show_card(card_id, question.text_en, provisional=False)
        suggester = p.suggester

        async def suggest(stream_callback):
            return await suggester.get_lesson_answer(
                question.text_en,
                materials_text,
                previous,
                window_s=config.LESSON_QUESTION_WINDOW_S,
                stream_callback=stream_callback,
            )

        self._start_llm_task(
            card_id,
            process_transcript(
                p, question, None, [], suggest=suggest if materials_text else None,
                lesson=True,
            ),
        )

    # --- cards -------------------------------------------------------------------

    def _show_card(self, card_id, text: str, *, provisional: bool) -> float | None:
        """Upsert the card; returns the time it was shown (None without a GUI)."""
        p = self._p
        if not p._transcript_callback:
            return None
        with p._profile_lock:
            profile = p._active_profile
        shown_at = time.time()
        p._transcript_callback(
            PipelineResult(
                id=card_id,
                transcript=text,
                translation_ru=None,
                suggestion=None,
                profile=profile,
                created_at=shown_at,
                suggestion_status=SuggestionStatus.PENDING,
                is_provisional=provisional,
            )
        )
        return shown_at

    def _remove_card(self, card_id) -> None:
        if self._p._transcript_remove_callback:
            self._p._transcript_remove_callback(card_id)
        self._first_partial_cards.discard(card_id)
        if self.active_card_id == card_id:
            self.active_card_id = None

    # --- debounce → LLM ----------------------------------------------------------

    def _restart_debounce(self) -> None:
        if self._debounce_task and not self._debounce_task.done():
            self._debounce_task.cancel()
        task = asyncio.create_task(self._flush_pending())
        self._debounce_task = task
        self._p._background_tasks.add(task)
        task.add_done_callback(self._p._background_tasks.discard)

    def _question_still_open(self) -> bool:
        """The interviewer is still talking, or a finished phrase isn't transcribed yet."""
        p = self._p
        return (
            getattr(p.vad, "is_speaking", False)
            or p.queues.has_pending_finals()
            or not p.transcript_queue.empty()
        )

    async def _wait_for_question_end(self) -> None:
        """Hold the question open (bounded) while more of it is on the way.

        A new phrase may be in progress before its first partial, and after VAD
        closes it the STT worker still needs time to produce its final. That
        final restarts the debounce (cancelling this wait), so the tail merges
        into the same card instead of becoming a separate question.
        """
        deadline = time.monotonic() + config.LLM_MAX_WAIT_FOR_SPEECH_END_S
        # Once activity was seen, require one extra quiet poll: the hand-offs
        # VAD → STT queue → event loop each leave a brief gap with nothing visible.
        quiet_polls_needed = 1
        quiet_polls = 0
        while time.monotonic() < deadline:
            if self._question_still_open():
                quiet_polls_needed = 2
                quiet_polls = 0
            else:
                quiet_polls += 1
                if quiet_polls >= quiet_polls_needed:
                    return
            await asyncio.sleep(_SPEECH_POLL_S)

    async def _flush_pending(self) -> None:
        p = self._p
        await asyncio.sleep(config.LLM_DEBOUNCE_DELAY_S)
        await self._wait_for_question_end()

        if not self.pending:
            return

        segments = self.pending
        self.pending = []
        card_id = self.active_card_id or segments[0].phrase_id
        self.active_card_id = None
        self._first_partial_cards.discard(card_id)
        # A phrase still in progress may have shown partials on this card; once the
        # question goes to the LLM, its later (possibly empty) final must not remove it.
        self._phrase_card_ids = {
            pid: cid for pid, cid in self._phrase_card_ids.items() if cid != card_id
        }

        merged = merge_segments(segments, card_id)
        logger.info(
            f"Debounce: merged {len(segments)} segment(s) into one "
            f"({len(merged.text_en)} chars)"
        )

        self._append_history(merged)
        history_snapshot = list(p.transcript_history[-_HISTORY_FOR_LLM:])

        with p._profile_lock:
            profile = p._active_profile

        # Final upsert keeps the same card used by partial/final STT.
        self._show_card(card_id, merged.text_en, provisional=False)
        self._start_llm_task(
            card_id, process_transcript(p, merged, profile, history_snapshot)
        )

    def _append_history(self, question: Transcript) -> None:
        """Keep the last ``_MAX_HISTORY`` questions and the answers to them."""
        p = self._p
        p.transcript_history.append(question)
        if len(p.transcript_history) > _MAX_HISTORY:
            p.transcript_history = p.transcript_history[-_MAX_HISTORY:]
            kept = {t.phrase_id for t in p.transcript_history}
            p.suggested_answers = {
                k: v for k, v in p.suggested_answers.items() if k in kept
            }

    def _start_llm_task(self, card_id, coro) -> None:
        """Run the answer for ``card_id``; a newer question cancels the previous one."""
        p = self._p
        if self._llm_task and not self._llm_task.done():
            self._llm_task.cancel()
        task = asyncio.create_task(coro)
        self._llm_task = task
        self._llm_card_id = card_id
        p._background_tasks.add(task)

        def on_task_done(t: asyncio.Task) -> None:
            p._background_tasks.discard(t)
            p._tokens_seen.discard(card_id)
            try:
                exc = t.exception()
                if exc and not isinstance(exc, asyncio.CancelledError):
                    logger.error(f"Task failed with error: {exc}")
                    p._emit_error(texts.TASK_ERROR.format(error=exc), transient=True)
            except asyncio.CancelledError:
                pass

        task.add_done_callback(on_task_done)


def lesson_question(lines: list[LessonLine]) -> Transcript:
    """The lesson fragment sent as one question (a new card id)."""
    return Transcript(
        phrase_id=uuid.uuid4(),
        text_en=" ".join(line.text for line in lines),
        language=config.stt_language,
        confidence=1.0,
        stt_duration_s=0.0,
        is_final=True,
        speech_started_at=lines[0].started_at,
        speech_ended_at=lines[-1].ended_at,
        audio_duration_s=max(0.0, lines[-1].ended_at - lines[0].started_at),
    )


def merge_segments(segments: list[Transcript], card_id) -> Transcript:
    """Combine consecutive final segments of one question into a single transcript."""
    return Transcript(
        phrase_id=card_id,
        text_en=" ".join(t.text_en for t in segments),
        language=segments[0].language,
        confidence=min(t.confidence for t in segments),
        stt_duration_s=sum(t.stt_duration_s for t in segments),
        stt_started_at=min(
            (t.stt_started_at for t in segments if t.stt_started_at), default=0.0
        ),
        stt_ended_at=max((t.stt_ended_at for t in segments if t.stt_ended_at), default=0.0),
        is_final=True,
        revision=max(t.revision for t in segments),
        speech_started_at=min(
            (t.speech_started_at for t in segments if t.speech_started_at), default=0.0
        ),
        speech_ended_at=max(
            (t.speech_ended_at for t in segments if t.speech_ended_at), default=0.0
        ),
        audio_duration_s=sum(t.audio_duration_s for t in segments),
    )

"""Tests for the debounce/accumulator logic via orchestrator."""
import asyncio
import time
import uuid

import pytest

from interview_copilot.models import Transcript
from interview_copilot.pipeline import InterviewPipeline
from tests.fakes import (
    FakeAudioCapture,
    FakeProfileManager,
    FakeSuggester,
    FakeVAD,
    FakeWhisperEngine,
)


def _make_transcript(
    text: str,
    *,
    phrase_id=None,
    is_final: bool = True,
    revision: int = 0,
) -> Transcript:
    now = time.time()
    return Transcript(
        phrase_id=phrase_id or uuid.uuid4(),
        text_en=text,
        language="en",
        confidence=0.95,
        stt_duration_s=0.5,
        stt_started_at=now,
        stt_ended_at=now + 0.5,
        is_final=is_final,
        revision=revision,
        speech_started_at=now - 1.0,
        speech_ended_at=now,
        audio_duration_s=1.0,
    )


@pytest.mark.asyncio
async def test_multiple_segments_merge_into_one_card(monkeypatch, sample_profile):
    monkeypatch.setattr(
        "interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.05
    )

    suggester = FakeSuggester(configured=True, answer="Merged answer")
    pipeline = InterviewPipeline(
        audio=FakeAudioCapture(),
        vad=FakeVAD(),
        stt=FakeWhisperEngine(),
        translator=None,
        suggester=suggester,
        profile_mgr=FakeProfileManager(sample_profile),
    )

    cards = []
    suggestions = []

    pipeline.set_callbacks(
        transcript_callback=lambda r: cards.append(r),
        suggestion_callback=lambda r: suggestions.append(r),
        token_callback=lambda *_: None,
        error_callback=lambda *a, **k: None,
        audio_status_callback=lambda *a: None,
    )

    pipeline._stop_event.clear()
    pipeline._loop = asyncio.get_running_loop()
    pipeline.transcript_queue = asyncio.Queue()

    orch = asyncio.create_task(pipeline._async_orchestrator())

    await pipeline.transcript_queue.put(_make_transcript("What is"))
    await pipeline.transcript_queue.put(
        _make_transcript("the time complexity of quicksort?")
    )

    # Wait for debounce + processing
    for _ in range(50):
        if suggestions:
            break
        await asyncio.sleep(0.05)

    pipeline._stop_event.set()
    await asyncio.sleep(0.1)
    orch.cancel()
    try:
        await orch
    except asyncio.CancelledError:
        pass

    assert len({card.id for card in cards}) == 1
    assert "What is the time complexity of quicksort?" in cards[-1].transcript
    assert len(suggester.calls) == 1
    assert suggestions


@pytest.mark.asyncio
async def test_partial_upserts_immediately_but_only_final_reaches_llm(
    monkeypatch, sample_profile
):
    monkeypatch.setattr(
        "interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.05
    )
    suggester = FakeSuggester(configured=True, answer="Final answer")
    pipeline = InterviewPipeline(
        audio=FakeAudioCapture(),
        vad=FakeVAD(),
        stt=FakeWhisperEngine(),
        translator=None,
        suggester=suggester,
        profile_mgr=FakeProfileManager(sample_profile),
    )
    cards = []
    suggestions = []
    pipeline.set_callbacks(
        transcript_callback=cards.append,
        suggestion_callback=suggestions.append,
        token_callback=lambda *_: None,
        error_callback=lambda *a, **k: None,
        audio_status_callback=lambda *a: None,
    )
    pipeline._stop_event.clear()
    pipeline._loop = asyncio.get_running_loop()
    pipeline.transcript_queue = asyncio.Queue()
    orch = asyncio.create_task(pipeline._async_orchestrator())

    phrase_id = uuid.uuid4()
    await pipeline.transcript_queue.put(
        _make_transcript(
            "What is asyn",
            phrase_id=phrase_id,
            is_final=False,
            revision=1,
        )
    )
    for _ in range(20):
        if cards:
            break
        await asyncio.sleep(0.01)
    assert len(cards) == 1
    assert cards[-1].is_provisional
    assert suggester.calls == []

    await pipeline.transcript_queue.put(
        _make_transcript(
            "What is asyncio?",
            phrase_id=phrase_id,
            is_final=False,
            revision=2,
        )
    )
    await asyncio.sleep(0.02)
    assert len({card.id for card in cards}) == 1
    assert cards[-1].is_provisional
    assert "asyncio" in cards[-1].transcript
    assert suggester.calls == []

    await pipeline.transcript_queue.put(
        _make_transcript(
            "What is asyncio?",
            phrase_id=phrase_id,
            is_final=True,
            revision=3,
        )
    )
    for _ in range(50):
        if suggestions:
            break
        await asyncio.sleep(0.02)

    pipeline._stop_event.set()
    orch.cancel()
    try:
        await orch
    except asyncio.CancelledError:
        pass

    assert len({card.id for card in cards}) == 1
    assert not cards[-1].is_provisional
    assert len(suggester.calls) == 1
    assert len(pipeline.transcript_history) == 1
    assert pipeline.transcript_history[0].is_final


@pytest.mark.asyncio
async def test_filler_removes_provisional_card(monkeypatch, sample_profile):
    monkeypatch.setattr(
        "interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.05
    )
    suggester = FakeSuggester(configured=True)
    pipeline = InterviewPipeline(
        audio=FakeAudioCapture(),
        vad=FakeVAD(),
        stt=FakeWhisperEngine(),
        translator=None,
        suggester=suggester,
        profile_mgr=FakeProfileManager(sample_profile),
    )
    cards = []
    removed = []
    pipeline.set_callbacks(
        transcript_callback=cards.append,
        suggestion_callback=lambda *_: None,
        token_callback=lambda *_: None,
        error_callback=lambda *a, **k: None,
        audio_status_callback=lambda *a: None,
        transcript_remove_callback=removed.append,
    )
    pipeline._stop_event.clear()
    pipeline._loop = asyncio.get_running_loop()
    pipeline.transcript_queue = asyncio.Queue()
    orch = asyncio.create_task(pipeline._async_orchestrator())

    phrase_id = uuid.uuid4()
    await pipeline.transcript_queue.put(
        _make_transcript("oka", phrase_id=phrase_id, is_final=False, revision=1)
    )
    await pipeline.transcript_queue.put(
        _make_transcript("okay", phrase_id=phrase_id, is_final=True, revision=2)
    )
    for _ in range(30):
        if removed:
            break
        await asyncio.sleep(0.01)

    pipeline._stop_event.set()
    orch.cancel()
    try:
        await orch
    except asyncio.CancelledError:
        pass

    assert len(cards) == 1
    assert removed == [cards[0].id]
    assert suggester.calls == []


@pytest.mark.asyncio
async def test_empty_filtered_final_removes_provisional_card(
    monkeypatch, sample_profile
):
    monkeypatch.setattr(
        "interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.05
    )
    pipeline = InterviewPipeline(
        audio=FakeAudioCapture(),
        vad=FakeVAD(),
        stt=FakeWhisperEngine(),
        translator=None,
        suggester=FakeSuggester(configured=True),
        profile_mgr=FakeProfileManager(sample_profile),
    )
    cards = []
    removed = []
    pipeline.set_callbacks(
        transcript_callback=cards.append,
        suggestion_callback=lambda *_: None,
        token_callback=lambda *_: None,
        error_callback=lambda *a, **k: None,
        audio_status_callback=lambda *a: None,
        transcript_remove_callback=removed.append,
    )
    pipeline._stop_event.clear()
    pipeline._loop = asyncio.get_running_loop()
    pipeline.transcript_queue = asyncio.Queue()
    orch = asyncio.create_task(pipeline._async_orchestrator())

    phrase_id = uuid.uuid4()
    await pipeline.transcript_queue.put(
        _make_transcript("tha", phrase_id=phrase_id, is_final=False, revision=1)
    )
    await pipeline.transcript_queue.put(
        _make_transcript("", phrase_id=phrase_id, is_final=True, revision=2)
    )
    for _ in range(30):
        if removed:
            break
        await asyncio.sleep(0.01)

    pipeline._stop_event.set()
    orch.cancel()
    try:
        await orch
    except asyncio.CancelledError:
        pass

    assert len(cards) == 1
    assert removed == [cards[0].id]


@pytest.mark.asyncio
async def test_filler_not_sent_to_llm(monkeypatch, sample_profile):
    monkeypatch.setattr(
        "interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.05
    )

    suggester = FakeSuggester(configured=True)
    pipeline = InterviewPipeline(
        audio=FakeAudioCapture(),
        vad=FakeVAD(),
        stt=FakeWhisperEngine(),
        translator=None,
        suggester=suggester,
        profile_mgr=FakeProfileManager(sample_profile),
    )

    pipeline.set_callbacks(
        transcript_callback=lambda r: None,
        suggestion_callback=lambda r: None,
        token_callback=lambda *_: None,
        error_callback=lambda *a, **k: None,
        audio_status_callback=lambda *a: None,
    )

    pipeline._stop_event.clear()
    pipeline._loop = asyncio.get_running_loop()
    pipeline.transcript_queue = asyncio.Queue()

    orch = asyncio.create_task(pipeline._async_orchestrator())
    await pipeline.transcript_queue.put(_make_transcript("okay"))
    await asyncio.sleep(0.2)

    pipeline._stop_event.set()
    orch.cancel()
    try:
        await orch
    except asyncio.CancelledError:
        pass

    assert suggester.calls == []


def test_transcript_merge_preserves_last_id():
    t1 = _make_transcript("What is")
    t2 = _make_transcript("the answer?")
    merged = Transcript(
        phrase_id=t2.phrase_id,
        text_en=f"{t1.text_en} {t2.text_en}",
        language="en",
        confidence=min(t1.confidence, t2.confidence),
        stt_duration_s=t1.stt_duration_s + t2.stt_duration_s,
    )
    assert merged.phrase_id == t2.phrase_id
    assert merged.text_en == "What is the answer?"


async def _start_orchestrator(pipeline, **callbacks):
    defaults = dict(
        transcript_callback=lambda r: None,
        suggestion_callback=lambda r: None,
        token_callback=lambda *_: None,
        error_callback=lambda *a, **k: None,
        audio_status_callback=lambda *a: None,
    )
    defaults.update(callbacks)
    pipeline.set_callbacks(**defaults)
    pipeline._stop_event.clear()
    pipeline._loop = asyncio.get_running_loop()
    pipeline.transcript_queue = asyncio.Queue()
    return asyncio.create_task(pipeline._async_orchestrator())


async def _stop_orchestrator(pipeline, orch):
    pipeline._stop_event.set()
    orch.cancel()
    try:
        await orch
    except asyncio.CancelledError:
        pass


async def _wait_for(predicate, attempts=50, delay=0.02):
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(delay)


def _make_pipeline(suggester, sample_profile):
    return InterviewPipeline(
        audio=FakeAudioCapture(),
        vad=FakeVAD(),
        stt=FakeWhisperEngine(),
        translator=None,
        suggester=suggester,
        profile_mgr=FakeProfileManager(sample_profile),
    )


@pytest.mark.asyncio
async def test_empty_final_after_flush_keeps_answered_card(monkeypatch, sample_profile):
    """A phrase whose partial landed on a question's card must not delete that card
    once the question went to the LLM, even if its own final comes back empty."""
    monkeypatch.setattr("interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.05)
    pipeline = _make_pipeline(FakeSuggester(configured=True), sample_profile)
    cards, removed, suggestions = [], [], []
    orch = await _start_orchestrator(
        pipeline,
        transcript_callback=cards.append,
        suggestion_callback=suggestions.append,
        transcript_remove_callback=removed.append,
    )

    question_id, noise_id = uuid.uuid4(), uuid.uuid4()
    await pipeline.transcript_queue.put(
        _make_transcript("What is a mutex?", phrase_id=question_id, is_final=True)
    )
    # Noise right after the question: provisional STT shows text on the same card.
    await pipeline.transcript_queue.put(
        _make_transcript("hmm", phrase_id=noise_id, is_final=False, revision=1)
    )
    await _wait_for(lambda: suggestions)
    assert suggestions

    await pipeline.transcript_queue.put(
        _make_transcript("", phrase_id=noise_id, is_final=True, revision=2)
    )
    await asyncio.sleep(0.1)
    await _stop_orchestrator(pipeline, orch)

    assert removed == []
    assert {card.id for card in cards} == {question_id}


@pytest.mark.asyncio
async def test_follow_up_question_gets_previous_answer(monkeypatch, sample_profile):
    monkeypatch.setattr("interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.01)
    suggester = FakeSuggester(configured=True, answer="Use a lock.")
    pipeline = _make_pipeline(suggester, sample_profile)
    suggestions = []
    orch = await _start_orchestrator(pipeline, suggestion_callback=suggestions.append)

    first = _make_transcript("How do you avoid races?")
    await pipeline.transcript_queue.put(first)
    await _wait_for(lambda: len(suggestions) == 1)
    await pipeline.transcript_queue.put(_make_transcript("Can you elaborate?"))
    await _wait_for(lambda: len(suggestions) == 2)
    await _stop_orchestrator(pipeline, orch)

    assert suggester.answers_seen[0] == {}
    assert suggester.answers_seen[1] == {first.phrase_id: "Use a lock."}

    pipeline.clear_history()
    assert pipeline.suggested_answers == {}


@pytest.mark.asyncio
async def test_suggestion_error_is_shown_to_user(monkeypatch, sample_profile):
    from interview_copilot.models import SuggestionStatus
    from interview_copilot.suggestion.openrouter import SuggestionError

    monkeypatch.setattr("interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.01)
    suggester = FakeSuggester(configured=True, error=SuggestionError("bad key"))
    pipeline = _make_pipeline(suggester, sample_profile)
    errors, suggestions = [], []
    orch = await _start_orchestrator(
        pipeline,
        suggestion_callback=suggestions.append,
        error_callback=lambda msg, **k: errors.append(msg),
    )

    await pipeline.transcript_queue.put(_make_transcript("What is a mutex?"))
    await _wait_for(lambda: suggestions)
    await _stop_orchestrator(pipeline, orch)

    assert suggestions[-1].suggestion_status == SuggestionStatus.FAILED
    assert any("bad key" in e for e in errors)
    assert pipeline.suggested_answers == {}


def _queued_final_phrase():
    from interview_copilot.models import SpeechPhrase

    now = time.time()
    return SpeechPhrase(
        id=uuid.uuid4(),
        audio_data=None,
        duration_s=1.0,
        captured_at=now - 1.0,
        vad_end_at=now,
    )


@pytest.mark.asyncio
async def test_tail_phrase_still_in_stt_joins_the_same_question(monkeypatch, sample_profile):
    """VAD closed the tail of the question but STT hasn't produced its final yet:
    the question must wait for it instead of going to the LLM half-finished."""
    monkeypatch.setattr("interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.02)
    suggester = FakeSuggester(configured=True, answer="Answer")
    pipeline = _make_pipeline(suggester, sample_profile)
    cards, suggestions = [], []
    orch = await _start_orchestrator(
        pipeline, transcript_callback=cards.append, suggestion_callback=suggestions.append
    )

    await pipeline.transcript_queue.put(_make_transcript("Tell me about a project where"))
    tail = _queued_final_phrase()
    pipeline.queues.put_final(tail)  # capture thread queued the tail for STT

    await asyncio.sleep(0.25)  # well past the debounce
    assert suggester.calls == []

    await pipeline.transcript_queue.put(
        _make_transcript("you optimised a slow query", phrase_id=tail.id)
    )
    pipeline.queues.mark_done(tail)
    await _wait_for(lambda: suggestions)
    await _stop_orchestrator(pipeline, orch)

    assert len(suggester.calls) == 1
    assert len({card.id for card in cards}) == 1
    assert cards[-1].transcript == "Tell me about a project where you optimised a slow query"


@pytest.mark.asyncio
async def test_wait_for_pending_stt_final_is_bounded(monkeypatch, sample_profile):
    monkeypatch.setattr("interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.02)
    monkeypatch.setattr(
        "interview_copilot.pipeline.config.LLM_MAX_WAIT_FOR_SPEECH_END_S", 0.15
    )
    suggester = FakeSuggester(configured=True, answer="Answer")
    pipeline = _make_pipeline(suggester, sample_profile)
    suggestions = []
    orch = await _start_orchestrator(pipeline, suggestion_callback=suggestions.append)

    await pipeline.transcript_queue.put(_make_transcript("What is a mutex?"))
    pipeline.queues.put_final(_queued_final_phrase())  # its final never arrives

    await _wait_for(lambda: suggestions)
    await _stop_orchestrator(pipeline, orch)

    assert len(suggester.calls) == 1


@pytest.mark.asyncio
async def test_complete_answer_survives_cancel_during_its_translation(
    monkeypatch, sample_profile
):
    """A newer question arriving while the finished answer is being translated
    must still finalize the first card (without the RU answer)."""
    from interview_copilot.models import SuggestionStatus
    from tests.fakes import FakeTranslator

    class SlowAnswerTranslator(FakeTranslator):
        def translate(self, text, source_lang="EN", target_lang="RU"):
            if text == "Use a lock.":
                time.sleep(0.4)
            return super().translate(text, source_lang, target_lang)

    monkeypatch.setattr("interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.01)
    pipeline = InterviewPipeline(
        audio=FakeAudioCapture(),
        vad=FakeVAD(),
        stt=FakeWhisperEngine(),
        translator=SlowAnswerTranslator(),
        suggester=FakeSuggester(configured=True, answer="Use a lock."),
        profile_mgr=FakeProfileManager(sample_profile),
    )
    suggestions = []
    orch = await _start_orchestrator(pipeline, suggestion_callback=suggestions.append)

    first = _make_transcript("How do you avoid races?")
    await pipeline.transcript_queue.put(first)
    await asyncio.sleep(0.15)  # answer streamed; its translation is in flight
    assert suggestions == []
    await pipeline.transcript_queue.put(_make_transcript("Can you elaborate?"))
    await _wait_for(lambda: len(suggestions) == 2, attempts=100)
    await _stop_orchestrator(pipeline, orch)

    first_results = [r for r in suggestions if r.id == first.phrase_id]
    assert len(first_results) == 1
    assert first_results[0].suggestion_status == SuggestionStatus.OK
    assert first_results[0].suggestion.answer_en == "Use a lock."
    assert first_results[0].translation_ru
    assert first_results[0].answer_ru is None


@pytest.mark.asyncio
async def test_late_partial_of_closed_phrase_does_not_reopen_card(monkeypatch, sample_profile):
    """A provisional snapshot still in flight when its phrase was discarded
    (empty final) must not leave an orphan card behind."""
    monkeypatch.setattr("interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.01)
    pipeline = _make_pipeline(FakeSuggester(configured=True), sample_profile)
    cards = []
    orch = await _start_orchestrator(pipeline, transcript_callback=cards.append)

    phrase_id = uuid.uuid4()
    await pipeline.transcript_queue.put(
        _make_transcript("", phrase_id=phrase_id, is_final=True, revision=2)
    )
    await pipeline.transcript_queue.put(
        _make_transcript("so tell me", phrase_id=phrase_id, is_final=False, revision=1)
    )
    await asyncio.sleep(0.1)
    await _stop_orchestrator(pipeline, orch)

    assert cards == []


@pytest.mark.asyncio
async def test_clear_during_debounce_drops_pending_question(monkeypatch, sample_profile):
    """Clear pressed while a question waits for the debounce: it must not come back
    as a card or reach the LLM."""
    monkeypatch.setattr("interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.2)
    suggester = FakeSuggester(configured=True)
    pipeline = _make_pipeline(suggester, sample_profile)
    cards, removed = [], []
    orch = await _start_orchestrator(
        pipeline, transcript_callback=cards.append, transcript_remove_callback=removed.append
    )

    question = _make_transcript("What is a mutex?")
    await pipeline.transcript_queue.put(question)
    await _wait_for(lambda: cards)
    await asyncio.to_thread(pipeline.clear_history)  # the GUI thread's Clear
    await asyncio.sleep(0.4)  # well past the debounce
    await _stop_orchestrator(pipeline, orch)

    assert suggester.calls == []
    assert removed == [question.phrase_id]
    assert pipeline.transcript_history == []


class _BlockingSuggester(FakeSuggester):
    """Streams one token, then waits until cancelled."""

    async def get_suggestion(self, history, profile, stream_callback=None, answers=None):
        self.calls.append((history, profile))
        await stream_callback("Partial")
        await asyncio.sleep(10)


@pytest.mark.asyncio
async def test_clear_cancels_in_flight_answer(monkeypatch, sample_profile):
    from interview_copilot.models import SuggestionStatus

    monkeypatch.setattr("interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.01)
    suggester = _BlockingSuggester(configured=True)
    pipeline = _make_pipeline(suggester, sample_profile)
    removed, suggestions = [], []
    orch = await _start_orchestrator(
        pipeline,
        suggestion_callback=suggestions.append,
        transcript_remove_callback=removed.append,
    )

    question = _make_transcript("What is a mutex?")
    await pipeline.transcript_queue.put(question)
    await _wait_for(lambda: suggester.calls)
    await asyncio.to_thread(pipeline.clear_history)
    await _wait_for(lambda: suggestions)
    await _stop_orchestrator(pipeline, orch)

    assert [r.suggestion_status for r in suggestions] == [SuggestionStatus.INTERRUPTED]
    assert removed == [question.phrase_id]
    assert pipeline.transcript_history == []
    assert pipeline.suggested_answers == {}


@pytest.mark.asyncio
async def test_question_after_clear_gets_a_fresh_card(monkeypatch, sample_profile):
    monkeypatch.setattr("interview_copilot.pipeline.config.LLM_DEBOUNCE_DELAY_S", 0.2)
    suggester = FakeSuggester(configured=True)
    pipeline = _make_pipeline(suggester, sample_profile)
    cards, suggestions = [], []
    orch = await _start_orchestrator(
        pipeline, transcript_callback=cards.append, suggestion_callback=suggestions.append
    )

    await pipeline.transcript_queue.put(_make_transcript("Old question"))
    await _wait_for(lambda: cards)
    pipeline.clear_history()  # same thread as the loop: applied immediately
    new = _make_transcript("New question")
    await pipeline.transcript_queue.put(new)
    await _wait_for(lambda: suggestions, attempts=100)
    await _stop_orchestrator(pipeline, orch)

    assert len(suggester.calls) == 1
    assert [t.text_en for t in suggester.calls[0][0]] == ["New question"]
    assert cards[-1].id == new.phrase_id

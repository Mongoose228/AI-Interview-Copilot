"""Tests for OpenRouter suggester prompt building and hedging."""

import asyncio
import time
import uuid
from types import SimpleNamespace

import httpx
import openai
import pytest

from interview_copilot.models import ProfileSnapshot, Transcript
from interview_copilot.suggestion.openrouter import (
    OpenRouterSuggester,
    SuggestionError,
    _detect_needs_verification,
)


def test_hedging_detects_uncertainty():
    assert _detect_needs_verification("I'm not sure about that.")
    assert _detect_needs_verification("Maybe Redis would help.")


def test_hedging_ignores_verify_word():
    assert not _detect_needs_verification("I would verify the input data carefully.")


def test_build_system_prompt_contains_rules(monkeypatch):
    monkeypatch.setattr(
        "interview_copilot.suggestion.openrouter.config.OPENROUTER_API_KEY",
        None,
    )
    s = OpenRouterSuggester()
    profile = ProfileSnapshot(
        name="p",
        content_hash="h",
        content="Python expert at Acme",
        loaded_at=time.time(),
    )
    prompt = s._build_system_prompt(profile)
    assert "NEVER invent" in prompt
    assert "Python expert at Acme" in prompt


@pytest.mark.asyncio
async def test_get_suggestion_returns_none_without_client(monkeypatch):
    monkeypatch.setattr(
        "interview_copilot.suggestion.openrouter.config.OPENROUTER_API_KEY",
        None,
    )
    s = OpenRouterSuggester()
    assert not s.is_configured
    result = await s.get_suggestion(
        [Transcript(uuid.uuid4(), "Q?", "en", 1.0, 0.1)],
        ProfileSnapshot("p", "h", "c", time.time()),
    )
    assert result is None


class _FakeStream:
    def __init__(self, tokens):
        self._tokens = list(tokens)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._tokens:
            raise StopAsyncIteration
        token = self._tokens.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=token))])


class _FakeCompletions:
    def __init__(self, result):
        self.result = result
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _suggester_with(monkeypatch, result):
    monkeypatch.setattr(
        "interview_copilot.suggestion.openrouter.config.OPENROUTER_API_KEY",
        None,
    )
    s = OpenRouterSuggester()
    completions = _FakeCompletions(result)
    s._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return s, completions


def _profile():
    return ProfileSnapshot("p", "h", "Python dev", time.time())


def _q(text):
    return Transcript(uuid.uuid4(), text, "en", 1.0, 0.1)


def _status_error(cls, code):
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return cls("boom", response=httpx.Response(code, request=request), body=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_status_error(openai.AuthenticationError, 401), "API-ключ"),
        (_status_error(openai.APIStatusError, 402), "кредитов"),
        (_status_error(openai.RateLimitError, 429), "лимит"),
        (openai.APIConnectionError(request=httpx.Request("POST", "https://x")), "сети"),
    ],
)
async def test_api_errors_raise_readable_suggestion_error(monkeypatch, error, expected):
    s, _ = _suggester_with(monkeypatch, error)
    with pytest.raises(SuggestionError, match=expected):
        await s.get_suggestion([_q("What is GIL?")], _profile())


@pytest.mark.asyncio
async def test_previous_answers_are_in_prompt(monkeypatch):
    s, completions = _suggester_with(monkeypatch, _FakeStream(["It ", "depends."]))
    first, current = _q("Why asyncio?"), _q("Can you elaborate?")
    result = await s.get_suggestion(
        [first, current], _profile(), answers={first.phrase_id: "For I/O-bound work."}
    )
    assert result.answer_en == "It depends."
    user_prompt = completions.kwargs["messages"][1]["content"]
    assert 'Suggested answer: "For I/O-bound work."' in user_prompt
    assert 'Current question (Interviewer): "Can you elaborate?"' in user_prompt


class _ClosableStream(_FakeStream):
    """Like the SDK stream: has close(); can hang after its tokens or end by length."""

    def __init__(self, tokens, *, finish_reason=None, hang=False):
        super().__init__(tokens)
        self.finish_reason = finish_reason
        self.hang = hang
        self.closed = False

    async def __anext__(self):
        if self._tokens:
            token = self._tokens.pop(0)
            reason = self.finish_reason if not self._tokens else None
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(delta=SimpleNamespace(content=token), finish_reason=reason)
                ]
            )
        if self.hang:
            await asyncio.Event().wait()
        raise StopAsyncIteration

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_stream_is_closed_when_answer_is_cancelled(monkeypatch):
    stream = _ClosableStream(["Partial "], hang=True)
    s, _ = _suggester_with(monkeypatch, stream)
    seen = []

    async def on_token(token):
        seen.append(token)

    task = asyncio.create_task(
        s.get_suggestion([_q("What is GIL?")], _profile(), stream_callback=on_token)
    )
    for _ in range(50):
        if seen:
            break
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert seen == ["Partial "]
    assert stream.closed


@pytest.mark.asyncio
async def test_answer_cut_off_by_token_limit_is_marked(monkeypatch):
    stream = _ClosableStream(["Use a lock and"], finish_reason="length")
    s, _ = _suggester_with(monkeypatch, stream)
    seen = []

    async def on_token(token):
        seen.append(token)

    result = await s.get_suggestion([_q("How?")], _profile(), stream_callback=on_token)

    assert result.answer_en == "Use a lock and …"
    assert "".join(seen) == "Use a lock and …"
    assert stream.closed

    complete = _ClosableStream(["Use a lock."], finish_reason="stop")
    s, _ = _suggester_with(monkeypatch, complete)
    assert (await s.get_suggestion([_q("How?")], _profile())).answer_en == "Use a lock."


class _ChunkStream:
    """Stream of (content, finish_reason) chunks."""

    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        content, finish = self._chunks.pop(0)
        choice = SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)
        return SimpleNamespace(choices=[choice])


@pytest.mark.asyncio
async def test_lesson_answers_turn_model_thinking_off(monkeypatch):
    from interview_copilot.config import config

    s, completions = _suggester_with(monkeypatch, _ChunkStream([("Відповідь.", "stop")]))
    monkeypatch.setattr(config, "APP_MODE", "lesson")
    monkeypatch.setattr(config, "LESSON_REASONING_EFFORT", "none")
    result = await s.get_lesson_answer("Що таке опір?", "[Джерело: a.md]\nОпір — це…")
    assert result.answer_en == "Відповідь."
    assert completions.kwargs["extra_body"]["reasoning"] == {"effort": "none"}

    monkeypatch.setattr(config, "LESSON_REASONING_EFFORT", "default")
    completions.result = _ChunkStream([("Ок.", "stop")])
    await s.get_lesson_answer("Що таке опір?", "матеріали")
    assert "reasoning" not in completions.kwargs["extra_body"]


@pytest.mark.asyncio
async def test_interview_answers_leave_model_thinking_alone(monkeypatch):
    from interview_copilot.config import config

    s, completions = _suggester_with(monkeypatch, _ChunkStream([("Use a lock.", "stop")]))
    monkeypatch.setattr(config, "APP_MODE", "interview")
    await s.get_suggestion([_q("How to avoid races?")], _profile())
    assert "reasoning" not in completions.kwargs["extra_body"]


@pytest.mark.asyncio
async def test_answer_lost_to_thinking_is_reported(monkeypatch):
    """A reasoning model that spends max_tokens thinking returns no content."""
    from interview_copilot.config import config

    s, _ = _suggester_with(monkeypatch, _ChunkStream([(None, None), (None, "length")]))
    monkeypatch.setattr(config, "APP_MODE", "lesson")
    with pytest.raises(SuggestionError, match="размышления"):
        await s.get_lesson_answer("Що таке опір?", "матеріали")

import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence

import httpx
import openai
from openai import AsyncOpenAI

from ..config import config
from ..logging_config import logger
from ..models import ProfileSnapshot, SuggestionResult, Transcript
from .lesson_prompt import build_lesson_system_prompt, build_lesson_user_prompt
from .sanitize import sanitize_for_prompt

# Explicit uncertainty phrases only (word-boundary aware)
_HEDGING_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bi'?m not sure\b",
        r"\bi am not sure\b",
        r"\bnot entirely sure\b",
        r"\bnot 100%\b",
        r"\bi think\b",
        r"\bmight be\b",
        r"\bcould be\b",
        r"\bmaybe\b",
        r"\bperhaps\b",
        r"\bdouble[- ]check\b",
        r"\bit'?s possible\b",
    ]
]


def _detect_needs_verification(text: str) -> bool:
    for pattern in _HEDGING_PATTERNS:
        if pattern.search(text):
            return True
    return False


# Appended when the model stopped at the token limit, so a cut-off answer is visible.
_TRUNCATION_MARK = " …"


async def _close_stream(stream) -> None:
    close = getattr(stream, "close", None) or getattr(stream, "aclose", None)
    if close is None:
        return
    try:
        await close()
    except Exception as e:
        logger.debug(f"OpenRouter stream close failed: {e}")


class SuggestionError(Exception):
    """OpenRouter request failed; the message is short enough to show in the GUI."""


def _describe_error(e: Exception, model: str = "") -> str:
    if isinstance(e, openai.AuthenticationError):
        return "OpenRouter отклонил API-ключ (401). Проверьте его в настройках."
    if isinstance(e, openai.APIStatusError) and e.status_code == 402:
        return "OpenRouter: недостаточно кредитов (402)."
    if isinstance(e, openai.RateLimitError):
        reset = _rate_limit_reset(e)
        if model.endswith(":free"):
            return (
                "Исчерпан лимит бесплатных запросов OpenRouter "
                "(20 в минуту, 50 в день без купленных кредитов)" + reset + "."
            )
        return "Превышен лимит запросов OpenRouter (429)" + reset + "."
    if isinstance(e, openai.APITimeoutError):
        return "OpenRouter не ответил вовремя."
    if isinstance(e, openai.APIConnectionError):
        return "Нет связи с OpenRouter (ошибка сети)."
    if isinstance(e, openai.APIStatusError):
        return f"Ошибка OpenRouter {e.status_code}: {e.message}"
    return f"Запрос к OpenRouter не удался: {e}"


def _rate_limit_reset(e: Exception) -> str:
    """", сброс в HH:MM" from the X-RateLimit-Reset header (epoch ms), if present."""
    response = getattr(e, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        reset_ms = int(headers.get("X-RateLimit-Reset"))
    except (TypeError, ValueError):
        return ""
    return ", сброс в " + time.strftime("%H:%M", time.localtime(reset_ms / 1000))


class OpenRouterSuggester:
    def __init__(self):
        self._api_key = config.OPENROUTER_API_KEY
        self._base_url = config.OPENROUTER_BASE_URL
        self._model = config.llm_model
        self._client = None

        if not self._api_key:
            logger.warning(
                "OpenRouter API key not configured. Suggestions will be disabled."
            )
        else:
            timeout = httpx.Timeout(
                connect=config.NETWORK_CONNECT_TIMEOUT,
                read=config.NETWORK_READ_TIMEOUT,
                write=config.NETWORK_CONNECT_TIMEOUT,
                pool=config.NETWORK_CONNECT_TIMEOUT,
            )
            self._client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=timeout,
                max_retries=2,
            )
            logger.info(f"OpenRouter Suggester initialized with model {self._model}.")

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    async def aclose(self) -> None:
        if self._client is not None:
            try:
                await self._client.close()
            except Exception as e:
                logger.debug(f"OpenRouter client close failed: {e}")

    async def warm_up(self):
        """Pre-warm the TCP+TLS connection to avoid cold-start latency on first real request."""
        if not self._client:
            return
        try:
            await self._client.models.list()
            logger.info("OpenRouter connection pre-warmed.")
        except Exception as e:
            logger.warning(f"OpenRouter warm-up failed (non-fatal): {e}")

    def _build_system_prompt(self, profile: ProfileSnapshot) -> str:
        safe_content = sanitize_for_prompt(profile.content)
        prompt = (
            "You are an AI Interview Copilot assisting a candidate"
            " during a technical interview.\n"
            "Below is the candidate's profile. Use this to provide"
            " relevant and personalized answers.\n\n"
            f"--- CANDIDATE PROFILE ---\n{safe_content}\n-------------------------\n\n"
            "STRICT RULES:\n"
            "1. NEVER invent companies, projects, achievements, or experience"
            " that are NOT in the candidate's profile above.\n"
            "2. If the profile does not contain enough information to answer"
            " confidently, say so explicitly.\n"
            "3. If a question is outside the candidate's stated expertise,"
            " provide a general technical answer and note that it's general knowledge.\n"
            "4. Keep your answer brief (2-4 sentences), professional, and accurate.\n"
            "5. Output your answer as plain text in English only.\n"
            "6. Do NOT use markdown formatting, markdown blocks, or JSON."
        )
        return prompt

    async def get_suggestion(
        self,
        transcript_history: list[Transcript],
        profile: ProfileSnapshot,
        stream_callback: Callable[[str], Awaitable[None]] | None = None,
        answers: Mapping[uuid.UUID, str] | None = None,
    ) -> SuggestionResult | None:
        """Stream an answer to the last question in ``transcript_history``.

        ``answers`` maps earlier questions (by ``phrase_id``) to the answers
        suggested for them, so follow-up questions have context.
        Raises ``SuggestionError`` when the request fails.
        """
        if not self._client:
            return None

        if not transcript_history or not profile:
            return None

        recent_transcripts = transcript_history[-5:]

        context_lines = []
        for i, t in enumerate(recent_transcripts):
            safe_text = sanitize_for_prompt(t.text_en)
            if not safe_text:
                continue
            if i == len(recent_transcripts) - 1:
                context_lines.append(f'Current question (Interviewer): "{safe_text}"')
            else:
                context_lines.append(f'- Interviewer: "{safe_text}"')
                answer = sanitize_for_prompt((answers or {}).get(t.phrase_id, ""))
                if answer:
                    context_lines.append(f'  Suggested answer: "{answer}"')

        context = "\n".join(context_lines)

        if not context.strip():
            return None

        system_prompt = self._build_system_prompt(profile)
        user_prompt = (
            f"Conversation context:\n{context}\n\n"
            "Earlier suggested answers are what the candidate most likely said;"
            " keep follow-up answers consistent with them.\n"
            "Provide a suggested response to the CURRENT question only."
        )

        result = await self._stream_completion(system_prompt, user_prompt, stream_callback)
        if result is None:
            return None
        return SuggestionResult(
            answer_en=result.answer_en,
            has_hedging=_detect_needs_verification(result.answer_en),
        )

    async def get_lesson_answer(
        self,
        fragment: str,
        materials_text: str,
        previous: Sequence[tuple[str, str]] = (),
        *,
        window_s: float = 45,
        stream_callback: Callable[[str], Awaitable[None]] | None = None,
    ) -> SuggestionResult | None:
        """Answer the teacher's last question in ``fragment`` from the materials.

        Raises ``SuggestionError`` when the request fails.
        """
        if not self._client or not fragment.strip():
            return None
        return await self._stream_completion(
            build_lesson_system_prompt(materials_text),
            build_lesson_user_prompt(fragment, previous, window_s=window_s),
            stream_callback,
        )

    async def _stream_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        stream_callback: Callable[[str], Awaitable[None]] | None,
    ) -> SuggestionResult | None:
        extra_body: dict = {"provider": {"sort": "throughput"}}
        effort = config.LESSON_REASONING_EFFORT if config.is_lesson_mode else "default"
        if effort and effort != "default":
            extra_body["reasoning"] = {"effort": effort}
        try:
            response_stream = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": system_prompt,
                                "cache_control": {"type": "ephemeral"}
                            }
                        ]
                    },
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=config.max_llm_tokens,
                stream=True,
                extra_body=extra_body,
            )

            full_text = ""
            finish_reason = None
            try:
                async for chunk in response_stream:
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    finish_reason = getattr(choice, "finish_reason", None) or finish_reason
                    if choice.delta.content is not None:
                        token = choice.delta.content
                        full_text += token
                        if stream_callback:
                            await stream_callback(token)
            finally:
                # Also runs on cancellation (a newer question arrived): closing the
                # HTTP response stops the provider generating tokens nobody will read.
                await _close_stream(response_stream)

            full_text = full_text.strip()
            if not full_text and finish_reason == "length":
                # A reasoning model spent the whole token budget thinking.
                raise SuggestionError(
                    "Модель израсходовала лимит токенов на размышления и не ответила. "
                    "Выберите другую модель или увеличьте LESSON_MAX_LLM_TOKENS."
                )
            if not full_text:
                return None
            if finish_reason == "length":
                logger.warning(
                    f"Suggestion cut off at max_tokens={config.max_llm_tokens}"
                )
                if stream_callback:
                    await stream_callback(_TRUNCATION_MARK)
                full_text += _TRUNCATION_MARK

            return SuggestionResult(answer_en=full_text)

        except SuggestionError:
            raise
        except Exception as e:
            logger.error(f"OpenRouter Suggestion failed: {e}")
            raise SuggestionError(_describe_error(e, self._model)) from e

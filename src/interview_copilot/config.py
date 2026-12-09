from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from .paths import (
    ensure_example_profile,
    find_env_file,
    get_context_dir,
    get_data_dir,
    get_materials_dir,
)


def _default_context_dir() -> str:
    ensure_example_profile()
    return str(get_context_dir())


_env_file = find_env_file()


class Settings(BaseSettings):
    # API Keys
    DEEPL_API_KEY: str | None = None
    OPENROUTER_API_KEY: str | None = None
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_MODEL: str = "google/gemini-2.5-flash"
    NETWORK_CONNECT_TIMEOUT: int = 5
    NETWORK_READ_TIMEOUT: int = 30
    MAX_LLM_TOKENS: int = 250

    # STT backend selection
    STT_BACKEND: Literal["whisper", "deepgram", "groq", "soniox"] = "whisper"
    STT_FALLBACK: Literal["whisper", "deepgram", "groq", "soniox", "none"] = "whisper"
    STT_KEYTERMS_FROM_PROFILE: bool = True
    STT_DUAL_PATH_ENABLED: bool = True
    STT_PROVISIONAL_MODEL: str = "tiny.en"
    # Deprecated, ignored: Deepgram streaming always owns utterance finals (VAD phrases
    # are not re-transcribed, so audio isn't billed twice). Kept so old .env files load.
    STT_CLOUD_ENDPOINTING: bool = True

    DEEPGRAM_API_KEY: str | None = None
    DEEPGRAM_MODEL: str = "nova-3"
    DEEPGRAM_LANGUAGE: str = "en"
    DEEPGRAM_ENDPOINTING_MS: int = 300
    DEEPGRAM_UTTERANCE_END_MS: int = 1000

    GROQ_API_KEY: str | None = None
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_WHISPER_MODEL: str = "whisper-large-v3-turbo"

    SONIOX_API_KEY: str | None = None
    SONIOX_MODEL: str = "stt-async-v6"

    # Whisper Settings
    WHISPER_MODEL: str = "base.en"
    WHISPER_DEVICE: str = "auto"
    WHISPER_COMPUTE_TYPE: str = "auto"
    WHISPER_BEAM_SIZE: int = 1
    WHISPER_CPU_THREADS: int = 4

    # Audio Settings
    AUDIO_DEVICE: str | None = None
    AUDIO_MIC_DEVICE: str | None = None
    AUDIO_DUAL_CHANNEL: bool = False
    # When mic VAD detects the candidate speaking, skip loopback STT enqueue
    # so your own voice (echoed from speakers) does not become "interviewer" text.
    AUDIO_SUPPRESS_LOOPBACK_WHILE_MIC: bool = True
    AUDIO_SAMPLE_RATE: int = 16000
    AUDIO_CHUNK_MS: int = 20

    # DSP
    DSP_ENABLED: bool = True
    DSP_MONO_MODE: Literal["energy", "mean", "left", "right"] = "energy"
    DSP_NORMALIZE_ENABLED: bool = True
    DSP_DENOISE_ENABLED: bool = True
    DSP_TARGET_PEAK: float = 0.9

    # VAD Settings
    VAD_THRESHOLD: float = 0.5
    VAD_MIN_SPEECH_MS: int = 250
    VAD_SILENCE_MS: int = 350
    VAD_SPEECH_PAD_MS: int = 150
    VAD_MAX_PHRASE_SECONDS: int = 12

    # Debounce: seconds of silence after last transcript before sending to LLM.
    # Lower default when using fast cloud STT; raise for Whisper-only CPU.
    LLM_DEBOUNCE_DELAY_S: float = 0.25
    # Upper bound on waiting for VAD speech-end and the pending STT final before
    # flushing to the LLM anyway (continuous background audio can keep VAD
    # "speaking" indefinitely).
    LLM_MAX_WAIT_FOR_SPEECH_END_S: float = 4.0

    # Partial STT settings (bounded to one in-flight CPU inference)
    PARTIAL_TRANSCRIPTION_ENABLED: bool = True
    PARTIAL_TRANSCRIPTION_INTERVAL_MS: int = 800
    PARTIAL_TRANSCRIPTION_MIN_AUDIO_MS: int = 700

    # Translation Settings
    TRANSLATION_BACKEND: Literal["none", "deepl", "nllb"] = "none"
    NLLB_MODEL: str = "facebook/nllb-200-distilled-600M"

    # Application mode (changing it needs a restart):
    # - interview: English interviewer, an answer for every question (profile-based);
    # - lesson: Ukrainian online lesson, an answer on hotkey from the materials folder.
    APP_MODE: Literal["interview", "lesson"] = "interview"
    LESSON_STT_LANGUAGE: str = "uk"
    # Multilingual Whisper model (the *.en models can't transcribe Ukrainian).
    LESSON_WHISPER_MODEL: str = "small"
    # Seconds of speech before the hotkey press that are sent as the question.
    LESSON_QUESTION_WINDOW_S: float = 45.0
    # Seconds of lesson transcript kept in memory.
    LESSON_HISTORY_S: float = 600.0
    # Earlier question/answer pairs of this lesson passed as context.
    LESSON_PREVIOUS_QA: int = 3
    # Chosen with scripts/compare_free_models.py (2026-12-09): all answers right, ~1 s.
    LESSON_OPENROUTER_MODEL: str = "nvidia/nemotron-3.5-super-vl:free"
    # Comma-separated models OpenRouter tries in order when the main one is busy or down
    # (OpenRouter `models` fallbacks). Account limits (50/day, 20/min) are shared by all
    # free models, so a fallback does not help there. Empty: no fallback.
    LESSON_FALLBACK_MODELS: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    LESSON_MAX_LLM_TOKENS: int = 500
    # Thinking before answering (OpenRouter `reasoning.effort`): none|minimal|low|medium|
    # high, or "default" to leave the model's own setting. Thinking tokens count against
    # LESSON_MAX_LLM_TOKENS and delay the first word, so lesson mode turns it off.
    LESSON_REASONING_EFFORT: str = "none"
    # Upper bound on material tokens sent with each question.
    LESSON_CONTEXT_TOKEN_BUDGET: int = 120_000
    # auto: search material chunks (BM25) only when the materials exceed the budget;
    # always: search every time (smaller, faster requests); never: cut what doesn't fit.
    LESSON_RETRIEVAL: Literal["auto", "always", "never"] = "auto"
    # Tokens of found chunks sent with each question when searching.
    LESSON_RETRIEVAL_TOKEN_BUDGET: int = 16_000
    LESSON_HOTKEY: str = "Ctrl+Shift+Q"
    MATERIALS_DIR: str = ""

    # Application Settings
    CONTEXT_DIR: str = ""
    LOG_OBFUSCATION_ENABLED: bool = True
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=str(_env_file) if _env_file else None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def model_post_init(self, __context) -> None:
        if not self.CONTEXT_DIR:
            object.__setattr__(self, "CONTEXT_DIR", _default_context_dir())
        else:
            Path(self.CONTEXT_DIR).mkdir(parents=True, exist_ok=True)
            ensure_example_profile(Path(self.CONTEXT_DIR))
        if not self.MATERIALS_DIR:
            object.__setattr__(self, "MATERIALS_DIR", str(get_materials_dir()))
        else:
            Path(self.MATERIALS_DIR).mkdir(parents=True, exist_ok=True)
        get_data_dir()  # ensure exists

    # --- values that depend on APP_MODE ------------------------------------------

    @property
    def is_lesson_mode(self) -> bool:
        return self.APP_MODE == "lesson"

    @property
    def stt_language(self) -> str:
        return self.LESSON_STT_LANGUAGE if self.is_lesson_mode else "en"

    @property
    def whisper_model(self) -> str:
        return self.LESSON_WHISPER_MODEL if self.is_lesson_mode else self.WHISPER_MODEL

    @property
    def dual_path_enabled(self) -> bool:
        # The provisional model is English-only, and lesson mode answers on hotkey:
        # provisional text isn't worth the CPU the bigger multilingual model needs.
        return self.STT_DUAL_PATH_ENABLED and not self.is_lesson_mode

    @property
    def partials_enabled(self) -> bool:
        return self.PARTIAL_TRANSCRIPTION_ENABLED and not self.is_lesson_mode

    @property
    def llm_model(self) -> str:
        return self.LESSON_OPENROUTER_MODEL if self.is_lesson_mode else self.OPENROUTER_MODEL

    @property
    def fallback_models(self) -> list[str]:
        """Fallback models for the current mode (lesson mode only)."""
        if not self.is_lesson_mode:
            return []
        models = [m.strip() for m in self.LESSON_FALLBACK_MODELS.split(",")]
        return [m for m in dict.fromkeys(models) if m and m != self.llm_model]

    @property
    def max_llm_tokens(self) -> int:
        return self.LESSON_MAX_LLM_TOKENS if self.is_lesson_mode else self.MAX_LLM_TOKENS


config = Settings()

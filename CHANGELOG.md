# Changelog

## Unreleased

### Added

- Lesson mode (`APP_MODE=lesson`, or Settings → Режим): a Ukrainian online lesson is transcribed locally (Whisper `small`, `language=uk`); the global hotkey «Ответить» (`LESSON_HOTKEY`, default Ctrl+Shift+Q) or the button sends the last `LESSON_QUESTION_WINDOW_S` seconds to OpenRouter, which answers in Ukrainian only from the files in `MATERIALS_DIR` and cites the file and page. Earlier questions of the lesson go along as context
- Materials folder: `.md`, `.txt` (UTF-8 / cp1251), `.pdf` (text layer; scans are reported) and `.docx` (headings, tables); extracted text is cached; materials over `LESSON_CONTEXT_TOKEN_BUDGET` are cut with a warning. Buttons «Файлы» / «Папка» / «Обновить»
- `LESSON_OPENROUTER_MODEL` (a pinned `:free` model; `openrouter/free` picks a random free model per request) and `scripts/compare_free_models.py` to choose it on Ukrainian questions
- Ukrainian Whisper hallucination filter and Cyrillic keyterms for `initial_prompt`
- `LESSON_FALLBACK_MODELS` (default `nvidia/nemotron-3-ultra-550b-a55b:free`): OpenRouter answers with it when the main lesson model is busy or down (`models` fallbacks); such answers are tagged «резерв: …». Only free fallbacks are sent with a free main model, so a request never becomes paid
- Clear message when the free OpenRouter limit (429) is hit, with the reset time: it says which limit (50 a day, 20 a minute, or the model's provider is busy); after the daily or per-minute limit nothing is sent until the reset. OpenRouter errors are logged as one short line instead of the whole response
- `LESSON_REASONING_EFFORT` (default `none`): lesson answers don't wait for the model to think; an empty answer cut off by thinking is reported instead of failing silently. Default lesson model `nvidia/nemotron-3.5-super-vl:free`, chosen by `scripts/compare_free_models.py`
- Lesson materials search: BM25 over chunks (~1400 chars, overlapping, with file/page) with a Ukrainian analyzer; used when materials exceed `LESSON_CONTEXT_TOKEN_BUDGET` (`LESSON_RETRIEVAL=auto|always|never`, `LESSON_RETRIEVAL_TOKEN_BUDGET`). `interview-copilot-cli materials-eval` measures recall on `testdata/retrieval_uk` or your own pairs
- Ukrainian STT golden set `testdata/stt_golden_uk` (12 lesson questions recorded by voice with `scripts/golden_uk.py record`, plus generated silence/noise/hum) and `stt-bench --language uk --model base,small,…` to compare Whisper sizes by WER and real-time factor
- System tray icon (show/hide, Quit) and system-wide Ctrl+Shift+H hotkey (works while hidden)
- Soniox API key field in Settings
- `LLM_MAX_WAIT_FOR_SPEECH_END_S`: upper bound on waiting for VAD speech-end before the LLM call
- Stateful DSP for 20 ms chunks: smoothed auto-gain (`AutoGain`) and noise gate (`NoiseGate`)
- Deepgram streaming KeepAlive and automatic reconnect with back-off

### Changed

- The interface is in Russian; GUI errors carry an explicit source instead of being matched by their English text
- STT language comes from the mode instead of a hard-coded `"en"` in every engine
- LLM context includes the answers suggested for earlier questions, so follow-ups ("can you elaborate?") build on them; Clear resets them
- `SONIOX_MODEL` default is `stt-async-v6` (real-time model names are replaced with it)
- Default / recommended STT path is local Whisper; Deepgram remains available but unused unless opted in (paid)
- Dual-path enabled by default for Whisper: `tiny.en` provisional UI + `base.en` final
- Dual-channel mic: separate VAD used only to suppress loopback while you speak; mic audio is not transcribed
- Escape hides the overlay instead of quitting (quit via ✕ or tray → Quit)
- Cloud STT engines raise `SttError` on network/HTTP failures, so `STT_FALLBACK` failover actually engages
- GUI errors are tracked per source (audio / OpenRouter / profile / DeepL); recovering one no longer clears the others
- Profile combo shows a "select profile" placeholder; controls stay disabled until the pipeline is ready
- CLI applies keys and settings saved in the GUI
- Warning logged when the keyring is unavailable and keys are stored in plaintext

### Fixed

- `data discontinuity in recording` warnings flooded the console again after soundcard became a lazy import
- Hotkey presses while no materials were loaded went into the lesson history and would reach the model as earlier questions with empty answers
- Clear left the question in progress in the orchestrator: a question waiting for the debounce came back as a card and still went to the LLM, and an answer being streamed kept going. Clear now runs on the event loop, drops the pending question, cancels its answer and removes its card
- Quitting the GUI tore the pipeline down from two threads at once (the GUI thread and `start()`'s own exit). `stop()` is now idempotent and serialized, and the GUI only signals the stop (`request_stop()`)
- Dual-channel: a whole interviewer question was dropped if the candidate's mic was active at the moment the phrase ended; a phrase is now suppressed only when the mic overlaps at least half of it, and a suppressed phrase closes the provisional card its partials opened
- Soniox backend called an endpoint that does not exist; it now uses the documented file-based REST API (upload → transcription → poll → transcript) with the `stt-async-v6` model
- Audio retry counter was reset on every successful device open, so a device that opened but failed on read retried forever at "1/5"; it now resets only after 5 s of healthy capture
- Provisional (partial) snapshots were sent to cloud STT (Groq / Soniox / Deepgram batch) when dual-path was off; they are now transcribed only by local engines
- OpenRouter response stream is closed when an answer is cancelled; an answer cut off by `MAX_LLM_TOKENS` is marked with "…"
- Whisper hallucination filter judged a multi-segment phrase by its worst segment and dropped all of it; segments are now filtered individually
- Deepgram streaming went silently deaf on a bad key or lost network: `start_stream` now fails if the socket doesn't open within `NETWORK_CONNECT_TIMEOUT`, and a stream down for more than 10 s (or rejected with 401/403) is reported; capture then shows an error, trips `STT_FALLBACK` and switches to phrase-by-phrase transcription (Pause → Resume retries the stream)
- A question with a pause in the middle was split into two cards and two LLM requests: the debounce now also waits (bounded by `LLM_MAX_WAIT_FOR_SPEECH_END_S`) for phrases still queued or being transcribed
- `VAD_MIN_SPEECH_MS` counted pre-roll and trailing silence, so a single 32 ms click became a 0.5 s "phrase" sent to STT; only voiced time counts now
- A finished answer never finalized its card when a newer question arrived while the answer was being translated
- A card already sent to the LLM could be deleted when a following noise phrase (whose partial was shown on it) produced an empty final
- Capture thread exited for good if the device errored while paused; Resume now reopens audio
- OpenRouter failures (bad key, 402 credits, 429, network) are shown in the GUI instead of a silent FAILED card
- Candidate speech no longer reaches the LLM with cloud STT (`speaker` kept by Deepgram/Groq/Soniox)
- Provisional STT no longer runs on the capture thread (caused audio drops)
- Per-chunk peak normalization pumped the volume; "Light denoise" had no effect on 20 ms chunks
- Translation failure no longer marks a streaming suggestion as failed (`gather(return_exceptions=True)`)
- Prompt sanitizer no longer mangles profile text like "Operating system: Linux"
- Missing local Whisper model no longer breaks startup when it is only the fallback
- STT stage timing used a duration as the end timestamp
- Settings: Deepgram/Groq/Soniox keys now apply without restart (Deepgram stream reopens); old OpenRouter client is closed; DeepL rebuilt on key change
- Dual-channel mic recorder is opened/closed on its own thread (no cross-thread WASAPI teardown)
- Soniox reuses its HTTP client
- Deepgram: no orphaned WebSocket when the stream is closed during reconnect
- `STT_CLOUD_ENDPOINTING` marked deprecated (ignored); `LLM_MAX_WAIT_FOR_SPEECH_END_S` documented

### Refactored

- `pipeline.py` (~1050 lines) split into the `pipeline/` package: `core` (facade, lifecycle, keys/profile),
  `capture` (audio + VAD thread), `stt_worker`, `phrase_queues`, `orchestrator` (cards/debounce),
  `processing` (translation + LLM per question). Public API (`from interview_copilot.pipeline import
  InterviewPipeline`) is unchanged.

### Planned follow-ups

- Live Meet/Zoom latency with local Whisper
- Optional cloud STT later if needed
- Optionally transcribe and show candidate mic speech in the UI (today the mic is used only for echo suppression)
- Fail over from Deepgram streaming to Whisper when the key is rejected mid-session (currently it keeps reconnecting)
## 0.3.0

### Added

- STT backend abstraction (`SttEngine`) with factory: `whisper` | `deepgram` | `groq`
- Deepgram prerecorded + WebSocket streaming (Nova-3), keyterms from profile
- Groq Whisper batch STT + failover wrapper (`STT_FALLBACK`)
- Speculative dual-path (`STT_DUAL_PATH_ENABLED`): tiny local provisional + cloud final
- Audio DSP: soxr resample, energy-based mono, normalize, light denoise
- Dual-channel capture scaffold (`AUDIO_DUAL_CHANNEL` + mic device)
- STT golden harness: `interview-copilot-cli stt-bench`
- STT bake-off across available backends: `interview-copilot-cli stt-bakeoff`
- Optional Soniox backend (`SONIOX_API_KEY`)
- In-app Settings dialog (API keys via keyring when available), persisted audio device
- Privacy banner updated for cloud STT providers
- Windows SAPI TTS golden clips for local WER (no PII)
### Changed

- Default `AUDIO_CHUNK_MS=20`, `LLM_DEBOUNCE_DELAY_S=0.25`
- Cloud streaming disables Whisper-style VAD partial re-transcription
- Cloud endpointing mode: Deepgram owns utterance finals; Silero remains speaking gate

## 0.2.0

- Debounce creates a single result card after merge (no stuck "Thinking..." cards)
- Unified data directory under `%APPDATA%/interview_copilot` (context, models, logs, state)
- Clear configuration states for missing API key / profile / DeepL
- Persistent vs transient header errors; HTML-escaped GUI text
- Profile and device selectors, pause/resume, clear history, copy answer, Ctrl+Shift+H hide
- Pipeline dependency injection and real orchestrator tests
- Windows CI matrix + PyInstaller Windows artifact (without torch)
- Removed unused PyAudioWPatch backend and `TEXT_LOGGING_ENABLED` / `AUDIO_BACKEND`

## 0.1.0

- Initial MVP: WASAPI loopback, Silero VAD, faster-whisper, OpenRouter suggestions, PySide6 overlay

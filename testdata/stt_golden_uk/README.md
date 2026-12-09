# Ukrainian STT golden set

Lesson-style Ukrainian questions for `interview-copilot-cli stt-bench --language uk`.

- `silence_01`, `noise_01`, `hum_01` are generated (`python scripts/golden_uk.py noise`)
  and must stay empty after transcription: any text is a hallucination.
- The 12 speech clips are recorded by voice (Windows has no Ukrainian TTS voice):
  `python scripts/golden_uk.py record` shows each phrase, Enter starts and stops.
  Read as a teacher would; `hint` in `manifest.json` says how to read numbers and
  abbreviations. `python scripts/golden_uk.py status` lists what is missing.
  Recordings stay local: `*.wav` is git-ignored (it is your voice); only the three
  generated clips are committed.
- Numbers in references are digits (Whisper writes years as digits), so a clip read as
  words still scores; the WER of `numbers_01` is noisier than the rest.

Compare Whisper sizes by WER and real-time factor (RTF below 1 keeps up with speech):

    interview-copilot-cli stt-bench --language uk --model base,small,large-v3-turbo --out bench_uk.json

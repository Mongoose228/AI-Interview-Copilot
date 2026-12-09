#!/usr/bin/env python3
"""Ukrainian STT golden set (testdata/stt_golden_uk): status, noise clips, voice recording.

Windows has no Ukrainian TTS voice, so speech clips are recorded by voice:

    python scripts/golden_uk.py status          # which clips have audio
    python scripts/golden_uk.py noise           # generate silence / noise / hum clips
    python scripts/golden_uk.py record          # record every missing speech clip
    python scripts/golden_uk.py record --id terms_01 --force   # re-record one clip

Then benchmark Whisper models on it:

    interview-copilot-cli stt-bench --language uk --model base,small --out bench_uk.json
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "testdata" / "stt_golden_uk"
SR = 16000
MAX_RECORD_S = 30


def load_manifest(root: Path = ROOT) -> dict:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def noise_clips(seed: int = 7) -> dict[str, np.ndarray]:
    """Non-speech clips that make Whisper hallucinate if anything does."""
    rng = np.random.default_rng(seed)
    n = SR * 3
    t = np.arange(n) / SR
    white = rng.normal(0, 0.02, n)
    # 50 Hz mains hum with harmonics plus a little hiss: a typical laptop mic.
    hum = (
        0.03 * np.sin(2 * np.pi * 50 * t)
        + 0.015 * np.sin(2 * np.pi * 100 * t)
        + 0.008 * np.sin(2 * np.pi * 150 * t)
        + rng.normal(0, 0.004, n)
    )
    return {
        "silence_01": np.zeros(SR * 2, dtype=np.float32),
        "noise_01": white.astype(np.float32),
        "hum_01": hum.astype(np.float32),
    }


def cmd_noise(args) -> int:
    clips = {c["id"]: c for c in load_manifest()["clips"]}
    for clip_id, samples in noise_clips().items():
        if clip_id in clips:
            write_wav(ROOT / clips[clip_id]["audio"], samples)
            print(f"wrote {clips[clip_id]['audio']}")
    return 0


def missing_speech_clips(manifest: dict, root: Path = ROOT) -> list[dict]:
    return [
        c
        for c in manifest["clips"]
        if c["reference"].strip() and not (root / c["audio"]).exists()
    ]


def cmd_status(args) -> int:
    manifest = load_manifest()
    for clip in manifest["clips"]:
        mark = "✓" if (ROOT / clip["audio"]).exists() else "—"
        print(f"{mark} {clip['id']:<14} {clip['reference'] or '(без мовлення)'}")
    missing = missing_speech_clips(manifest)
    print(f"\nНе записано: {len(missing)}")
    return 0


def _record_until_enter(mic) -> np.ndarray:
    """Record from ``mic`` at 16 kHz until Enter (or MAX_RECORD_S)."""
    stop = threading.Event()
    chunks: list[np.ndarray] = []

    def worker() -> None:
        with mic.recorder(samplerate=SR, channels=1, blocksize=SR // 10) as rec:
            for _ in range(MAX_RECORD_S * 10):
                if stop.is_set():
                    break
                chunks.append(rec.record(numframes=SR // 10)[:, 0].astype(np.float32))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    input()
    stop.set()
    thread.join()
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def cmd_record(args) -> int:
    import soundcard as sc

    manifest = load_manifest()
    if args.id:
        clips = [c for c in manifest["clips"] if c["id"] in args.id]
        if not args.force:
            clips = [c for c in clips if not (ROOT / c["audio"]).exists()]
    else:
        clips = missing_speech_clips(manifest)
    clips = [c for c in clips if c["reference"].strip()]
    if not clips:
        print("Нечего записывать (уже есть; --force чтобы перезаписать).")
        return 0

    mic = sc.default_microphone()
    print(f"Микрофон: {mic.name}. Читайте фразу как преподаватель, Enter — стоп.\n")
    for clip in clips:
        print(f"[{clip['id']}] {clip['reference']}")
        if clip.get("hint"):
            print(f"  ({clip['hint']})")
        input("  Enter — начать запись…")
        print("  Запись… Enter — стоп.")
        audio = _record_until_enter(mic)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak < 0.01:
            print("  Похоже, тишина — проверьте микрофон. Клип не сохранён.\n")
            continue
        write_wav(ROOT / clip["audio"], audio)
        print(f"  сохранено {len(audio) / SR:.1f} с, пик {peak:.2f}\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="which clips have audio").set_defaults(func=cmd_status)
    sub.add_parser("noise", help="generate non-speech clips").set_defaults(func=cmd_noise)
    rec = sub.add_parser("record", help="record speech clips from the microphone")
    rec.add_argument("--id", nargs="*", help="only these clip ids")
    rec.add_argument("--force", action="store_true", help="re-record existing clips")
    rec.set_defaults(func=cmd_record)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

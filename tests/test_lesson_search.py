"""Stage 2: BM25 materials search, Ukrainian WER and the Ukrainian golden set."""

import asyncio
import json
import time
import uuid
import wave
from pathlib import Path

import numpy as np
import pytest

from interview_copilot.config import config
from interview_copilot.eval.harness import UKRAINIAN_GOLDEN, run_harness
from interview_copilot.eval.retrieval import DEFAULT_RETRIEVAL_SET, compare_analyzers
from interview_copilot.eval.wer import normalize_text, wer
from interview_copilot.materials import MaterialsLibrary
from interview_copilot.materials.loader import MaterialFile, MaterialSection
from interview_copilot.materials.search import (
    MaterialsIndex,
    analyze,
    chunk_materials,
    weighted_query,
)
from interview_copilot.models import Transcript
from interview_copilot.pipeline import InterviewPipeline
from interview_copilot.pipeline.core import prepare_materials
from tests.fakes import (
    FakeAudioCapture,
    FakeProfileManager,
    FakeSuggester,
    FakeVAD,
    FakeWhisperEngine,
)


def _file(name: str, sections: dict[str, str]) -> MaterialFile:
    return MaterialFile(
        name, tuple(MaterialSection(name, loc, text) for loc, text in sections.items())
    )


PHYSICS = _file(
    "fizyka.md",
    {
        "Опір": "Опір провідника залежить від довжини і матеріалу. Одиниця опору — ом.",
        "Потужність": "Потужність струму дорівнює добутку напруги на силу струму.",
        "Надпровідність": "Надпровідність — стан, коли опір дорівнює нулю.",
    },
)


@pytest.mark.parametrize("analyzer", ["stem", "trunc5", "ngram4"])
def test_inflected_forms_match(analyzer):
    """«опору» in the question must find «опір»/«опору» in the materials."""
    index = MaterialsIndex([PHYSICS], analyzer=analyzer)
    best, _ = index.search("від чого залежить опору провідника", k=1)[0]
    assert best.location == "Опір"


def test_stopwords_and_apostrophes():
    assert analyze("Скажіть, будь ласка, що таке м’яч?", "stem") == analyze("мʼяч", "stem")
    assert analyze("і в на що", "trunc5") == []


def test_chunks_overlap_within_a_section():
    text = "\n".join(f"Речення номер {i} про закон Ома і опір." for i in range(60))
    chunks = chunk_materials([_file("a.md", {"Тема": text})], max_chars=400, overlap=100)
    assert len(chunks) > 3
    assert all(len(c.text) <= 420 for c in chunks)
    assert all(c.location == "Тема" for c in chunks)
    # The start of each next chunk repeats the end of the previous one.
    assert chunks[1].text.startswith("…") and chunks[0].text[-40:] in chunks[1].text


def test_question_at_the_end_of_the_fragment_weighs_more():
    index = MaterialsIndex([PHYSICS])
    fragment = "Ми говорили про потужність струму. Добре. А що таке надпровідність?"
    assert weighted_query(fragment).count("А що таке надпровідність?") == 2
    best, _ = index.search(weighted_query(fragment), k=1)[0]
    assert best.location == "Надпровідність"


def test_render_stays_within_budget_and_cites_sources():
    index = MaterialsIndex([PHYSICS])
    text = index.render("що таке опір", budget_tokens=10_000)
    assert text.startswith("[Джерело: fizyka.md, Опір]")
    assert "Потужність" not in text  # no shared terms: not sent
    assert index.render("що таке опір", budget_tokens=5) == ""


def test_retrieval_set_recall():
    for result in compare_analyzers(
        DEFAULT_RETRIEVAL_SET / "materials", DEFAULT_RETRIEVAL_SET / "pairs.json"
    ):
        assert result["recall@5"] >= 0.9, result
        assert result["recall@1"] >= 0.8, result


def test_retrieval_set_cache_stays_out_of_git():
    gitignore = (Path(__file__).resolve().parents[1] / ".gitignore").read_text("utf-8")
    assert ".cache/" in gitignore.splitlines()


# --- prepare_materials / pipeline ----------------------------------------------------


def _snapshot(*files):
    from interview_copilot.materials.library import MaterialsSnapshot

    return MaterialsSnapshot(tuple(files))


def test_search_only_when_materials_do_not_fit(monkeypatch):
    monkeypatch.setattr(config, "LESSON_RETRIEVAL", "auto")
    monkeypatch.setattr(config, "LESSON_CONTEXT_TOKEN_BUDGET", 100_000)
    context, index = prepare_materials(_snapshot(PHYSICS))
    assert index is None and not context.search

    monkeypatch.setattr(config, "LESSON_CONTEXT_TOKEN_BUDGET", 20)
    context, index = prepare_materials(_snapshot(PHYSICS))
    assert index is not None and context.search and context.truncated

    monkeypatch.setattr(config, "LESSON_RETRIEVAL", "never")
    assert prepare_materials(_snapshot(PHYSICS))[1] is None
    monkeypatch.setattr(config, "LESSON_RETRIEVAL", "always")
    monkeypatch.setattr(config, "LESSON_CONTEXT_TOKEN_BUDGET", 100_000)
    assert prepare_materials(_snapshot(PHYSICS))[1] is not None
    assert prepare_materials(_snapshot())[1] is None  # nothing to search


@pytest.mark.asyncio
async def test_big_materials_send_only_matching_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "APP_MODE", "lesson")
    monkeypatch.setattr(config, "LESSON_RETRIEVAL", "always")
    monkeypatch.setattr(config, "LLM_MAX_WAIT_FOR_SPEECH_END_S", 0.5)
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "fizyka.md").write_text(
        "# Опір\nОпір провідника залежить від довжини.\n"
        "# Потужність\nПотужність дорівнює добутку напруги на силу струму.",
        "utf-8",
    )
    suggester = FakeSuggester(configured=True, answer="Від довжини.")
    errors = []
    pipeline = InterviewPipeline(
        audio=FakeAudioCapture(), vad=FakeVAD(), stt=FakeWhisperEngine(), translator=None,
        suggester=suggester, profile_mgr=FakeProfileManager(None),
        materials_library=MaterialsLibrary(folder),
    )
    pipeline.set_callbacks(
        transcript_callback=lambda r: None, suggestion_callback=lambda r: None,
        token_callback=lambda *_: None,
        error_callback=lambda msg, **k: errors.append(msg),
        audio_status_callback=lambda *a: None,
    )
    pipeline._apply_materials(*pipeline._load_materials())
    assert pipeline.materials_index is not None and errors == []

    pipeline._stop_event.clear()
    pipeline._loop = asyncio.get_running_loop()
    pipeline.transcript_queue = asyncio.Queue()
    task = asyncio.create_task(pipeline._async_orchestrator())
    await asyncio.sleep(0)
    now = time.time()
    await pipeline.transcript_queue.put(
        Transcript(
            phrase_id=uuid.uuid4(), text_en="Від чого залежить опір провідника?",
            language="uk", confidence=1.0, stt_duration_s=0.1, is_final=True,
            speech_started_at=now - 2, speech_ended_at=now,
        )
    )
    await asyncio.sleep(0.05)
    pipeline.request_answer()
    for _ in range(100):
        if getattr(suggester, "lesson_calls", None):
            break
        await asyncio.sleep(0.02)
    pipeline._stop_event.set()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    materials = suggester.lesson_calls[0][1]
    assert "[Джерело: fizyka.md, Опір]" in materials
    assert "Потужність" not in materials


# --- Ukrainian WER and golden set ---------------------------------------------------


def test_wer_treats_apostrophe_variants_alike():
    assert normalize_text("«М’яч» і мʼяч, м'яч") == "м'яч і м'яч м'яч"
    assert wer("Сім'я з п'ятьох людей", "сімʼя з пʼятьох людей") == 0.0


def test_ukrainian_golden_manifest_is_complete():
    manifest = json.loads((UKRAINIAN_GOLDEN / "manifest.json").read_text("utf-8"))
    assert manifest["language"] == "uk"
    ids = [c["id"] for c in manifest["clips"]]
    assert len(ids) == len(set(ids)) >= 12
    non_speech = [c for c in manifest["clips"] if not c["reference"]]
    assert {c["id"] for c in non_speech} == {"silence_01", "noise_01", "hum_01"}
    for clip in non_speech:  # generated clips are committed
        assert (UKRAINIAN_GOLDEN / clip["audio"]).exists()


def _write_wav(path, samples, sr):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


class _EchoEngine(FakeWhisperEngine):
    """Returns the manifest reference for speech, text on noise (a hallucination)."""

    def __init__(self, by_length):
        super().__init__()
        self.by_length = by_length
        self.seen_lengths = []

    def transcribe(self, phrase):
        self.seen_lengths.append(len(phrase.audio_data))
        text = self.by_length.get(len(phrase.audio_data), "")
        return Transcript(phrase.id, text, "uk", 1.0, 0.0)


def test_harness_resamples_and_reports_rtf_and_hallucinations(tmp_path):
    _write_wav(tmp_path / "q.wav", np.zeros(48_000), 48_000)  # 1 s at 48 kHz
    _write_wav(tmp_path / "noise.wav", np.zeros(32_000), 16_000)  # 2 s
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "terms": ["Ома"],
                "clips": [
                    {"id": "q", "audio": "q.wav", "reference": "Закон Ома"},
                    {"id": "noise", "audio": "noise.wav", "reference": ""},
                    {"id": "gone", "audio": "gone.wav", "reference": "x"},
                ],
            }
        ),
        "utf-8",
    )
    engine = _EchoEngine({16_000: "закон ома", 32_000: "Дякую."})
    report = run_harness(engine, golden_dir=tmp_path)
    assert engine.seen_lengths == [16_000, 32_000]  # 48 kHz resampled to 16 kHz
    assert report["mean_wer"] == 0.0
    assert report["hallucinations"] == ["noise"]
    assert report["missing_audio"] == ["gone"]
    assert report["clips"][0]["term_hits"] == {"Ома": True}
    assert report["rtf"] >= 0.0


def test_golden_uk_noise_clips_are_quiet_and_varied():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "golden_uk", Path(__file__).resolve().parents[1] / "scripts" / "golden_uk.py"
    )
    golden_uk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(golden_uk)
    clips = golden_uk.noise_clips()
    assert set(clips) == {"silence_01", "noise_01", "hum_01"}
    assert not clips["silence_01"].any()
    assert 0 < np.abs(clips["hum_01"]).max() < 0.1
    missing = golden_uk.missing_speech_clips(golden_uk.load_manifest(), root=Path("/nonexistent"))
    assert all(c["reference"] for c in missing)

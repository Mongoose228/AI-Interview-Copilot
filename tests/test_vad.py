import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest

from interview_copilot.models import AudioChunk
from interview_copilot.vad.silero import SileroVAD

# 32 ms frames: 8 voiced frames (256 ms) clear the default VAD_MIN_SPEECH_MS of 250.
_VOICED = 8


@pytest.fixture
def vad(mocker, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "silero_vad.onnx").write_bytes(b"fake")
    mocker.patch("interview_copilot.vad.silero.get_models_dir", return_value=models)
    mocker.patch("onnxruntime.InferenceSession")
    instance = SileroVAD()
    instance._vad_lib_available = True
    return instance


def test_vad_detection(vad):
    vad._infer = MagicMock()
    vad._infer.side_effect = [0.9] * _VOICED + [0.0] * (40 - _VOICED)

    chunk = AudioChunk(uuid.uuid4(), np.zeros((512 * 40, 2), dtype=np.float32), 16000, 2, 0.0)
    phrases = vad.process_chunk(chunk)

    assert len(phrases) == 1
    assert phrases[0].duration_s >= 0.25


def test_vad_preroll(vad):
    vad._infer = MagicMock()
    vad._infer.return_value = 0.0

    chunk = AudioChunk(uuid.uuid4(), np.zeros((512 * 10, 2), dtype=np.float32), 16000, 2, 0.0)
    vad.process_chunk(chunk)

    assert len(vad._preroll_buffer) > 0

    vad._infer.side_effect = [0.9, 0.0]
    chunk = AudioChunk(uuid.uuid4(), np.zeros((512 * 2, 2), dtype=np.float32), 16000, 2, 0.0)
    vad.process_chunk(chunk)

    assert len(vad._phrase_buffer) > 2


def test_vad_flush(vad):
    vad._infer = MagicMock()
    vad._infer.side_effect = [0.9] * _VOICED + [0.0] * (10 - _VOICED)

    chunk = AudioChunk(uuid.uuid4(), np.zeros((512 * 10, 2), dtype=np.float32), 16000, 2, 0.0)
    vad.process_chunk(chunk)

    assert vad._is_speaking

    phrase = vad.flush()
    assert phrase is not None
    assert phrase.duration_s >= 0.25
    assert phrase.is_final
    assert not vad._is_speaking


def test_preroll_cleared_after_speech_start(vad):
    vad._infer = MagicMock()

    vad._infer.return_value = 0.0
    chunk1 = AudioChunk(uuid.uuid4(), np.zeros((512 * 10, 2), dtype=np.float32), 16000, 2, 0.0)
    vad.process_chunk(chunk1)

    assert len(vad._preroll_buffer) > 0

    vad._infer.return_value = 0.9
    chunk2 = AudioChunk(uuid.uuid4(), np.zeros((512 * 1, 2), dtype=np.float32), 16000, 2, 0.0)
    vad.process_chunk(chunk2)

    assert len(vad._phrase_buffer) > 1
    assert len(vad._preroll_buffer) == 0


def test_fast_subsequent_speech(vad):
    vad._infer = MagicMock()

    vad._infer.side_effect = [0.9] * _VOICED + [0.0] * 50
    chunk = AudioChunk(uuid.uuid4(), np.zeros((512 * 20, 2), dtype=np.float32), 16000, 2, 0.0)
    phrases = vad.process_chunk(chunk)
    assert len(phrases) == 1

    vad._infer.side_effect = [0.9] * _VOICED + [0.0] * 50
    second_phrases = vad.process_chunk(chunk)
    assert len(second_phrases) == 1
    assert len(vad._preroll_buffer) <= vad._preroll_buffer.maxlen


def test_partial_snapshots_keep_stable_id_and_buffer(vad):
    vad._infer = MagicMock(return_value=0.9)
    first_audio = AudioChunk(
        uuid.uuid4(),
        np.zeros((512 * 25, 2), dtype=np.float32),
        16000,
        2,
        10.0,
    )
    vad.process_chunk(first_audio)

    buffer_size = len(vad._phrase_buffer)
    first = vad.get_partial_snapshot()
    assert first is not None
    assert not first.is_final
    assert first.revision == 1
    assert len(vad._phrase_buffer) == buffer_size
    assert vad.get_partial_snapshot() is None

    second_audio = AudioChunk(
        uuid.uuid4(),
        np.zeros((512 * 25, 2), dtype=np.float32),
        16000,
        2,
        10.8,
    )
    vad.process_chunk(second_audio)
    second = vad.get_partial_snapshot()
    assert second is not None
    assert second.id == first.id
    assert second.revision == 2
    assert second.duration_s > first.duration_s

    vad._infer = MagicMock(return_value=0.0)
    silence = AudioChunk(
        uuid.uuid4(),
        np.zeros((512 * 12, 2), dtype=np.float32),
        16000,
        2,
        11.2,
    )
    finals = vad.process_chunk(silence)
    assert len(finals) == 1
    assert finals[0].id == first.id
    assert finals[0].is_final
    assert finals[0].revision == 3


def test_flush_uses_same_id_as_partial(vad):
    vad._infer = MagicMock(return_value=0.9)
    chunk = AudioChunk(
        uuid.uuid4(),
        np.zeros((512 * 25, 2), dtype=np.float32),
        16000,
        2,
        20.0,
    )
    vad.process_chunk(chunk)
    partial = vad.get_partial_snapshot()
    final = vad.flush()

    assert partial is not None
    assert final is not None
    assert final.id == partial.id
    assert final.is_final
    assert final.revision == partial.revision + 1


def _feed(vad, probs):
    vad._infer = MagicMock(side_effect=list(probs))
    chunk = AudioChunk(
        uuid.uuid4(), np.zeros((512 * len(probs), 2), dtype=np.float32), 16000, 2, 0.0
    )
    return vad.process_chunk(chunk)


def test_short_blip_is_not_a_phrase(vad):
    """Pre-roll and trailing silence must not count towards VAD_MIN_SPEECH_MS."""
    assert _feed(vad, [0.0] * 10 + [0.9] + [0.0] * 30) == []
    assert not vad._is_speaking

    # Same for a blip that is still open when capture stops.
    _feed(vad, [0.9] + [0.0] * 5)
    assert vad._is_speaking
    assert vad.flush() is None


def test_no_partial_until_min_speech_reached(vad):
    """A phrase that may still be dropped as too short must not show a partial."""
    # Long enough in total (pre-roll + trailing silence) but only 96 ms voiced.
    _feed(vad, [0.0] * 4 + [0.9] * 3 + [0.0] * 5 + [0.9] + [0.0] * 5 + [0.9] + [0.0] * 5)
    assert vad._is_speaking
    assert vad.get_partial_snapshot() is None


def test_forced_split_keeps_short_tail_but_not_silence(vad, monkeypatch):
    monkeypatch.setattr("interview_copilot.vad.silero.config.VAD_MAX_PHRASE_SECONDS", 1)

    # Split fires after 32 voiced frames; 2 more voiced frames are the utterance's tail.
    with_tail = _feed(vad, [0.9] * 34 + [0.0] * 12)
    assert len(with_tail) == 2
    assert with_tail[0].id != with_tail[1].id

    vad.reset()
    only_silence_after_split = _feed(vad, [0.9] * 32 + [0.0] * 12)
    assert len(only_silence_after_split) == 1

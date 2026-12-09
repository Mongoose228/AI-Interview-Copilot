"""The soundcard package is imported lazily, and its noisy warning stays silenced."""

import sys
import types
import warnings

from interview_copilot.audio import soundcard_wasapi


def test_discontinuity_warning_is_silenced_after_lazy_import(monkeypatch):
    class SoundcardRuntimeWarning(RuntimeWarning):
        pass

    fake = types.ModuleType("soundcard")
    with warnings.catch_warnings(record=True) as caught:
        # Like soundcard.mediafoundation at import time: always show its warnings.
        warnings.simplefilter("always", SoundcardRuntimeWarning)
        monkeypatch.setitem(sys.modules, "soundcard", fake)

        assert soundcard_wasapi._soundcard() is fake
        warnings.warn("data discontinuity in recording", SoundcardRuntimeWarning, stacklevel=1)
        warnings.warn("something else", SoundcardRuntimeWarning, stacklevel=1)

    assert [str(w.message) for w in caught] == ["something else"]

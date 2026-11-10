"""Deepgram streaming message parsing (no network)."""

import json
import threading
import time
import uuid

import pytest

from interview_copilot.stt.base import SttError
from interview_copilot.stt.deepgram import DeepgramEngine


def test_deepgram_handle_results_interim_and_final():
    eng = DeepgramEngine(api_key="test-key")
    seen = []
    eng._on_transcript = seen.append
    eng._stream_phrase_id = uuid.uuid4()
    eng._stream_revision = 0
    eng._stream_speech_started = 1.0

    interim = {
        "type": "Results",
        "is_final": False,
        "channel": {"alternatives": [{"transcript": "hello", "confidence": 0.9}]},
    }
    eng._handle_message(json.dumps(interim))
    assert len(seen) == 1
    assert seen[0].text_en == "hello"
    assert seen[0].is_final is False

    final = {
        "type": "Results",
        "is_final": True,
        "speech_final": True,
        "channel": {
            "alternatives": [{"transcript": "hello world", "confidence": 0.95}]
        },
    }
    eng._handle_message(json.dumps(final))
    assert len(seen) == 2
    assert seen[1].is_final is True
    assert "world" in seen[1].text_en


def test_soniox_unavailable_without_key():
    from interview_copilot.stt.soniox import SonioxEngine

    eng = SonioxEngine(api_key=None)
    assert eng.is_available is False


# --- Stream health (fake WebSocketApp, no network) ---------------------------


class _AuthError(Exception):
    status_code = 401


def _fake_ws_app(monkeypatch, script):
    """Patch websocket.WebSocketApp; ``script(app, attempt)`` plays one run_forever()."""
    import websocket

    attempts = []

    class FakeApp:
        def __init__(self, url, header=None, on_open=None, on_message=None,
                     on_error=None, on_close=None):
            self.on_open, self.on_error = on_open, on_error
            self.closed = threading.Event()

        def run_forever(self, **_kwargs):
            attempts.append(self)
            script(self, len(attempts))

        def send(self, *_args):
            pass

        def close(self):
            self.closed.set()

    monkeypatch.setattr(websocket, "WebSocketApp", FakeApp)
    return attempts


def test_start_stream_raises_on_rejected_key(monkeypatch):
    def script(app, _attempt):
        app.on_error(app, _AuthError("Handshake status 401 Unauthorized"))

    attempts = _fake_ws_app(monkeypatch, script)
    eng = DeepgramEngine(api_key="bad-key")

    with pytest.raises(SttError, match="rejected the API key"):
        eng.start_stream(lambda t: None)

    assert len(attempts) == 1  # an auth failure is not retried
    assert eng._ws_thread is None and eng._keepalive_thread is None


def test_start_stream_raises_when_connection_times_out(monkeypatch):
    monkeypatch.setattr(
        "interview_copilot.stt.deepgram.config.NETWORK_CONNECT_TIMEOUT", 0.1
    )
    _fake_ws_app(monkeypatch, lambda app, _attempt: app.closed.wait(5))  # never opens
    eng = DeepgramEngine(api_key="k")

    started = time.monotonic()
    with pytest.raises(SttError, match="timed out"):
        eng.start_stream(lambda t: None)
    assert time.monotonic() - started < 3


def test_feed_audio_raises_once_stream_stays_down(monkeypatch):
    def script(app, attempt):
        if attempt == 1:
            app.on_open(app)  # connects, then the socket drops
        else:
            app.on_error(app, ConnectionRefusedError("network unreachable"))

    _fake_ws_app(monkeypatch, script)
    eng = DeepgramEngine(api_key="k")
    eng._RECONNECT_BASE_DELAY_S = 0.01
    eng._RECONNECT_MAX_DELAY_S = 0.02
    eng._STREAM_DOWN_LIMIT_S = 0.1

    eng.start_stream(lambda t: None)
    try:
        eng.feed_audio(b"\x00\x00")  # brief outage: audio is dropped silently
        time.sleep(0.3)
        with pytest.raises(SttError, match="down for"):
            eng.feed_audio(b"\x00\x00")
    finally:
        eng.close_stream()

    eng.feed_audio(b"\x00\x00")  # closed stream: no-op, no error

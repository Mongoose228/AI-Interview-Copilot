"""Optional Soniox STT via the async REST API (upload → transcribe → poll → fetch)."""

from __future__ import annotations

import threading
import time

import httpx
import numpy as np

from ..audio.dsp import float32_to_wav_bytes
from ..config import config
from ..logging_config import logger
from ..models import SpeechPhrase, Transcript
from .base import SttEngine, SttError

_BASE_URL = "https://api.soniox.com/v1"
_DEFAULT_MODEL = "stt-async-v6"
_POLL_INTERVAL_S = 0.25
_DONE_STATUSES = ("completed", "error")


class SonioxEngine(SttEngine):
    """
    Batch transcription of one phrase through Soniox's file-based REST API.

    Soniox has no synchronous "audio in, text out" endpoint: each phrase is
    uploaded as a WAV file, a transcription job is created for it and polled
    until it completes. That costs several round-trips per phrase, so expect
    more latency than the other backends. Real-time use needs their WebSocket
    API, which is not implemented here.
    """

    def __init__(self, api_key: str | None = None):
        self._api_key = api_key if api_key is not None else config.SONIOX_API_KEY
        self._model = self._resolve_model(config.SONIOX_MODEL)
        self._http: httpx.Client | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _resolve_model(name: str | None) -> str:
        name = (name or "").strip()
        if not name:
            return _DEFAULT_MODEL
        if "-rt-" in name:
            # Real-time models only work over the WebSocket API.
            logger.warning(
                f"SONIOX_MODEL={name} is a real-time model; "
                f"using {_DEFAULT_MODEL} for REST transcription"
            )
            return _DEFAULT_MODEL
        return name

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    def supports_streaming(self) -> bool:
        return False

    def reload_api_key(self) -> bool:
        new_key = config.SONIOX_API_KEY
        if new_key == self._api_key:
            return False
        self._api_key = new_key
        return True

    def _get_http_client(self) -> httpx.Client:
        # Reused across phrases to avoid a TCP+TLS handshake per request.
        with self._lock:
            if self._http is None:
                self._http = httpx.Client(
                    timeout=httpx.Timeout(
                        config.NETWORK_READ_TIMEOUT,
                        connect=config.NETWORK_CONNECT_TIMEOUT,
                    )
                )
            return self._http

    def transcribe(self, phrase: SpeechPhrase) -> Transcript:
        started = time.time()
        if not self.is_available:
            return self._empty(phrase, started)

        audio = np.asarray(phrase.audio_data, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        wav = float32_to_wav_bytes(audio)

        client = self._get_http_client()
        headers = {"Authorization": f"Bearer {self._api_key}"}
        file_id: str | None = None
        transcription_id: str | None = None
        try:
            file_id = self._request(
                client, "POST", "/files", headers,
                files={"file": ("phrase.wav", wav, "audio/wav")},
            )["id"]
            job = self._request(
                client, "POST", "/transcriptions", headers,
                json={
                    "model": self._model,
                    "file_id": file_id,
                    "language_hints": [config.stt_language],
                },
            )
            transcription_id = job["id"]
            job = self._wait_until_done(client, headers, job)
            if job.get("status") == "error":
                detail = job.get("error_message") or job.get("error_type") or "unknown error"
                raise SttError(f"Soniox transcription failed: {detail}")
            payload = self._request(
                client, "GET", f"/transcriptions/{transcription_id}/transcript", headers
            )
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            logger.error(f"Soniox transcription failed: {e}")
            raise SttError(f"Soniox transcription failed: {e}") from e
        finally:
            if file_id or transcription_id:
                # Off the STT thread: clean-up must not delay the transcript.
                threading.Thread(
                    target=self._cleanup,
                    args=(client, headers, transcription_id, file_id),
                    name="soniox-cleanup",
                    daemon=True,
                ).start()

        text = self._extract_text(payload)
        ended = time.time()
        return Transcript(
            phrase_id=phrase.id,
            text_en=text,
            language=config.stt_language,
            confidence=0.0,
            stt_duration_s=ended - started,
            speaker=getattr(phrase, "speaker", "interviewer"),
            stt_started_at=started,
            stt_ended_at=ended,
            is_final=phrase.is_final,
            revision=phrase.revision,
            speech_started_at=phrase.captured_at,
            speech_ended_at=phrase.vad_end_at,
            audio_duration_s=phrase.duration_s,
        )

    @staticmethod
    def _request(client: httpx.Client, method: str, path: str, headers: dict, **kwargs) -> dict:
        resp = client.request(method, f"{_BASE_URL}{path}", headers=headers, **kwargs)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise ValueError(f"unexpected Soniox response for {path}")
        return payload

    def _wait_until_done(self, client: httpx.Client, headers: dict, job: dict) -> dict:
        deadline = time.monotonic() + config.NETWORK_READ_TIMEOUT
        while job.get("status") not in _DONE_STATUSES:
            if time.monotonic() >= deadline:
                raise SttError("Soniox transcription timed out")
            time.sleep(_POLL_INTERVAL_S)
            job = self._request(client, "GET", f"/transcriptions/{job['id']}", headers)
        return job

    @staticmethod
    def _cleanup(
        client: httpx.Client,
        headers: dict,
        transcription_id: str | None,
        file_id: str | None,
    ) -> None:
        """Best-effort removal of the uploaded audio and its transcription."""
        # Transcription first: deleting a file a queued job still needs fails that job.
        for path in (
            f"/transcriptions/{transcription_id}" if transcription_id else None,
            f"/files/{file_id}" if file_id else None,
        ):
            if path is None:
                continue
            try:
                client.request("DELETE", f"{_BASE_URL}{path}", headers=headers)
            except httpx.HTTPError as e:
                logger.debug(f"Soniox cleanup of {path} failed: {e}")

    @staticmethod
    def _extract_text(payload: dict) -> str:
        if isinstance(payload.get("text"), str):
            return payload["text"].strip()
        parts = [
            str(t["text"])
            for t in payload.get("tokens") or []
            if isinstance(t, dict) and t.get("text")
        ]
        # Soniox tokens are sub-word pieces that carry their own spacing.
        return "".join(parts).strip()

    def _empty(self, phrase: SpeechPhrase, started: float) -> Transcript:
        return Transcript(
            phrase_id=phrase.id,
            text_en="",
            language=config.stt_language,
            confidence=0.0,
            stt_duration_s=time.time() - started,
            speaker=getattr(phrase, "speaker", "interviewer"),
            stt_started_at=started,
            stt_ended_at=time.time(),
            is_final=phrase.is_final,
            revision=phrase.revision,
            speech_started_at=phrase.captured_at,
            speech_ended_at=phrase.vad_end_at,
            audio_duration_s=phrase.duration_s,
        )

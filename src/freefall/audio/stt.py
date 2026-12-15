"""Pluggable speech-to-text. Specs:

  openai:<model>      OpenAI /v1/audio/transcriptions (e.g. gpt-4o-mini-transcribe)
  groq:<model>        any OpenAI-compatible transcription endpoint via base_urls
  fake:<text>         returns fixed text (tests)
"""
from __future__ import annotations

import asyncio
import io
import time
import wave
from dataclasses import dataclass
from typing import Callable, Protocol

import httpx

from ..config import Config, is_loopback, split_spec
from ..providers._http import client


class STT(Protocol):
    name: str

    async def transcribe(self, pcm: bytes, rate: int) -> str: ...


def pcm_to_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


class OpenAITranscription:
    def __init__(self, model: str, api_key: str | None, base_url: str, vendor: str = "openai"):
        self.model = model
        self.name = f"{vendor}:{model}"
        self._key = api_key
        self.base_url = base_url
        self.is_local = is_loopback(base_url or "")
        self.last_ms = 0.0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        if not self._key:
            raise RuntimeError(f"no API key for STT {self.name}")
        t0 = time.perf_counter()
        resp = await client(self.base_url).post(
            f"{self.base_url}/audio/transcriptions",
            headers={"authorization": f"Bearer {self._key}"},
            data={"model": self.model, "response_format": "json"},
            files={"file": ("audio.wav", pcm_to_wav(pcm, rate), "audio/wav")},
            timeout=httpx.Timeout(30.0),
        )
        self.last_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"STT HTTP {resp.status_code}: {resp.text[:200]}")
        return (resp.json().get("text") or "").strip()


class FakeSTT:
    is_local = True

    def __init__(self, text: str = ""):
        self.text = text
        self.name = "fake"
        self.calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls += 1
        # Partial transcripts grow with audio length, like a real recognizer.
        words = self.text.split()
        secs = len(pcm) / 2 / rate
        n = max(1, min(len(words), int(secs * 3)))
        return " ".join(words[:n])


@dataclass
class DecodeLoad:
    """What incremental decoding costs. Counts and times only, never text."""

    partials: int = 0
    finals: int = 0
    cancelled: int = 0  # partials dropped because a final or a stop came first
    failed: int = 0
    partial_audio_s: float = 0.0
    final_audio_s: float = 0.0
    busy_ms: float = 0.0  # time spent waiting on the recognizer


class RollingDecoder:
    """Partial and final decodes over one recognizer, one request at a time.

    A partial never queues: ask again later with newer audio. A final cancels
    the partial in flight. Cancelling drops our request, but a server that has
    already started may still finish that decode.
    Partials need a recognizer on this Mac. They would multiply remote uploads.
    """

    def __init__(self, stt: STT, rate: int):
        self.stt, self.rate = stt, rate
        self.partials = bool(getattr(stt, "is_local", False))
        self.load = DecodeLoad()
        self.last_ms = 0.0
        self._lock = asyncio.Lock()
        self._partial: asyncio.Task | None = None
        self._finals = 0

    def partial(self, pcm: bytes, done: Callable[[str | None], None]) -> bool:
        """Start a partial unless something is running. done gets the text, or None on failure."""
        if not self.partials or self._partial is not None or self._finals:
            return False
        self.load.partials += 1
        self.load.partial_audio_s += len(pcm) / 2 / self.rate
        self._partial = asyncio.get_running_loop().create_task(self._run_partial(pcm, done))
        return True

    async def _run_partial(self, pcm: bytes, done) -> None:
        try:
            async with self._lock:
                text = await self._decode(pcm)
        except Exception:
            self.load.failed += 1
            text = None
        if self._partial is asyncio.current_task():  # else dropped, even if the recognizer ignored the cancel
            self._partial = None
            done(text)

    def drop_partial(self) -> None:
        task, self._partial = self._partial, None
        if task is not None:
            self.load.cancelled += 1
            task.cancel()

    async def final(self, pcm: bytes) -> str:
        self._finals += 1
        self.drop_partial()
        try:
            async with self._lock:
                self.load.finals += 1
                self.load.final_audio_s += len(pcm) / 2 / self.rate
                return await self._decode(pcm)
        except Exception:
            self.load.failed += 1
            raise
        finally:
            self._finals -= 1

    async def _decode(self, pcm: bytes) -> str:
        t0 = time.perf_counter()
        try:
            return (await self.stt.transcribe(pcm, self.rate)).strip()
        finally:
            self.last_ms = (time.perf_counter() - t0) * 1000
            self.load.busy_ms += self.last_ms


def make_stt(spec: str, config: Config) -> STT:
    vendor, model = split_spec(spec)
    if vendor == "fake":
        return FakeSTT(model)
    if vendor in {"openai", "groq", "openai-compatible"}:
        return OpenAITranscription(model, config.api_key(vendor), config.base_url(vendor), vendor)
    raise ValueError(f"unknown STT {spec!r}")

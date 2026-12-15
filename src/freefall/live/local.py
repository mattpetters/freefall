"""Live mode on local models: nothing leaves the Mac.

    mic PCM -> energy VAD -> speech-to-text (`stt`, e.g. Parakeet on an MLX server)
            -> the planner model (`provider`, e.g. Qwen4 on llama.cpp) with the newest frame
               and the Live tools as OpenAI-style function calls
            -> tool calls back to the LiveAgent; the final reply as a caption

Spec: `local` (uses `provider`) or `local:<vendor:model>`. Each turn is one
request per tool round, so a new utterance interrupts the turn in progress.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncIterator, Sequence

from ..audio.stt import make_stt
from ..audio.vad import EnergyVAD
from ..config import split_spec
from ..providers._http import post_json
from ..providers.base import ProviderError
from ..types import Frame, ToolSpec
from .base import LiveEvent, Usage, resample_pcm16

RATE = 24_000
NOISE = re.compile(r"^\W*$|^\s*[\[(].*[\])]\s*$")  # "", "...", "[BLANK_AUDIO]", "(music)"
MAX_ROUNDS = 6
LOCAL_NOTE = """\nYour final reply is shown as a caption: one short plain sentence, no markdown. If speech is not meant for you, reply with nothing."""


class LocalLiveBackend:
    max_fps = 1.0
    audio_rate = RATE
    prefers_crops = False

    def __init__(self, planner: str, config, *, silence_ms: int | None = 300, chat=None, stt=None):
        self.vendor, self.model = split_spec(planner)
        if not self.model:
            raise ValueError(f"local Live needs a planner model, e.g. local:custom:qwen4 (got {planner!r})")
        self.name = f"local:{self.vendor}:{self.model}"
        self.grounder = planner  # finds elements on screen too, so no frame goes to a cloud grounder
        self.cfg = config
        self.url = config.base_url(self.vendor)
        self.key = config.api_key(self.vendor)
        self.extra = dict(getattr(config, "extra_body", None) or {})
        self.chat = chat or self._chat
        self.stt = stt or make_stt(config.stt, config)
        # Local speech-to-text is cheap, but a 300 ms pause cuts sentences in half.
        self.vad = EnergyVAD(rate=RATE, hangover_ms=max(silence_ms or 0, 600))
        self.q: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self.system = ""
        self.tools: list[dict] = []
        self.history: list[dict] = []
        self.frame: Frame | None = None
        self.turn: asyncio.Task | None = None
        self.jobs: set[asyncio.Task] = set()
        self.pending: dict[str, asyncio.Future] = {}
        self.calls = 0

    # ------------------------------------------------------------ LiveBackend
    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        if not self.url:
            raise ProviderError(f"no server address for {self.vendor}")
        self.system = system + LOCAL_NOTE
        self.tools = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                      for t in tools if t.name != "say"]  # the reply itself is the caption
        self._spawn(self._warm())

    async def _warm(self) -> None:
        """Load the speech model now: a cold one takes many seconds on the first sentence."""
        try:
            await self.stt.transcribe(b"\0" * RATE, RATE)
        except Exception as exc:
            await self._stt_failed(exc)

    async def _stt_failed(self, exc: Exception) -> None:
        await self.q.put(LiveEvent("error", text=f"speech-to-text: {type(exc).__name__}: {exc}"[:200]))
        await self.q.put(LiveEvent("transcript_out", text="The speech-to-text server is not answering."))
        await self.q.put(LiveEvent("turn_complete"))

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if rate != RATE:
            pcm = resample_pcm16(pcm, rate, RATE)
        for ev in self.vad.feed(pcm):
            if ev.kind == "start":
                await self.q.put(LiveEvent("activity", active=True))
            elif ev.kind == "end":
                await self.q.put(LiveEvent("activity", active=False))
                self._spawn(self._heard(ev.pcm))

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        self.frame = frame
        return True

    async def send_text(self, text: str) -> None:
        self._start_turn(text)

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        f = self.pending.pop(call_id, None)
        if f is not None and not f.done():
            f.set_result(result)

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            ev = await self.q.get()
            yield ev
            if ev.kind == "closed":
                return

    async def close(self) -> None:
        for t in [*self.jobs, *([self.turn] if self.turn else [])]:
            t.cancel()
        await self.q.put(LiveEvent("closed"))

    # --------------------------------------------------------------- internals
    def _spawn(self, coro) -> None:
        t = asyncio.get_running_loop().create_task(coro)
        self.jobs.add(t)
        t.add_done_callback(self.jobs.discard)

    async def _heard(self, pcm: bytes) -> None:
        try:
            text = (await self.stt.transcribe(pcm, RATE)).strip()
        except Exception as exc:
            await self._stt_failed(exc)
            return
        if NOISE.match(text):
            return
        await self.q.put(LiveEvent("transcript_in", text=text, final=True))
        self._start_turn(text)

    def _start_turn(self, text: str) -> None:
        if self.turn and not self.turn.done():
            self.turn.cancel()  # the user spoke again: barge-in
            self.q.put_nowait(LiveEvent("interrupted"))
        self.history.append({"role": "user", "content": text})
        self.turn = asyncio.get_running_loop().create_task(self._run_turn())

    def _messages(self) -> list[dict]:
        out = [{"role": "system", "content": self.system}, *self.history[-24:]]
        while out[1:] and out[1]["role"] == "tool":  # never start on an orphaned tool result
            out.pop(1)
        if self.frame is not None:
            note = f"The current screen ({self.frame.width}x{self.frame.height})."
            if out[-1]["role"] == "tool":  # else the model reads this as the request being made again
                note += " This is a screenshot after your tool calls, not a new request. If the request is done, reply now with one short sentence. Never repeat a call that worked."
            out.append({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": self.frame.data_url()}},
                {"type": "text", "text": note},
            ]})
        return out

    async def _chat(self, messages: list[dict], tools: list[dict]) -> dict:
        headers = {"content-type": "application/json"} | ({"authorization": f"Bearer {self.key}"} if self.key and self.key != "local" else {})
        payload = {"model": self.model, "messages": messages, "tools": tools, "max_tokens": 400, "temperature": 0.2} | self.extra
        return await post_json(f"{self.url}/chat/completions", headers=headers, payload=payload, base_url=self.url, timeout=60)

    async def _run_turn(self) -> None:
        drew = False
        try:
            for _ in range(MAX_ROUNDS):
                reply = await self.chat(self._messages(), self.tools)
                u = reply.get("usage") or {}
                await self.q.put(LiveEvent("usage", usage=Usage(in_text=int(u.get("prompt_tokens") or 0), out_text=int(u.get("completion_tokens") or 0))))
                msg = ((reply.get("choices") or [{}])[0].get("message")) or {}
                calls = msg.get("tool_calls") or []
                if not calls:
                    text = (msg.get("content") or "").strip()
                    self.history.append({"role": "assistant", "content": text})
                    if text:
                        await self.q.put(LiveEvent("transcript_out", text=text))
                    await self.q.put(LiveEvent("turn_complete"))
                    return
                # Our marks are hidden from capture, so the model cannot see that it drew them.
                only_draw = all((c.get("function") or {}).get("name") == "draw" for c in calls)
                if drew and only_draw:
                    break
                drew = drew or only_draw
                self.history.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
                for c in calls:
                    self.history.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": json.dumps(await self._call(c))})
            await self.q.put(LiveEvent("turn_complete"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.q.put(LiveEvent("error", text=f"{type(exc).__name__}: {exc}"[:200]))
            await self.q.put(LiveEvent("transcript_out", text="The local model did not answer."))
            await self.q.put(LiveEvent("turn_complete"))

    async def _call(self, c: dict) -> dict:
        self.calls += 1
        cid = c.get("id") or f"call_{self.calls}"
        fn = c.get("function") or {}
        try:
            args: Any = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            return {"ok": False, "error": "arguments were not JSON"}
        if not isinstance(args, dict):
            return {"ok": False, "error": "arguments must be an object"}
        fut = asyncio.get_running_loop().create_future()
        self.pending[cid] = fut
        await self.q.put(LiveEvent("tool_call", call_id=cid, name=fn.get("name", ""), args=args))
        try:
            return await asyncio.wait_for(fut, 90)
        except TimeoutError:
            return {"ok": False, "error": "tool timed out"}
        finally:
            self.pending.pop(cid, None)


def create(model: str, config, silence_ms: int | None = 300, **kw) -> LocalLiveBackend:
    return LocalLiveBackend(model or config.provider, config, silence_ms=silence_ms, **kw)

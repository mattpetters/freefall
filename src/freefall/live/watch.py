"""What the user asked Freefall to look or listen for, with `live_observer` or `live_playback` on.

    "tell me when the light turns red"  -> the observer is asked, once a second: is it true now
                                           that the light turns red? yes / no
    "mark it when the music starts"     -> the same. Either way the first yes draws a mark: a frame
                                           around the screen with those words, and a line of text
    "did the light turn red just now?"  -> answered from the answers of the last seconds

The question always has the same two answers, and holds the user's own words. Nothing here judges whether
one look can answer it: the model does, or says that it does not know.

An answer can draw a mark and show a notice, both on the screen: nothing is spoken. Nothing here can
send input: there is no path to `live_act`. Notices hold fixed text and the user's own words, never the model's.
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import re
import uuid
from dataclasses import dataclass

from . import contracts as c
from . import observer
from .acoustics import OnsetCue
from .fast_commands import LEAD, QUOTES
from .trace import TraceKind

YES, NO = "yes", "no"
WATCH_S = 300.0  # an unanswered request ends by itself
AFTER_S = 60.0  # how long it goes on after the notice, for "did it?"
PROBE_S = 5.0  # between two looks at whether the model server is up
MARK_COLOR, MARK_TTL_MS = "#ff6233", 12_000
OFF = ("off", "")


# ------------------------------------------------------------------ the user's words
# Three fixed forms. Every other sentence goes where it went before, to the planner. Do not add word lists
# that judge the statement: each one took ordinary sentences away from the planner, or lost clear requests.
@dataclass(frozen=True)
class Ask:
    kind: str  # "watch", "past" or "end"
    what: str = ""  # watch: the user's statement, word for word. past: the question, without "just now"
    listen: bool = False  # "listen for ...": the sound cue can do this without the observer


def _re(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I)


_WATCH = _re(r"^(?:(?:tell me|let me know|mark it|notify me) when|watch for|(?P<listen>listen for)) (?P<what>.+)$")
_END = _re(r"^(?:stop watching|stop listening|cancel (?:the )?watch|stop watch)\b")
_LATELY = _re(r"\b(?:just now|(?:a )?(?:few |couple of |couple |\w+ )?(?:seconds?|moments?) ago"
              r"|(?:in|during|over) the (?:last|past) (?:few |couple of |\w+ )?(?:seconds?|moments?))\b")
_QUESTION = _re(r"^(?:was|were|did|has|have) ")  # so "open the door just now" stays a command
_SMALL = {"the", "a", "an", "is", "are", "was", "were", "did", "has", "have", "been"}


def read(text: str) -> Ask | None:
    """A request to watch, its end, or a question about the last seconds. None: an ordinary request."""
    said = LEAD.sub("", " ".join(text.translate(QUOTES).split())).rstrip(" .,;:!?…")
    if _END.match(said):
        return Ask("end")
    if m := _WATCH.match(said):
        return Ask("watch", m["what"], bool(m["listen"]))
    rest, lately = _LATELY.subn("", said)
    rest = rest.strip(" ,")
    return Ask("past", rest) if lately and _QUESTION.match(rest) else None


def _words(text: str) -> set[str]:
    """The content words, without the endings that differ between "turns", "turned" and "turn"."""
    return {re.sub(r"(?:ing|ed|es|s|e)$", "", w) if len(w) > 3 else w
            for w in re.findall(r"[\w']+", text.lower()) if w not in _SMALL}


def same(asked: str, watched: str) -> bool:
    """Is every content word of the question in the watched statement?"""
    return set() < _words(asked) <= _words(watched)


# ------------------------------------------------------------------ one Live session
class Watch:
    """The observer, the sound cue and the app audio of one Live session. Use it on the event loop.

    It lives only while the screen history runs. `halt` is synchronous: nothing is looked at, heard
    or announced after it returns. `close` also waits until every task has ended.
    """

    def __init__(self, session) -> None:
        self.s = session
        self.clock = c.SessionMicros(session.clock)
        self.key = self.key_of(session)
        on = session.live_request.allowed
        self.observing = on[c.OBSERVER]
        self.seeing = OFF  # state of the observer, as reported to the app
        self.hearing = OFF  # state of the app audio
        if self.observing:
            self.seeing = ("starting", "") if session.cfg.live_observer_url and session.cfg.live_observer_model else (
                "unavailable", c.Reason.MISSING.value)
        if on[c.PLAYBACK]:
            self.hearing = ("starting", "") if c.CAP_PLAYBACK in session.capabilities else (
                "unavailable", c.Reason.UNSUPPORTED.value)
        self.cue = OnsetCue(session.id, self.clock)
        self.ask: Ask | None = None
        self.obs: observer.Observer | None = None
        self.cut = False  # did `halt` end a request of the user?
        self._numbers = itertools.count(1)
        self._first: int | None = None  # number of the first answer to this question
        self._told = False
        self._failed = 0
        self._playback_id = ""
        self._timer: asyncio.TimerHandle | None = None
        self._pump: asyncio.Task | None = None
        self._probe: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self._halted = False

    @staticmethod
    def key_of(session) -> tuple:
        """The settings it was made for. Other ones need a new one."""
        r = session.live_request
        return r.allowed[c.OBSERVER], r.allowed[c.PLAYBACK], r.playback_app

    def states(self) -> dict[str, tuple[str, str]]:
        return {name: state for name, state in ((c.OBSERVER, self.seeing), (c.PLAYBACK, self.hearing)) if state != OFF}

    # -------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        if self.seeing[0] == "starting":
            try:
                transport = observer.LoopbackTransport(self.s.cfg.live_observer_url, self.s.cfg.live_observer_model)
            except ValueError:  # not on this Mac
                self.seeing = ("unavailable", c.Reason.PRIVACY.value)
            else:
                self._probe = self._task(self._look_for_server(transport))
        if self.hearing[0] == "starting":
            await self._listen()

    async def _listen(self) -> None:
        """Ask the app for the sound of its target."""
        self.hearing, self._playback_id = ("starting", ""), uuid.uuid4().hex
        await self.s.emit("live.playback", id=self._playback_id, on=True, app=self.s.live_request.playback_app)

    def halt(self) -> None:
        self._halted = True
        self.cut = self.drop() or self.cut
        self.hearing = self.seeing = OFF
        if self._probe:
            self._probe.cancel()

    async def close(self) -> None:
        self.halt()
        if self._playback_id:
            with contextlib.suppress(Exception):  # a closed connection: the app stops by itself
                await self.s.emit("live.playback", id=self._playback_id, on=False)
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def _task(self, work) -> asyncio.Task:
        t = asyncio.create_task(work)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    def drop(self) -> bool:
        """End the user's request now. True if there was one that had not been answered."""
        open_, self.ask = self.ask is not None and not self._told, None
        if self._timer:
            self._timer.cancel()
            self._timer = None
        self.cue.disarm()
        self._retire()
        return open_

    def _retire(self) -> None:
        obs, self.obs = self.obs, None
        if self._pump:
            self._pump.cancel()
            self._pump = None
        if obs:
            obs.pause()  # at once. Closing only waits for what that cancelled
            self._task(obs.close())

    def forget(self) -> None:
        """The memory was cleared. Drop all media and answers, and go on with what comes next."""
        if self.obs:
            self.obs.pause()
            self.obs.resume()
        if self.cue.armed:
            self._arm()

    # ------------------------------------------------------------------ media
    def see(self, ref: c.FrameRef, jpeg: bytes) -> None:
        """One frame that the privacy guard admitted."""
        if self.obs:
            self.obs.offer_frame(ref, jpeg)

    def hear(self, ref: c.AudioRef, pcm: bytes) -> None:
        """Microphone sound. The observer takes it only if that is its source."""
        if self.obs:
            self.obs.offer_audio(ref, pcm)

    def play(self, pcm: bytes, ts: float, seq: int) -> None:
        """App audio. It goes to the observer and the sound cue, and nowhere else."""
        if self.hearing[0] not in ("starting", "on") or self.s.history is None:
            return
        for item in self.s.history.playback(seq, len(pcm) // 2, ts, self.clock.now_us()):
            if isinstance(item, c.Loss):
                self.s.trace(TraceKind.DROP, item)
                continue
            if self.obs:
                self.obs.offer_audio(item, pcm)
            for heard in self.cue.feed(item, pcm):
                self.s.trace(TraceKind.LOOKUP, heard)
                self._told = True
                self._end_in(AFTER_S)
                self._task(self._tell(heard))

    async def playback_state(self, data: dict) -> None:
        """The app started or ended the capture of the target's sound."""
        if self._halted or not self._playback_id or data.get("id") != self._playback_id:
            return
        before = self.hearing
        if data.get("state") == "on":
            self.hearing = ("on", "")
        else:
            why = {"targetLost": c.Reason.TARGET_CHANGED, "permissionDenied": c.Reason.PRIVACY,
                   "notAllowed": c.Reason.PRIVACY, "ownApp": c.Reason.PRIVACY,
                   "notCapturable": c.Reason.UNAVAILABLE}.get(data.get("reason"), c.Reason.ERROR)
            self.hearing = ("unavailable", why.value)
        if self.hearing == before:
            return
        lost = self.cue.armed and self.hearing[0] != "on"
        if lost:
            self.drop()
        elif self.obs:
            self._open()  # the other source
        await self.s.report_settings()
        if lost:
            await self.s.live._notice("I can no longer hear the app, so I stopped listening for that.")

    # --------------------------------------------------------------- requests
    async def request(self, speech: c.SpeechUpdate) -> bool:
        """Handle a finished request that is about watching. False: it is not, or nothing here can do it."""
        ask, agent = read(speech.text), self.s.live
        if ask is None or not speech.complete:
            return False
        if ask.kind == "watch":
            if not self.observing and not (ask.listen and self.hearing[0] == "on"):
                return False
        elif self.ask is None:
            return False  # nothing is watched, so it is about something else
        elif ask.kind == "past" and not (self.observing and same(ask.what, self.ask.what)):
            return False
        if ask.kind == "end":
            self.drop()
            reply = "I stopped watching."
        elif speech.text in agent.backend.doubtful:
            reply = "Was that for me? Please ask again."
        elif ask.kind == "past":
            reply = self._answer()
        else:
            if self._playback_id and self.hearing[0] == "unavailable":
                await self._listen()  # perhaps the app runs again
            reply = self._begin(ask)
        await agent._heard_request(speech)
        await agent._notice(reply)
        return True

    def _begin(self, ask: Ask) -> str:
        up = self.seeing[0] in ("on", "degraded")
        if not up and not (ask.listen and self.hearing[0] == "on"):
            return "The observer's model server is not answering, so I can't watch for that."
        self.drop()
        self.ask, self._first, self._told, self._failed = ask, None, False, 0
        self._end_in(WATCH_S)
        if up:
            self._open()
            return f"I'm watching for this: {ask.what}. I'll mark it. I look once a second, for {WATCH_S / 60:.0f} minutes."
        self._arm()
        return f"I'll mark the next sudden sound from the app. I can't tell what kind of sound it is."

    def _open(self) -> None:
        """Ask the observer about the current request, with the sound that there is now."""
        self._retire()
        s, cfg = self.s, self.s.cfg
        self.obs = observer.create(
            s.live_request.allowed, cfg.live_observer_url, cfg.live_observer_model, self.clock, s.id,
            f"Is this true now: {self.ask.what}?", [YES, NO],
            audio=c.Source.PLAYBACK if self.hearing[0] == "on" else c.Source.MIC,
            ttl_us=s.history.timeline.horizon_us, memory_short=observer.memory_is_short, numbers=self._numbers)
        self._pump = self._task(self._read(self.obs))

    def _arm(self) -> None:
        self.cue.arm("onset", self.clock.now_us() + round(WATCH_S * 1e6))

    def _end_in(self, seconds: float) -> None:
        if self._timer:
            self._timer.cancel()
        self._timer = asyncio.get_running_loop().call_later(seconds, self._expired)

    def _expired(self) -> None:
        if self.drop():
            self._task(self.s.live._notice("I stopped watching, because it did not happen. Ask again if you still need it."))

    def _answer(self) -> str:
        line = self.s.history.timeline
        seen = [e for e in line.recent(line.horizon_us) if isinstance(e, c.Evidence)
                and e.header.source is c.Source.OBSERVER and self._first is not None and e.header.seq >= self._first]
        yes = [e for e in seen if e.value == YES]
        if yes:
            return f"It looked like that {self._ago(yes[-1]) or 'just now'}: {self.ask.what}."
        if seen:
            return (f"I did not see this: {self.ask.what}. I looked {len(seen)} time{'s' if len(seen) > 1 else ''} in the last "
                    f"{line.horizon_us // 1_000_000} seconds, so I can miss something short.")
        return "I can't tell. I have no clear answer for the last few seconds."

    # ---------------------------------------------------------------- answers
    async def _read(self, obs: observer.Observer) -> None:
        async for item in obs.observations():
            if isinstance(item, c.Loss):
                self.s.trace(TraceKind.DROP, item)
                continue
            self.s.trace(TraceKind.LOOKUP, item, route="observer")
            if isinstance(item, c.Evidence):
                self.s.history.timeline.add(item)
                self._first = item.header.seq if self._first is None else self._first
                if item.value == YES and not self._told:
                    self._told = True
                    self._end_in(AFTER_S)
                    await self._tell(item)
            await self._judge(item)

    async def _tell(self, seen: c.Evidence) -> None:
        """The only two things that an answer or a sound can cause."""
        ask, agent, frame = self.ask, self.s.live, self.s.ring.newest()
        if ask is None or agent is None:
            return
        what = ("there was a sudden sound" if seen.header.source is c.Source.ACOUSTIC else ask.what)
        ago = self._ago(seen)
        with contextlib.suppress(Exception):  # the connection may be closing
            if frame is not None:  # the observer cannot say where, so the mark is around all of it
                await self.s.emit("ink.draw", shape="box", color=MARK_COLOR, ttl_ms=MARK_TTL_MS, params={
                    "x": 4.0, "y": 4.0, "w": frame.width - 8.0, "h": frame.height - 8.0, "text": what[:60]})
            await agent._notice(f"It looks like this{' ' + ago if ago else ' now'}: {what}.")

    def _ago(self, seen: c.Evidence) -> str:
        s = round((self.clock.now_us() - seen.header.span.end_us) / 1e6)
        return f"about {s} seconds ago" if s >= 2 else ""

    # ----------------------------------------------------------------- health
    async def _look_for_server(self, transport) -> None:
        """While nothing is being watched, look now and then whether the server is up."""
        try:
            while True:
                if self.obs is None:
                    up = False
                    with contextlib.suppress(Exception):
                        async with asyncio.timeout(2):
                            up = await transport.ready()
                    if self.obs is None:
                        await self._seeing(("on", "") if up else ("unavailable", c.Reason.UNAVAILABLE.value))
                await asyncio.sleep(PROBE_S)
        finally:
            await transport.close()

    async def _judge(self, item: c.Evidence | c.Abstention) -> None:
        why = getattr(item, "reason", c.Reason.LOW_CONFIDENCE)
        if why is c.Reason.MISSING:
            return  # no frame: says nothing about the server
        if why is c.Reason.LOW_CONFIDENCE:
            self._failed = 0
            await self._seeing(("on", ""))
            return
        self._failed += 1
        await self._seeing(("degraded", (c.Reason.TIMEOUT if why is c.Reason.EXPIRED else why).value))
        if self._failed == 3 and not self._told:
            with contextlib.suppress(Exception):
                await self.s.live._notice("The observer is not answering, so I may miss it. I keep trying.")

    async def _seeing(self, now: tuple[str, str]) -> None:
        if now != self.seeing and not self._halted:
            self.seeing = now
            with contextlib.suppress(Exception):
                await self.s.report_settings()

"""What the user asked Freefall to look or listen for, with `live_observer` or `live_playback` on.

    "tell me when the light turns red"  -> the observer is asked, once a second: is it true now
                                           that "the light is red"? yes / no
    "mark it when the music starts"     -> the same. Either way the first yes draws a mark: a frame
                                           around the screen with those words, and a line of text
    "did the light turn red just now?"  -> answered from the answers of the last seconds

The question always has the same two answers. `read` makes the statement from the user's words with
a closed list of verbs. What does not fit is refused aloud, never guessed.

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
from .fast_commands import LEAD, QUOTES, TRAIL
from .trace import TraceKind

YES, NO = "yes", "no"
WATCH_S = 300.0  # an unanswered request ends by itself
AFTER_S = 60.0  # how long it goes on after the notice, for "did it?"
PROBE_S = 5.0  # between two looks at whether the model server is up
MARK_COLOR, MARK_TTL_MS = "#ff6233", 12_000
OFF = ("off", "")


# ------------------------------------------------------------------ the user's words
# One rule for every list below: what the planner got before, it still gets, unless the sentence clearly
# asks to watch for something or is about what was seen or heard. A wrong grab costs more than a miss.
@dataclass(frozen=True)
class Ask:
    kind: str  # "watch", "past", "end", or "unfit": no yes/no question can be made of it
    what: str = ""  # watch: the statement. past: the words after "did" or "was". end: what to stop watching
    lately: bool = False  # past: it names the last seconds, so only the observer could know


def _re(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I)


_TELL = r"(?:tell me|let me know|notify me|alert me|warn me)"
_MARK = r"mark(?: (?:it|this|that|(?:the|this|that) (?:moment|time)))?"
_DO = rf"(?:{_TELL}|{_MARK})"
_WHEN = r"(?:when|once|as soon as)"
_WATCH = _re(rf"^{_DO} {_WHEN} (?P<what>.+)$")
_WATCH_LAST = _re(rf"^{_WHEN} (?P<what>.+?),? (?:then )?(?:please )?{_DO}$")
_END = _re(r"^(?:stop|quit|cancel) (?:the watch|(?P<bare>watching)|(?:watching|looking|listening)(?: (?:for )?(?P<what>.+))?)$")
_LATELY = (r"(?:just now|(?:a )?(?:few |couple of |couple |\w+ )?(?:seconds?|moments?) ago"
           r"|(?:in|during|over) the (?:last|past) (?:few |couple of |\w+ )?(?:seconds?|moments?))")
_LATELY_LAST, _LATELY_FIRST = _re(rf"[\s,]+{_LATELY}$"), _re(rf"^{_LATELY}[\s,]+")
_YES_NO = _re(r"^(?:was|were|did|has|have) (?P<what>.+)$")
# About what was seen or heard. "Why ..." is for the planner.
_OPEN = _re(r"^(?:what|which|who|where|when|how (?:many|much|long|often))\b")
# About what Freefall or the user did, so for the planner.
_OWN = _re(r"\b(?:i|me|you|your|we|us|my|our|freefall)\b")
_OWN_WATCH = _re(r"\b(?:i|me|you|your|we|us|freefall)\b")  # "tell me when my download finishes" is a watch request
_SENSE = _re(r"^you (?:see|notice|hear) ")
# "Tell me when the meeting is", "... when the song was released", "... when the war ended": asks for a time.
_NAMED = r"(?<!\bthe )(?<!\ba )(?<!\ban )"  # "the lower light", "the closed sign": the word only says which thing
_TIME = _re(r"\b(?:is|are)$|\b(?:was|were|did|does|do|will|would|should)\b"
            rf"|^(?!.*\b(?:is|are|has|have|says?|shows?|reads?|contains?)\b).*{_NAMED}\b(?:turned|appeared|disappeared|went|came"
            r"|popped|showed|started|began|stopped|ended|played|finished|loaded|opened|closed|became|got|changed)\b")
_THAT = _re(r"^(?:(?:it|that)(?: happen(?:ed)?)?|you (?:see|hear|seen|heard|notice) (?:it|that))$")

# One look shows one second. It shows no change, count, order or duration, and several conditions
# or a second step are not one question.
_UNFIT = _re(r"[;:!?]|, |\b(?:and|or|then|but|if|unless|while|until|after|before|again|twice|times|every|each|another"
             r"|seconds?|minutes?|hours?|different|than|moving|blinking|flashing|scrolling)\b"
             # A comparison, but not the name of a thing or a text on the screen: "the page says Better luck".
             rf"|{_NAMED}(?<!\bsay )(?<!\bsays )(?<!\bshow )(?<!\bshows )(?<!\bread )(?<!\breads )(?<!\bcontains )"
             r"\b(?:more|less|fewer|better|worse|louder|quieter|softer|bigger|larger|smaller|brighter|darker|lighter|higher"
             r"|lower|longer|shorter|taller|wider|narrower|faster|slower|closer|nearer|stronger|weaker|warmer|hotter|cooler"
             r"|colder)\b")
_VAGUE = _re(r"^(?:it|this|that|they|these|those|he|she|something|anything|everything|nothing|what|to)\b")
_SOUND = r"(?:music|song|sound|audio|noise|beat|beep|click|tone|tune|track)"
_SUBJECT = r"(?P<s>(?:the|an?|my|this|that|any|some) \S+(?: \S+)*?|(?!(?:the|an?|my|this|that|any|some) )\S+(?: \S+)*?)"
# (the verb as spoken, the state that a single look can show)
_STATES = [(_re(rf"^{_SUBJECT} (?P<v>{verb})$"), state) for verb, state in (
    (r"disappear(?:s|ed)?|(?:goes|go|went) away|(?:is|are) gone", "{be} not visible"),
    # Already a statement. Before the verbs of change: "the download is finished" is not "finished".
    (r"(?P<r>(?:is|are|has|have|says?|shows?(?! up$)|reads?|contains?) .+)", "{r}"),
    (r"appear(?:s|ed)?|(?:shows?|showed|pops?|popped|comes?|came) up", "{be} visible"),
    (r"(?:starts?|started|begins?|began|begun)(?: (?:to play|playing))?", "started"),
    (r"(?:stops?|stopped|ends?|ended)(?: playing)?", "stopped"),
    (r"(?:starts?|started|begins?|began) (?P<r>\w+ing\b.*)", "{be} {r}"),
    (r"plays?|played", "{be} playing"),
    (r"finish(?:es|ed)?", "{have} finished"), (r"loads?|loaded", "{have} loaded"),
    (r"opens?|opened", "{be} open"), (r"closes?|closed", "{be} closed"),
    (r"(?:turns?|turned|goes|go|went|becomes?|became|gets?|got|changes? (?:in)?to|changed (?:in)?to) (?P<r>.+)", "{be} {r}"))]
_PLURAL = _re(r"^(?:turn|go|become|get|change|start|begin|stop|end|finish|load|open|close|play|appear|disappear|show|pop|come|are)\b")
_ONSET = _re(rf"^(?:(?:the|an?|any|some) )?(?:loud |next )?{_SOUND} (?:is playing|can be heard)$")
_SMALL = {"the", "a", "an", "any", "some", "is", "are", "was", "were", "be", "been", "has", "have", "can", "there"}


def state(said: str, *, one: bool = False) -> str | None:
    """The statement to check on one look: "the light turns red" -> "the light is red". None: there is none."""
    if _UNFIT.search(said) or _VAGUE.match(said) or len(said) > 120:
        return None
    for pattern, form in _STATES:
        m = pattern.match(said)
        if m is None:
            continue
        sound = re.search(rf"\b{_SOUND}$", m["s"], re.I)
        if form in ("started", "stopped"):
            form = {"started": "{be} playing", "stopped": "{be} not playing"}[form] if sound else "{have} " + form
        many = not one and bool(_PLURAL.match(m["v"]))
        rest = m["r"] if "r" in pattern.groupindex else ""
        return f"{m['s']} {form.format(be='are' if many else 'is', have='have' if many else 'has', r=rest)}"
    return None


def _statement(said: str) -> str | None:
    """`state`, also for "you see ..." and "you hear ..."."""
    m = re.match(r"^you (see|notice|hear) (.+)$", said, re.I)
    if m is None:
        return state(said)
    what = m[2]
    if _UNFIT.search(what) or _VAGUE.match(what) or len(what) > 120:
        return None
    if found := state(what, one=True):  # "you hear the music start"
        return found
    if m[1].lower() != "hear":
        return f"{what} is visible"
    return f"{what} is playing" if re.search(rf"\b{_SOUND}$", what, re.I) else f"{what} can be heard"


def read(text: str) -> Ask | None:
    """What the user wants watched, or asks about the last seconds. None: an ordinary request."""
    heard = " ".join(text.translate(QUOTES).replace('"', " ").split())
    said = TRAIL.sub("", LEAD.sub("", heard))
    if m := _END.match(said):
        return Ask("end", "" if m["bare"] else m["what"] or "it")
    if m := _WATCH.match(said) or _WATCH_LAST.match(said):
        what = re.sub(r"\bthere's\b", "there is", m["what"], flags=re.I)
        if _OWN_WATCH.search(_SENSE.sub("", what)) or _TIME.search(what):
            return None  # "tell me when you're done" is about Freefall's own work
        found = _statement(what)
        return Ask("watch", found) if found else Ask("unfit")
    rest = _LATELY_FIRST.sub("", _LATELY_LAST.sub("", said))
    lately = rest != said
    m = _YES_NO.match(rest)
    if _OWN.search(rest) and not (m and _THAT.match(m["what"])):
        return None  # "did your click work just now?"
    if m:
        return Ask("past", m["what"], lately=lately)
    return Ask("unfit", lately=True) if lately and _OPEN.match(rest) else None


def _key(text: str) -> tuple[str, ...]:
    return tuple(w for w in re.findall(r"[\w']+", text.lower()) if w not in _SMALL)


def same(asked: str, watched: str) -> bool:
    """Is "the light turn red" (after "did") about the statement "the light is red"?"""
    if _THAT.match(asked):
        return True
    said = {_key(asked)} | ({_key(s)} if (s := _statement(asked)) else set())
    return _key(watched) in said


def about(thing: str, watched: str) -> bool:
    """Does "stop looking for (thing)" mean the statement that is watched?"""
    thing = re.sub(r"\bto\b ?", "", thing)  # "the light to turn red"
    return same(thing, watched) or set() < set(_key(thing)) <= set(_key(watched))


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
        if ask.kind == "end" and ask.what and not (self.ask and about(ask.what, self.ask.what)):
            return False  # "stop looking for the Save button", while the light is watched or nothing is
        if ask.kind == "end":
            had = self.ask is not None
            self.drop()
            reply = "I stopped watching." if had else "I'm not watching for anything."
        elif ask.kind == "watch" and not self.observing and not (self.hearing[0] == "on" and _ONSET.match(ask.what)):
            return False
        elif ask.kind != "watch" and not self.observing:
            return False
        elif ask.kind == "past" and not (ask.lately or self.ask and same(ask.what, self.ask.what)):
            return False  # about something else, perhaps the screen as it is now
        elif speech.text in agent.backend.doubtful:
            reply = "Was that for me? Please ask again."
        elif ask.kind == "past":
            reply = self._answer(ask)
        elif ask.kind == "unfit" and ask.lately:
            reply = ("I can't answer that about the last few seconds. I can only say whether something "
                     "that I was watching for was so.")
        elif ask.kind == "unfit":
            reply = ("I can't watch for that. I need one thing that a single look can show, "
                     "such as: tell me when the light turns red.")
        else:
            if self._playback_id and self.hearing[0] == "unavailable":
                await self._listen()  # perhaps the app runs again
            reply = self._begin(ask)
        await agent._heard_request(speech)
        await agent._notice(reply)
        return True

    def _begin(self, ask: Ask) -> str:
        up = self.seeing[0] in ("on", "degraded")
        if not up and not (self.hearing[0] == "on" and _ONSET.match(ask.what)):
            return "The observer's model server is not answering, so I can't watch for that."
        self.drop()
        self.ask, self._first, self._told, self._failed = ask, None, False, 0
        self._end_in(WATCH_S)
        if up:
            self._open()
            return f"I'll mark it when it looks like this: {ask.what}. I look once a second, for {WATCH_S / 60:.0f} minutes."
        self._arm()
        return f"I'll mark the next sudden sound from the app. I can't tell what kind of sound it is."

    def _open(self) -> None:
        """Ask the observer about the current request, with the sound that there is now."""
        self._retire()
        s, cfg = self.s, self.s.cfg
        self.obs = observer.create(
            s.live_request.allowed, cfg.live_observer_url, cfg.live_observer_model, self.clock, s.id,
            f'Is this true now? "{self.ask.what}"', [YES, NO],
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

    def _answer(self, ask: Ask) -> str:
        if self.ask is None or not same(ask.what, self.ask.what):
            return "I wasn't watching for that, so I can't tell. First say, for example: tell me when the light turns red."
        line = self.s.history.timeline
        seen = [e for e in line.recent(line.horizon_us) if isinstance(e, c.Evidence)
                and e.header.source is c.Source.OBSERVER and self._first is not None and e.header.seq >= self._first]
        yes = [e for e in seen if e.value == YES]
        if yes:
            return f"It looked like that {self._ago(yes[-1]) or 'just now'}: {self.ask.what}."
        if seen:
            return (f"Not that I saw. I looked {len(seen)} time{'s' if len(seen) > 1 else ''} in the last "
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

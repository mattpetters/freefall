"""Incremental speech for Live: provisional text while the user talks, a short wait
after complete commands, and an immediate pause when the user may be interrupting.
Implements contracts.SpeechStream.

    PCM -> energy VAD -> partial decodes (one at a time, last window_s only)
                      -> SpeechUpdate provisional / stable   read-only preparation
                      -> SpeechUpdate final                  the only one that may authorize input
                      -> SpeechUpdate cancelled              nothing to do
        a voice starts -> Interruption suspected             pause dispatch
                      -> dismissed (resume) or confirmed (older work is dead)

Events are queued, so do not rely on them for the last check before input. Read
"paused" and "generation" there: both change the moment the audio says so.
A spoken stop needs no planner.

Raw speech is never logged here. Outcomes, delays and decode load hold no text.
"""
from __future__ import annotations

import asyncio
import re
from collections import Counter, deque
from dataclasses import dataclass
from time import perf_counter
from typing import AsyncIterator, Awaitable, Callable

from ..audio.stt import STT, RollingDecoder
from ..audio.vad import EnergyVAD, VADEvent
from .contracts import (MEDIA_RATE, AudioRef, Clock, ContractError, Header, IntentKind, Interruption, InterruptKind,
                        InterruptState, Loss, LossReason, Source, Span, SpeechState, SpeechUpdate)
from .fast_commands import LEAD, NUMBERS, request

NOISE = re.compile(r"^\W*$|^\s*[\[(].*[\])]\s*$")  # "", "...", "[BLANK_AUDIO]", "(music)"
NOISE_S = 1.5  # this much sound without a word is noise, not a slow start
MAX_WAITING = 3  # ended utterances not yet understood
MAX_EVENTS = 256  # unread events, over a minute of constant talk
MAX_TEXT = 4000  # contract limit. Twenty seconds of speech is far shorter.

_STOP = r"(?:stop|halt|abort|cancel|never ?mind)(?: (?:stop|it|that|this|now|right now|please|everything|scrolling|(?:the|this|that) task))*"
_HOLD = r"(?:wait|hold on|hang on)(?: (?:just )?(?:a|one) (?:second|sec|minute|moment))?"
# Each word fits in one place only, so a long run of them cannot make the match slow.
_WHOLE_STOP = re.compile(rf"(?:(?:ok|okay|hey|oh|please|no|actually|free ?fall|{_HOLD}) )*(?:{_STOP}(?: {_HOLD})*|{_HOLD})(?: please)?")
_ENDS_IN_HOLD = re.compile(rf"(?:.* )?{_HOLD}(?: please)?")
_ACTUALLY_STOP = re.compile(rf".*\b(?:actually|{_HOLD}) {_STOP}")
_TARGET_THEN_STOP = re.compile(rf"(.+?) (?:{_STOP}|{_HOLD})(?: please)?")
_ENDS_IN_STOP = re.compile(rf"(?:.* )?{_STOP}")
# "Click no cancel" without punctuation: a retraction or a button name? "With no stop" is clear.
_MAYBE_STOP = re.compile(rf".*\b(?<!with )(?<!is )(?<!has )(?<!have )(?<!want )(?<!there's )no {_STOP}")
_BREAK = re.compile(r"((?:[,.!?;:…–—]|\s-+\s|--)+)")
# Reversible commands that nothing needs to follow. "Open Google" or "search for" can
# still grow, and closing or deleting deserves the long wait, so neither belongs here.
_AMOUNT = r"(?: (?:a bit|a little|a little bit|more|again))*"
_COMPLETE = re.compile(
    rf"(?:please )?(?:(?:scroll|page) (?:up|down){_AMOUNT}|scroll (?:left|right){_AMOUNT}|zoom (?:in|out){_AMOUNT}"
    rf"|go (?:back|forward)|(?:next|previous) (?:tab|page)|pause|resume|mute|unmute"
    rf"|volume (?:up|down)|turn it (?:up|down){_AMOUNT})(?: please)?")
# A scroll with any amount and no place: all that may come before a stop, and all that only adds to
# a scroll already sent.
_SCROLL_BY = re.compile(r"(?:please )?(?:scroll|page) (?:up|down|left|right)(?: (?:a|bit|little|lot|tiny|few|couple|of|lines?"
                        rf"|just|quite|some|much|even|more|again|slightly|further|please|\d+|{'|'.join(NUMBERS)}))*")
# A mark that ends in one of these nouns closes early: "circle the Save" may still grow into
# "Save draft button". "tab", "menu", "bar" and "box" can grow too ("tab bar", "menu item").
_MARK_NOUNS = {"button", "link", "field", "checkbox"}
_MORE = re.compile(r"(?:[,;:…–—-]|\.\.)\s*$")


def _words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.lower().replace("’", "'")))


def is_stop(text: str) -> bool:
    """The whole utterance is a stop ("stop", "no wait, stop it"), unlike "stop the music"."""
    return _WHOLE_STOP.fullmatch(_words(text)) is not None


def retracts(text: str) -> bool:
    """The utterance takes itself back: "scroll... actually stop", "scroll down, no, stop".

    "No" and "wait" need a break in the transcript. "A route with no stop" is a request, and
    so is "a route, no stop".
    """
    if text.rstrip().endswith("?"):
        return False
    if _ACTUALLY_STOP.fullmatch(_words(text)) or _command_then_stop(_words(text)):
        return True
    parts = _BREAK.split(text)  # clause, break, clause, ...
    for i in range(2, len(parts), 2):
        rest = _words(" ".join(parts[i::2]))
        if _WHOLE_STOP.fullmatch(rest) and (parts[i - 1].strip() != "," or rest.startswith("wait ") or "no" not in rest.split()
                                            or _words(parts[i - 2]).split(" ")[-1] in {"no", "wait"}):
            return True
    return False


def _command_then_stop(words: str) -> bool:
    """"Okay scroll down a lot stop", "scroll down no stop": no break, so only a whole command may come
    before the stop. A scroll with a place is left out: "... in the bus stop"."""
    heads = (LEAD.sub("", words[:gap.start()]).removesuffix(" no") for gap in re.finditer(rf" (?=(?:{_STOP}|{_HOLD})(?: please)?$)", words))
    return any(_COMPLETE.fullmatch(h) or _SCROLL_BY.fullmatch(h) for h in heads)


def _target_then_stop(text: str) -> bool:
    """"Click Harbor Stop." or "Circle Harbor Wait." may be a stop after a command, or a control
    with that name. The recognizer drops the pause between them. While work runs it counts as a stop: a missed stop is worse than
    a repeat, and the repeat is a request because the work has ended by then."""
    m = _TARGET_THEN_STOP.fullmatch(_words(text))
    r = request(m[1]) if m else None
    return r is not None and r[0] is not IntentKind.SCROLL and r[1] not in {"the", "a", "an", "no"}


def _respaced(text: str, partial: str) -> str:
    """The partial, if the final ran the words of a command together: "No clicksaddle" for "No click
    saddle". Else the final is better: it heard more, and "YouTube" is no "You Tube"."""
    same = _words(text).replace(" ", "") == _words(partial).replace(" ", "")
    return partial if same and request(partial) and not request(text) else text


def unclear(text: str) -> bool:
    """It may or may not end in a stop, so it must be asked about and not acted on."""
    return _MAYBE_STOP.fullmatch(_words(text)) is not None


def stands_alone(text: str) -> bool:
    """Speech right after an early close that starts a request of its own ("open mail"), unlike
    "to the bottom". Deleting, closing or sending is left out: those keep the words before them."""
    words = [w for w in _words(text).split(" ") if w not in {"please", "now", "and", "then", "ok", "okay"}]
    if text.rstrip().endswith("?") or (len(words) > 1 and words[0] in {"what", "why", "how", "who", "does", "is", "are", "can"}):
        return True
    return complete_command(text) or (len(words) > 1 and words[0] in {
        "circle", "mark", "point", "open", "launch", "click", "press", "type", "search", "find", "show", "go", "switch", "select",
        "highlight", "play", "scroll", "zoom"})


def complete_command(text: str) -> bool:
    """Safe to act on after a short pause. A trailing comma or dots mean more is coming."""
    if _MORE.search(text):
        return False
    if _COMPLETE.fullmatch(_words(text)):
        return True
    # A mark sends no input, so closing early costs little. Clicks keep the long wait.
    r = request(text)
    if r is None or r[0] is not IntentKind.MARK:
        return False
    name = _words(r[1]).split()
    return len(name) > 1 and name[-1] in _MARK_NOUNS


def _is(kind: IntentKind, text: str) -> bool:
    r = request(text)
    return r is not None and r[0] is kind


def _agreed(a: str, b: str) -> str:
    """The leading words of b that two decodes in a row share."""
    out = []
    for x, y in zip(a.split(), b.split()):
        if _words(x) != _words(y):
            break
        out.append(y)
    return " ".join(out)


def _dangling(text: str) -> bool:
    """The speaker stopped mid-sentence: "scroll down and", "open the"."""
    return bool(_MORE.search(text)) or _words(text).split(" ")[-1] in {"and", "then", "or", "the", "a", "an", "my", "to"}


@dataclass(frozen=True)
class Endpoint:
    """Delay of one final. Decode load is reported apart, in stream.decoder.load."""

    utterance_id: str
    silence_ms: float  # quiet audio waited before closing
    decide_ms: float  # decode, directedness and queueing after closing


@dataclass
class _Utterance:
    id: int
    generation: int
    start_us: int  # capture time, as is end_us
    end_us: int  # end of the last voiced chunk
    voice_t: int  # the same moment in received audio, see _t
    held: bool = True
    words: bool = False
    text: str = ""
    stable: str = ""
    tried_t: int = -1  # voice_t of the last decode made during a pause
    fast_text: str = ""  # complete command, heard up to the current pause
    tail: bool = False  # the rest of a cut sentence: listen for a stop, never a command
    voiced: bool = True  # a tail opens before we know whether the user goes on
    lead: str = ""  # what was said just before, closed early
    lead_id: int = 0
    near: bool = False  # it went on within long_ms, so it may be the same sentence
    ended: bool = False
    task: asyncio.Task | None = None


class LocalSpeechStream:
    """contracts.SpeechStream over a local recognizer. Use it on the event loop.

    directed: the addressee check, plus intent routing if wanted. False or an error drops the speech.
    busy: whether there is work to stop. When idle, a bare "stop" is an ordinary request ("stop"
          the music). Do not count an armed sound cue as busy: the router handles cancelling it.

    A generation has at most one final. Each later one is confirmed as a correction first.
    """

    def __init__(self, stt: STT, clock: Clock, session: str,
                 directed: Callable[[str], Awaitable[bool]], busy: Callable[[], bool],
                 *, generation: int = 0, rate: int = MEDIA_RATE, short_ms: int = 300, long_ms: int = 800,
                 pause_ms: int = 160, every_ms: int = 300, window_s: float = 8.0, max_utterance_s: float = 20.0):
        if not 0 < short_ms <= long_ms or min(pause_ms, every_ms, window_s, max_utterance_s) <= 0:
            raise ValueError("speech timings must be positive, and short_ms at most long_ms")
        self.clock, self.session, self.directed, self.busy = clock, session, directed, busy
        self.rate, self.short_ms, self.long_ms = rate, short_ms, long_ms
        self.pause_ms, self.every_us = min(pause_ms, short_ms), every_ms * 1000
        self.window = int(window_s * rate) * 2
        self.vad = EnergyVAD(rate=rate, hangover_ms=long_ms, max_utterance_s=max_utterance_s)
        self.decoder = RollingDecoder(stt, rate)
        self.outcomes: Counter[str] = Counter()  # how utterances ended
        self.endpoints: deque[Endpoint] = deque(maxlen=64)
        self._generation = generation
        self._final_generation = -1  # the last one that produced a final
        self._q: asyncio.Queue[SpeechUpdate | Interruption | Loss | None] = asyncio.Queue()
        self._closed = False
        self._suspected = False  # what the last Interruption told the consumer
        self._seq = self._last_id = 0
        self._ref: AudioRef | None = None  # the newest audio
        self._end_us = 0  # its capture time
        self._t = 0  # microseconds of audio received. Intervals use this: capture stamps may jitter.
        self._partial_t = 0  # when the last partial came back
        self._live: dict[int, _Utterance] = {}
        self._open: _Utterance | None = None
        # An utterance closed early: its text and when that stops mattering. Speech that starts
        # before then continues it. Empty text: the sentence was dropped, so the rest is a tail.
        # (text, until when, end of its voice, its utterance)
        self._lead: tuple[str, int, int, int] | None = None
        self._asked = 0  # the last utterance whose request went out, or added nothing to one that did
        self._order = asyncio.Lock()

    # ------------------------------------------------------------------ state
    @property
    def generation(self) -> int:
        return self._generation

    @property
    def paused(self) -> bool:
        """The user may be interrupting. Send no input."""
        return any(u.held for u in self._live.values())

    def set_generation(self, generation: int) -> None:
        """The runtime advanced the counter (button stop, takeover): drop everything heard so far.

        Repeating the current value does nothing, so adopting a confirmed interruption is safe.
        For a new stop use max(own, stream.generation) + 1: ours may have advanced already.
        """
        if generation <= self._generation:
            return
        self._generation = generation
        dropped = list(self._live.values())
        self._cut()
        self._cancel_all(dropped, "stale")

    async def events(self) -> AsyncIterator[SpeechUpdate | Interruption | Loss]:
        while (ev := await self._q.get()) is not None:
            yield ev

    async def close(self) -> None:
        """Drop unfinished speech. A sentence cut short must not become a command."""
        if self._closed:
            return
        self._closed = True
        tasks = [u.task for u in self._live.values() if u.task]
        self._cancel_all(list(self._live.values()), "closed")
        self._open = None
        self.vad.reset()
        self.decoder.drop_partial()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._q.put_nowait(None)

    # ------------------------------------------------------------------ input
    def feed(self, ref: AudioRef, pcm: bytes) -> None:
        if ref.header.source is not Source.MIC or ref.header.session != self.session:
            raise ContractError("not this session's microphone")
        if ref.rate != self.rate or len(pcm) != ref.samples * 2:
            raise ContractError("audio does not match its reference")
        if self._closed:
            return
        old, span = self._ref, ref.header.span
        if old is not None:
            if ref.header.seq <= old.header.seq:
                self._lost(span, LossReason.LATE)
                return
            if ref.first_sample != old.first_sample + old.samples:
                self._ref = ref
                self._lost(Span(start_us=min(old.header.span.end_us, span.start_us), end_us=span.start_us),
                           LossReason.DISCONTINUITY)
                broken = self._open
                self._cut()
                if broken:  # "don't | delete it": the missing part could change the meaning
                    self._unheard(broken, "gap")
        self._ref, self._end_us = ref, span.end_us
        self._t += self._us(pcm)
        for ev in self.vad.feed(pcm):
            if ev.kind == "start":
                self._started(ev)
            elif ev.kind == "speech":
                self._speaking(ev)
            else:
                self._ended(ev)

    # -------------------------------------------------------------- utterances
    def _started(self, ev: VADEvent) -> None:
        voiced = self._us(ev.pcm) - int(ev.silent_ms * 1000)
        u = self._new(voiced)
        lead, self._lead = self._lead, None
        if lead and self._t - voiced < lead[1]:
            near = self._t - voiced - lead[2] < self.long_ms * 1000
            # After a whole pause a mark is over, and what follows is a request of its own.
            if near or not _is(IntentKind.MARK, lead[0]):
                u.lead, u.tail, u.lead_id, u.near = lead[0], not lead[0], lead[3], near
        self._sync(u)

    def _new(self, voiced_us: int = 0) -> _Utterance:
        self.vad.hangover_ms = self.long_ms
        self._last_id += 1
        u = _Utterance(self._last_id, self._generation, max(0, self._end_us - voiced_us), self._end_us, self._t)
        self._partial_t = self._t
        self._open = self._live[u.id] = u
        return u

    def _speaking(self, ev: VADEvent) -> None:
        u = self._open
        if u is None:
            return
        if ev.voiced:
            u.end_us, u.voice_t = max(u.end_us, self._end_us), self._t
            u.fast_text = ""
            u.held = u.voiced = True
            self.vad.hangover_ms = self.long_ms
            self._sync(u)
        resting = ev.silent_ms >= self.pause_ms
        if not u.voiced:
            if resting and u.held:
                u.held = False
                self._sync(u)
            return
        if resting:
            due = u.tried_t != u.voice_t  # once per pause
        else:
            wait = max(self.every_us, self.decoder.last_ms * 1000)  # a slow recognizer rests half the time
            due = ev.voiced and self._t - self._partial_t >= wait
        if not due:
            return
        voice_t, whole = u.voice_t, len(ev.pcm) <= self.window
        pcm = ev.pcm[-self.window:]
        if self.decoder.partial(pcm, lambda text: self._partial(u, text, pcm, voice_t, resting, whole)) and resting:
            u.tried_t = voice_t

    def _partial(self, u: _Utterance, text: str | None, pcm: bytes, voice_t: int, resting: bool, whole: bool) -> None:
        self._partial_t = self._t
        if text is None or len(text) > MAX_TEXT or u.ended or u.id not in self._live:
            return
        still = resting and u.voice_t == voice_t  # nothing was said since this audio
        if NOISE.match(text):
            if u.words:
                return
            if self._us(pcm) >= NOISE_S * 1e6:
                self.vad.absorb(pcm)
                self._open = None
                self._cancel(u, "noise")
            elif still:
                u.held = False
                self._sync(u)
            return
        u.words = u.held = True
        stable = _agreed(u.text, text)
        grew = stable not in ("", u.stable)
        u.text, u.stable = text, stable
        self._sync(u)
        # "Stop" may be the start of "stop the music". Wait for a pause or a second decode.
        # "Wait" may open a correction, and a stop in mid-speech drops the rest, so it needs the pause.
        agreed = _words(stable) == _words(text) and not _ENDS_IN_HOLD.fullmatch(_words(text))
        settled = text if still or agreed else ""
        if self._stops(u, settled):
            self._spoken_stop(u, quiet=still)
            return
        if u.tail or not whole:
            return  # enough to hear a stop, not to prepare or finish
        if still and complete_command(self._full(u, text)):
            u.fast_text = text
            self.vad.hangover_ms = self.short_ms
        if grew:
            self._send(u, SpeechState.STABLE, self._full(u, stable))
        else:
            self._send(u, SpeechState.PROVISIONAL, self._full(u, text))

    def _ended(self, ev: VADEvent) -> None:
        u = self._open
        if u is None:
            return
        if not u.voiced:  # cut, and then the user said nothing more
            self._open = None
            del self._live[u.id]
            self._sync(u)
            return
        if ev.reason == "limit":
            self._cut()  # first, so the pause has no hole
            self._lost(self._span(u), LossReason.CAPACITY)
            self._cancel(u, "too_long")
            return
        self._open = None
        if u.fast_text:
            self._lead = (self._full(u, u.fast_text), self._t + self.long_ms * 1000, u.voice_t, u.id)
        u.ended = True
        waiting = [x for x in self._live.values() if x.ended]
        if len(waiting) > MAX_WAITING:
            self._lost(self._span(waiting[0]), LossReason.QUEUE_FULL)
            self._unheard(waiting[0], "superseded")
        u.task = asyncio.get_running_loop().create_task(self._finish(u, ev.pcm, ev.silent_ms))

    async def _finish(self, u: _Utterance, pcm: bytes, silence_ms: float) -> None:
        t0 = perf_counter()
        async with self._order:  # one at a time, in the order they were said
            try:
                text = u.fast_text or _respaced(await self.decoder.final(pcm), u.text)
                if len(text) > MAX_TEXT:
                    raise ValueError("implausible transcript")
            except Exception:
                if u.id in self._live:
                    self._lost(self._span(u), LossReason.DISCONNECT)
                    self._unheard(u, "stt_failed")
                return
            if u.id not in self._live:
                return
            if NOISE.match(text):
                self._cancel(u, "noise")
                return
            u.words = u.held = True
            self._sync(u)
            if self._stops(u, text) or (self._working(u) and _target_then_stop(text)):
                self._spoken_stop(u, quiet=True)
                return
            if u.tail:
                self._cancel(u, "tail")
                return
            courtesy = bool(u.lead) and _words(text) in {"please", "thanks", "thank you"}
            # "scroll down... a lot": the scroll was already asked for, so more of it sends no second
            # one. Only known amounts count: a place names another target, and losing a request is worse.
            # ponytail: what was said after the pause is lost. Sending only the difference needs
            # the agent to know what the first scroll did.
            more = u.near and u.lead_id == self._asked and _SCROLL_BY.fullmatch(_words(f"{u.lead} {text}"))
            if courtesy or more:
                if u.lead_id == self._asked:
                    self._asked = u.id  # so a third part still knows the request went out
                self._cancel(u, "courtesy" if courtesy else "qualifier")
                return
            text = self._full(u, text)
            try:
                ok = await self.directed(text)
            except Exception:
                ok = False
            if u.id not in self._live:
                return
            if not ok:
                self._cancel(u, "undirected")
                return
            del self._live[u.id]
            if self.busy() or self._final_generation == self._generation:
                self._confirm(u, InterruptKind.CORRECTION)
            self._final_generation = self._generation
            self._asked = u.id
            self._sync(u)
            self._send(u, SpeechState.FINAL, text, directed=True, complete=not (_dangling(text) or unclear(text)))
            self.outcomes["final"] += 1
            self.endpoints.append(Endpoint(f"utt:{u.id:x}", silence_ms, (perf_counter() - t0) * 1000))

    # --------------------------------------------------------------- internals
    def _us(self, pcm: bytes) -> int:
        return len(pcm) // 2 * 1_000_000 // self.rate

    def _working(self, u: _Utterance) -> bool:
        return self.busy() or any(x.id < u.id for x in self._live.values())

    def _full(self, u: _Utterance, text: str) -> str:
        """The whole sentence when u continues one that was closed early: "stop" + "the music"."""
        if not u.lead or not text or stands_alone(text):
            return text
        # A mark keeps its full stop: if this is a new sentence, the planner can see that.
        lead = u.lead if _is(IntentKind.MARK, u.lead) else u.lead.rstrip(" .,!…")
        return f"{lead} {text}"

    def _stops(self, u: _Utterance, text: str) -> bool:
        if not text:
            return False
        if u.tail:  # nothing here can become a command, so any closing stop phrase counts
            return self._working(u) and _ENDS_IN_STOP.fullmatch(_words(text)) is not None
        return (retracts(text) or (is_stop(text) and (self._working(u) or bool(u.lead)))
                or (bool(u.lead) and (is_stop(self._full(u, text)) or retracts(self._full(u, text)))))

    def _spoken_stop(self, u: _Utterance, quiet: bool) -> None:
        """Stop what came before u. What follows a quiet stop still counts, joined to it if needed."""
        if self._open is u:
            if quiet and not u.tail:
                self._open = None
                self._lead = (self._full(u, u.text), self._t + self.long_ms * 1000, u.voice_t, u.id)
                self.vad.reset()
            else:
                self._cut()
        self._confirm(u, InterruptKind.STOP)
        self._cancel_all([x for x in self._live.values() if x.id <= u.id], "stop")

    def _unheard(self, u: _Utterance, reason: str) -> None:
        """We do not know what was said. It may have been a stop, so earlier work ends."""
        self._confirm(u, InterruptKind.STOP)
        self._cancel(u, reason)

    def _cut(self) -> None:
        """Give up on the open sentence. "Don't | delete it" must not become "delete it", so
        the rest is a tail until the user is quiet for long_ms. The caller cancels the old one."""
        if self._open:
            self._open.ended = True
            self.decoder.drop_partial()
            u = self._new()
            u.tail, u.voiced = True, False
            self.vad.resume()
            return
        if self._lead:
            self._lead = ("", self._lead[1], 0, 0)
        self.vad.reset()

    def _cancel_all(self, utterances: list[_Utterance], reason: str) -> None:
        for u in utterances:
            u.held = False  # first, so the pause ends once and not per utterance
        for u in utterances:
            self._cancel(u, reason)

    def _cancel(self, u: _Utterance, reason: str) -> None:
        if self._live.pop(u.id, None) is None:
            return
        self.outcomes[reason] += 1
        if not u.ended:
            self.decoder.drop_partial()
        if u.task and u.task is not asyncio.current_task():
            u.task.cancel()
        self._sync(u)
        self._send(u, SpeechState.CANCELLED)

    # ------------------------------------------------------------------ output
    def _span(self, u: _Utterance) -> Span:
        return Span(start_us=min(u.start_us, u.end_us), end_us=u.end_us)

    def _put(self, ev: SpeechUpdate | Interruption | Loss) -> None:
        if self._q.qsize() >= MAX_EVENTS:
            self._shed(ev.span if isinstance(ev, Loss) else ev.header.span)
        self._q.put_nowait(ev)

    def _shed(self, span: Span) -> None:
        """Nobody is reading. Drop early text first. If that is not enough, drop everything and
        advance the generation, so no command or stop in the backlog is silently skipped over."""
        old = [self._q.get_nowait() for _ in range(self._q.qsize())]
        keep = [e for e in old if not (isinstance(e, SpeechUpdate)
                                       and e.state in (SpeechState.PROVISIONAL, SpeechState.STABLE))]
        stuck = len(keep) > MAX_EVENTS // 2
        if stuck:
            keep = []
            self._generation += 1
        for e in keep:
            self._q.put_nowait(e)
        self._q.put_nowait(Loss(session=self.session, source=Source.MIC, span=span, count=len(old) - len(keep),
                                reason=LossReason.QUEUE_FULL))
        if stuck:
            self._q.put_nowait(Interruption(header=self._header(span), generation=self._generation,
                                            state=InterruptState.CONFIRMED, kind=InterruptKind.STOP))
            if self.paused:
                self._q.put_nowait(Interruption(header=self._header(span), generation=self._generation,
                                                state=InterruptState.SUSPECTED))

    def _header(self, span: Span) -> Header:
        self._seq += 1
        ref = self._ref
        assert ref is not None  # an utterance exists only after audio
        chunk_us = ref.samples * 1_000_000 // ref.rate  # the VAD decides per chunk
        return Header(session=self.session, source=Source.SPEECH, seq=self._seq, span=span,
                      uncertainty_us=ref.header.uncertainty_us + chunk_us, basis=ref.header.basis,
                      received_us=self.clock.now_us())

    def _send(self, u: _Utterance, state: SpeechState, text: str = "", **extra) -> None:
        if state is not SpeechState.CANCELLED:  # a cancelled utterance keeps the generation it belonged to
            u.generation = self._generation
        self._put(SpeechUpdate(header=self._header(self._span(u)), utterance_id=f"utt:{u.id:x}",
                               generation=u.generation, state=state, text=text[:MAX_TEXT], **extra))

    def _interruption(self, u: _Utterance, state: InterruptState, kind=InterruptKind.UNKNOWN) -> None:
        self._suspected = state is InterruptState.SUSPECTED
        self._put(Interruption(header=self._header(self._span(u)), generation=self._generation, state=state, kind=kind))

    def _confirm(self, u: _Utterance, kind: InterruptKind) -> None:
        self._generation += 1
        self._interruption(u, InterruptState.CONFIRMED, kind)

    def _sync(self, u: _Utterance) -> None:
        """Tell the consumer when "paused" changed. Confirmed ends a pause, so a voice still
        being heard then is suspected again."""
        if self.paused != self._suspected:
            self._interruption(u, InterruptState.SUSPECTED if self.paused else InterruptState.DISMISSED)

    def _lost(self, span: Span, reason: LossReason) -> None:
        self._put(Loss(session=self.session, source=Source.MIC, span=span, count=1, reason=reason))

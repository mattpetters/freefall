"""Incremental speech against a scripted recognizer. Synthetic audio, no model, no device.

Each word is 240 ms of sound whose level names it, so the fake recognizer returns
only words that are in the audio it was given. Its delay runs on the audio clock.
"""
import array
import asyncio
from collections import Counter

import pytest

from freefall.audio.stt import OpenAITranscription, RollingDecoder
from freefall.live import contracts as c
from freefall.live import speech as speech_module
from freefall.live.speech import (LocalSpeechStream, _dangling, _respaced, complete_command, is_stop, retracts, stands_alone,
                                  unclear)
from live_fixtures import FakeClock

RATE, STEP = 24_000, 20
N = RATE * STEP // 1000


def chunk(level):
    return array.array("h", [level, -level] * (N // 2)).tobytes()


class World:
    """Microphone, recognizer and planner stand-ins on one clock."""

    is_local = True

    def __init__(self, *, latency=40, busy=False, directed=True, deaf_to_cancel=False, **timings):
        self.now = self.active = self.peak = self.seq = self.sample = 0
        self.vocab, self.calls, self.log = {}, [], []
        self.latency, self.deaf, self.fail = latency, deaf_to_cancel, False
        self.working, self.ok, self.paused_at_final = busy, directed, []
        self.clock = FakeClock()
        self.speech = LocalSpeechStream(self, self.clock, "s", self.directed, lambda: self.working,
                                        rate=RATE, **timings)
        self.reader = asyncio.create_task(self.read())

    async def read(self):
        """What task I does: adopt generations, pause, start the planner on a final."""
        async for ev in self.speech.events():
            assert c.load_event(c.dump_event(ev)) == ev
            self.log.append(ev)
            if isinstance(ev, c.SpeechUpdate) and ev.state == "final":
                self.working = True
                self.paused_at_final.append(self.speech.paused)
            elif isinstance(ev, c.Interruption) and ev.kind == "stop":
                self.working = False

    @property
    def updates(self):
        return [e for e in self.log if isinstance(e, c.SpeechUpdate)]

    def interrupts(self):
        return [(e.state.value, e.kind.value, e.generation) for e in self.log if isinstance(e, c.Interruption)]

    def losses(self):
        return [e.reason.value for e in self.log if isinstance(e, c.Loss)]

    def current(self, u):
        return c.check_dispatch(u, c.Intent(id="intent:1", utterance_id=u.utterance_id, generation=u.generation,
                                            kind=c.IntentKind.SCROLL, dy=1), None,
                                c.DispatchState(session="s", generation=self.speech.generation, now_us=self.clock.us,
                                                paused=self.speech.paused, newest=None)) is None

    def feed(self, pcm, at=None, source=c.Source.MIC):
        at = self.clock.us if at is None else at
        self.seq += 1
        span = c.Span(start_us=at, end_us=at + STEP * 1000)
        ref = c.AudioRef(header=c.Header(session="s", source=source, seq=self.seq, span=span, uncertainty_us=5000,
                                         basis=c.Basis.SYNTHETIC, received_us=self.clock.us),
                         rate=RATE, first_sample=self.sample, samples=len(pcm) // 2)
        self.sample += len(pcm) // 2
        self.speech.feed(ref, pcm)

    async def directed(self, text):
        if isinstance(self.ok, Exception):
            raise self.ok
        return self.ok(text) if callable(self.ok) else self.ok

    async def transcribe(self, pcm, rate):
        self.calls.append(len(pcm) / 2 / rate)
        self.active += 1
        self.peak = max(self.peak, self.active)
        due = self.now + self.latency
        try:
            while self.now < due:
                try:
                    await asyncio.sleep(0)
                except asyncio.CancelledError:
                    if not self.deaf:
                        raise
        finally:
            self.active -= 1
        if self.fail:
            raise RuntimeError("down")
        s = array.array("h", pcm)
        heard = Counter(abs(x) for x in s[::N // 2])
        return " ".join(w for level, w in self.vocab.items() if heard[level] >= 12)

    async def tick(self, pcm=None):
        self.now += STEP
        if pcm is not None:
            self.feed(pcm)
        self.clock.advance(STEP * 1000)
        for _ in range(8):
            await asyncio.sleep(0)

    async def say(self, text, base=8000):
        for word in text.split():
            level = base + len(self.vocab)
            self.vocab[level] = word
            for _ in range(12):
                await self.tick(chunk(level))

    async def sound(self, ms, level, label=None):
        if label:
            self.vocab[level] = label
        for _ in range(ms // STEP):
            await self.tick(chunk(level))

    async def quiet(self, ms):
        await self.sound(ms, 0)

    async def settle(self, ms=3000):  # time passes, no audio
        for _ in range(ms // STEP):
            await self.tick()

    def ends(self):
        """Finals with their text, and cancelled utterances."""
        return [(u.state.value, u.text) for u in self.updates if u.state in {"final", "cancelled"}]


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 20))


@pytest.mark.parametrize("text,short,long,expected", [
    ("scroll down", 200, 900, 200),
    ("scroll down", 300, 900, 300),
    ("scroll down", 900, 900, 900),
    ("open google", 200, 900, 900),  # may still grow
    ("scroll down,", 200, 900, 900),  # punctuation says more is coming
    ("close window", 200, 900, 900),  # not on the reversible list
    ("circle the Save button", 300, 800, 300),
    ("circle the Save", 300, 800, 800),  # may still grow into "Save draft button"
    ("click the Save button", 300, 800, 800),  # sends input, so it keeps the long wait
])
def test_endpoint_is_short_only_for_complete_commands(text, short, long, expected):
    async def go():
        w = World(short_ms=short, long_ms=long)
        await w.say(text)
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go())
    assert w.ends() == [("final", text)]
    # 160 ms to notice the pause + 40 ms to decode it can cost one more chunk than 200 ms
    assert expected <= w.speech.endpoints[-1].silence_ms <= expected + STEP


def test_prepares_before_the_end_and_gives_exactly_one_final():
    async def go():
        w = World()
        await w.say("open the mail app and find invoices")
        early = list(w.updates)
        await w.quiet(1200)
        await w.settle()
        return w, early

    w, early = run(go())
    assert {u.state for u in early} == {"provisional", "stable"}
    stable = [u.text for u in early if u.state == "stable"]
    assert len(stable) >= 2 and all("open the mail app and find invoices".startswith(s) for s in stable)
    assert not any(w.current(u) for u in early)  # preparation never authorizes input
    assert w.ends() == [("final", "open the mail app and find invoices")]
    final = w.updates[-1]
    assert w.current(final) and final.header.span == c.Span(start_us=0, end_us=7 * 240_000)
    assert final.header.received_us > final.header.span.end_us and final.header.basis == "synthetic"
    assert {e.header.source.value for e in w.log} == {"speech"}  # IDs never collide with audio chunks
    heads = [e.header.seq for e in w.log]
    assert heads == list(range(1, len(heads) + 1))
    assert w.interrupts() == [("suspected", "unknown", 0), ("dismissed", "unknown", 0)]
    assert "invoices" not in repr(final)


@pytest.mark.parametrize("first,gap,rest", [
    ("open", 600, "google chrome"), ("scroll", 500, "down"), ("search for", 700, "blue shoes"),
    ("circle the Save", 500, "draft button")])
def test_mid_clause_pause_stays_one_command(first, gap, rest):
    async def go():
        w = World(short_ms=200, long_ms=900)
        await w.say(first)
        await w.quiet(gap)
        await w.say(rest)
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    assert run(go()) == [("final", f"{first} {rest}")]


@pytest.mark.parametrize("busy", [True, False])
def test_scroll_actually_stop_never_becomes_a_command(busy):
    async def go():
        w = World(busy=busy)
        await w.say("scroll")
        await w.quiet(500)
        await w.say("actually stop")
        spoken = w.now
        while not w.ends():
            await w.quiet(STEP)
        delay = w.now - spoken
        await w.quiet(1200)
        await w.settle()
        return w, delay

    w, delay = run(go())
    assert w.ends() == [("cancelled", "")] and w.speech.outcomes == {"stop": 1}
    assert w.interrupts() == [("suspected", "unknown", 0), ("confirmed", "stop", 1)]
    assert w.updates[-1].generation == 0  # the dropped speech belonged to the old generation
    assert delay <= 300  # well before the 800 ms endpoint
    assert not w.speech.paused


def test_busy_stop_is_fast_but_stop_the_music_and_idle_stop_are_requests():
    async def go(text, busy):
        w = World(busy=busy)
        await w.say(text)
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    assert run(go("stop", True)) == [("cancelled", "")]
    assert run(go("stop", False)) == [("final", "stop")]
    assert run(go("stop the music", True)) == [("final", "stop the music")]


def test_a_command_after_a_spoken_stop_is_its_own_command():
    async def go():
        w = World(busy=True)
        await w.say("stop")
        await w.quiet(260)
        await w.say("open mail")
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    assert run(go()) == [("cancelled", ""), ("final", "open mail")]


def test_stop_is_heard_over_steady_noise():
    """The sound never pauses, so two decodes have to agree instead."""
    async def go():
        w = World(busy=True)
        await w.say("stop")
        await w.sound(700, 5000)
        return w.ends()

    assert run(go()) == [("cancelled", "")]


def test_self_correction_is_kept_whole_and_supersedes_running_work():
    async def go():
        w = World()
        await w.say("open notes")
        await w.quiet(1000)
        await w.settle()
        first = w.updates[-1]
        w.working = True
        await w.say("open safari")
        await w.quiet(300)
        assert w.speech.paused and w.speech.generation == first.generation  # paused, not yet replaced
        await w.say("no wait open mail")
        await w.quiet(1000)
        await w.settle()
        return w, first

    w, first = run(go())
    assert w.ends() == [("final", "open notes"), ("final", "open safari no wait open mail")]
    assert not w.current(first) and w.current(w.updates[-1])


def test_a_click_pauses_dispatch_then_lets_the_work_continue():
    async def go():
        w = World(busy=True)
        await w.sound(80, 9000)  # shorter than a word can be
        assert not w.speech.paused
        await w.quiet(300)
        await w.sound(140, 9000)
        assert w.speech.paused
        await w.quiet(300)
        assert not w.speech.paused
        await w.quiet(900)
        await w.settle()
        return w

    w = run(go())
    assert w.ends() == [("cancelled", "")] and w.speech.outcomes == {"noise": 1}
    assert w.interrupts() == [("suspected", "unknown", 0), ("dismissed", "unknown", 0)]


def test_music_is_learned_as_background_and_a_louder_voice_still_gets_through():
    async def go():
        w = World(busy=True)
        await w.sound(6000, 1500, "(music)")
        assert w.ends() == [("cancelled", "")] and not w.speech.paused and w.speech.generation == 0
        del w.vocab[1500]
        await w.say("scroll down", base=12000)
        await w.sound(1200, 1500)
        await w.settle()
        return w.ends()

    assert run(go()) == [("cancelled", ""), ("final", "scroll down")]


def test_slow_recognizer_never_overlaps_and_the_final_goes_first():
    async def go():
        w = World(latency=1500)
        await w.say("open the mail app and find the unpaid invoices")
        await w.quiet(820)
        assert w.speech.paused  # still deciding, so still paused
        partials = len(w.calls) - 1
        await w.settle()
        return w, partials

    w, partials = run(go())
    assert w.ends() == [("final", "open the mail app and find the unpaid invoices")]
    assert w.peak == 1 and partials <= 2 and w.speech.decoder.load.cancelled == 1


@pytest.mark.parametrize("deaf", [False, True])
def test_stop_during_inference_discards_the_late_result(deaf):
    async def go():
        w = World(latency=1000, deaf_to_cancel=deaf)
        await w.say("delete the file")
        await w.quiet(900)
        assert w.active
        w.speech.set_generation(w.speech.generation + 1)
        assert not w.speech.paused
        await w.settle()
        return w

    w = run(go())
    assert w.ends() == [("cancelled", "")] and w.speech.generation == 1 and not w.active


def test_stop_cancels_a_command_still_being_transcribed():
    async def go():
        w = World(latency=700)
        await w.say("delete the file")
        await w.quiet(820)
        await w.say("stop")
        await w.quiet(1000)
        await w.settle()
        return w

    w = run(go())
    assert w.ends() == [("final", "delete the file"), ("cancelled", "")]
    assert w.paused_at_final == [True]  # "stop" was already being heard, so the first command could not act
    assert not w.current(next(u for u in w.updates if u.state == "final"))


def test_one_stop_over_several_waiting_utterances_signals_once():
    async def go():
        w = World(latency=20_000, busy=True)
        for _ in range(2):
            await w.say("open mail")
            await w.quiet(820)
        w.speech.set_generation(1)
        await w.settle(100)
        return w

    w = run(go())
    assert w.ends() == [("cancelled", "")] * 2
    assert w.interrupts() == [("suspected", "unknown", 0), ("dismissed", "unknown", 1)]


def test_a_second_sentence_begun_during_the_first_decode_survives():
    async def go():
        w = World(latency=600)
        await w.say("open mail")
        await w.quiet(820)
        await w.say("click compose")
        await w.quiet(1000)
        await w.settle()
        return w

    w = run(go())
    finals = [u for u in w.updates if u.state == "final"]
    assert [u.text for u in finals] == ["open mail", "click compose"]
    assert [w.current(u) for u in finals] == [False, True]


@pytest.mark.parametrize("directed", [False, RuntimeError("filter down")])
def test_speech_not_meant_for_us_resumes_the_work(directed):
    async def go():
        w = World(busy=True, directed=directed)
        await w.say("did you see the game")
        assert w.speech.paused
        await w.quiet(1000)
        await w.settle()
        return w

    w = run(go())
    assert w.ends() == [("cancelled", "")] and w.speech.generation == 0 and not w.speech.paused


def test_the_tail_of_a_cut_sentence_is_never_a_command():
    async def too_long():
        w = World(max_utterance_s=2.0)
        await w.say("whatever you do please do not ever scroll down")
        await w.quiet(1200)
        await w.say("go back")
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    async def button():
        w = World()
        await w.say("do not")
        w.speech.set_generation(1)
        await w.say("delete the file")
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    # the cut sentence, then its tail
    assert run(too_long()) == [("cancelled", ""), ("cancelled", ""), ("final", "go back")]
    assert run(button()) == [("cancelled", ""), ("cancelled", "")]


@pytest.mark.parametrize("gap,stop", [(0, "actually stop"), (400, "stop"), (0, "the file stop")])
def test_stop_right_after_the_length_cap_is_heard_and_never_unpaused(gap, stop):
    async def go():
        w = World(busy=True, max_utterance_s=2.0)
        await w.say("one two three four five six seven eight")
        while "capacity" not in w.losses():
            await w.say("nine")
        assert w.speech.paused and w.speech.generation == 0  # no hole at the cut
        await w.quiet(gap)
        for word in stop.split():
            await w.say(word)
            assert w.speech.paused
        spoken = w.now
        while w.speech.generation == 0:
            await w.quiet(STEP)
        delay = w.now - spoken
        await w.quiet(1200)
        await w.settle()
        return w, delay

    w, delay = run(go())
    assert ("confirmed", "stop", 1) in w.interrupts() and delay <= 300
    assert not any(state == "final" for state, _ in w.ends()) and not w.speech.paused
    assert w.speech.outcomes["too_long"] == 1 and w.speech.outcomes["stop"] == 1


def test_speech_soon_after_a_button_stop_is_reported_not_silently_lost():
    async def go():
        w = World()
        await w.say("do not")
        w.speech.set_generation(1)
        await w.quiet(500)
        assert not w.speech.paused  # the user went quiet
        await w.say("scroll down")
        assert w.speech.paused
        await w.quiet(1200)
        await w.say("go back")
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go())
    assert w.speech.outcomes == {"stale": 1, "tail": 1, "final": 1}
    assert w.ends() == [("cancelled", ""), ("cancelled", ""), ("final", "go back")]


def test_silence_after_a_cut_adds_nothing():
    async def go():
        w = World()
        await w.say("do not")
        w.speech.set_generation(1)
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go())
    assert w.speech.outcomes == {"stale": 1} and not w.speech.paused and not w.speech._live


@pytest.mark.parametrize("text,complete", [
    ("find a route with no stop", True), ("click no cancel", False)])
@pytest.mark.parametrize("busy", [True, False])
def test_a_request_ending_in_no_stop_is_kept(text, complete, busy):
    async def go():
        w = World(busy=busy)
        await w.say(text)
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go())
    assert w.ends() == [("final", text)] and w.updates[-1].complete is complete
    assert w.current(w.updates[-1]) is complete  # an unclear one is asked about, not acted on
    assert not any(kind == "stop" for _, kind, _ in w.interrupts())


@pytest.mark.parametrize("first,gap,rest,last", [
    ("stop", 200, "the music", "stop the music"),
    ("scroll down", 360, "to the bottom", "scroll down to the bottom"),
    ("scroll down", 360, "delete it", "scroll down delete it"),  # never a bare "delete it"
    ("scroll down", 360, "go back", "go back"),
    ("stop", 200, "open mail", "open mail"),
])
def test_speech_after_an_early_close_is_not_a_command_of_its_own(first, gap, rest, last):
    async def go():
        w = World(busy=first == "stop")
        await w.say(first)
        await w.quiet(gap)
        await w.say(rest)
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go())
    start = [("cancelled", "")] if first == "stop" else [("final", first)]
    assert w.ends() == [*start, ("final", last)] and w.current(w.updates[-1])
    if last != rest:
        assert all(u.text != rest and not rest.startswith(u.text or "-") for u in w.updates)


@pytest.mark.parametrize("first,rest,outcomes", [
    ("stop", "it please", {"stop": 2}), ("scroll down", "please", {"final": 1, "courtesy": 1}),
    ("scroll down", "stop", {"final": 1, "stop": 1}), ("scroll down", "a lot", {"final": 1, "qualifier": 1}),
    ("scroll down", "five lines", {"final": 1, "qualifier": 1}), ("scroll down", "to the bottom", {"final": 2}),
    ("circle the Save button", "please", {"final": 1, "courtesy": 1})])
def test_short_words_after_an_early_close(first, rest, outcomes):
    async def go():
        w = World(busy=first == "stop")
        await w.say(first)
        await w.quiet(360)
        w.working = w.working and first == "stop"  # the scroll is already done
        await w.say(rest)
        await w.quiet(1200)
        await w.settle()
        return w.speech.outcomes

    assert run(go()) == outcomes


@pytest.mark.parametrize("rest", ["a little more", "a bit more", "a little bit more", "a lot more", "again",
                                  "just a little", "quite a lot", "a few lines", "a couple more", "even more",
                                  "A little more?"])
def test_more_of_the_same_scroll_is_not_a_second_request(rest):
    async def go():
        w = World()
        await w.say("Scroll down")
        await w.quiet(400)
        await w.say(rest)
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    assert run(go()) == [("final", "Scroll down"), ("cancelled", "")]


def test_a_courtesy_between_the_scroll_and_the_amount_adds_no_request():
    async def go():
        w = World()
        for part in ("Scroll down", "please", "a little more"):
            await w.say(part)
            await w.quiet(400)
        await w.quiet(800)
        await w.settle()
        return w.speech.outcomes

    assert run(go()) == {"final": 1, "courtesy": 1, "qualifier": 1}


@pytest.mark.parametrize("first", ["Scroll down", "Go back"])
@pytest.mark.parametrize("rest", ["and close the window", "then delete it", "undo that", "all the way to the bottom",
                                  "summarize this page", "tell me what it says", "new tab", "refresh the page",
                                  "minimize the window", "download the file", "I need the invoice",
                                  "in the sidebar and close the window", "What does it do?",
                                  "in the sidebar", "a little more in the sidebar", "In the sidebar?",
                                  "in the sidebar click Save", "on the page click OK", "in the chat say hi",
                                  "in the terminal run tests", "in the sidebar. Close it.", "In the document, what's this?",
                                  "Why?", "Now what?", "What's on this page?",
                                  "Did that work?", "Where is the save button?"])
def test_something_new_after_an_early_command_still_reaches_the_planner(first, rest):
    async def go():
        w = World()
        await w.say(first)
        await w.quiet(400)
        await w.say(rest)
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    ends = run(go())
    assert [state for state, _ in ends] == ["final", "final"] and ends[1][1].endswith(rest)
    if rest.endswith("?"):
        assert ends[1][1] == rest  # a question never carries the command that already ran


def test_a_stop_split_from_its_scroll_is_not_swallowed():
    async def go():
        w = World()
        await w.say("scroll down")
        await w.quiet(400)
        await w.say("a lot stop")
        await w.quiet(1200)
        await w.settle()
        return w.interrupts()

    assert any(kind == "stop" for _, kind, _ in run(go()))


def test_a_qualifier_is_kept_when_the_scroll_itself_was_not_accepted():
    async def go():
        w = World()

        async def directed(text):
            return text != "scroll down"
        w.speech.directed = directed
        await w.say("scroll down")
        await w.quiet(400)
        await w.say("in the sidebar")
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    assert run(go())[-1] == ("final", "scroll down in the sidebar")


@pytest.mark.parametrize("gap,finals", [(720, 1), (900, 2)])
def test_more_after_a_whole_pause_scrolls_again(gap, finals):
    async def go():
        w = World()
        await w.say("scroll down")
        await w.quiet(gap)
        await w.say("more")
        await w.quiet(1200)
        await w.settle()
        return w.speech.outcomes["final"]

    assert run(go()) == finals


@pytest.mark.parametrize("gap,rest", [
    (900, "Circle Cancel."), (900, "Delete it."), (900, "now close the window"), (400, "Circle Cancel."),
    (400, "What does it do?")])
def test_an_early_mark_does_not_swallow_the_next_request(gap, rest):
    async def go():
        w = World()
        await w.say("Circle the Save button.")
        await w.quiet(gap)
        await w.say(rest)
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    assert run(go()) == [("final", "Circle the Save button."), ("final", rest)]


def test_a_mark_that_goes_on_keeps_its_sentence_break():
    async def go():
        w = World()
        await w.say("Circle the Save button.")
        await w.quiet(400)
        await w.say("on the left")
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    assert run(go())[-1] == ("final", "Circle the Save button. on the left")


def test_button_stop_between_a_command_and_its_continuation():
    async def go():
        w = World()
        await w.say("scroll down")
        await w.quiet(360)
        w.speech.set_generation(w.speech.generation + 1)
        await w.say("to the bottom")
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    assert run(go()) == [("final", "scroll down"), ("cancelled", "")]


def test_unread_events_are_bounded(monkeypatch):
    monkeypatch.setattr(speech_module, "MAX_EVENTS", 20)

    async def go(text, times):
        w = World()
        w.reader.cancel()
        most = 0
        for _ in range(times):
            await w.say(text)
            await w.quiet(400)
            most = max(most, w.speech._q.qsize())
            await w.quiet(500)
        await w.settle()
        left = [w.speech._q.get_nowait() for _ in range(w.speech._q.qsize())]
        return w, most, left

    # Early text goes first. The command survives.
    w, most, left = run(go(" ".join(f"w{i}" for i in range(50)), 1))
    assert most <= 20 and left[-1].state == "final" and w.speech.generation == 0
    assert "queue_full" in [e.reason for e in left if isinstance(e, c.Loss)]
    # A dead reader: the backlog goes, and every command in it is stale.
    w, most, left = run(go("open mail", 20))
    assert most <= 20 and len(left) <= 20
    finals = [e for e in left if isinstance(e, c.SpeechUpdate) and e.state == "final"]
    assert sum(e.generation == w.speech.generation for e in finals) <= 1
    assert any(isinstance(e, c.Interruption) and e.kind == "stop" for e in left)


def test_unheard_speech_ends_earlier_work():
    async def go():
        w = World(busy=True)
        w.fail = True
        await w.say("stop please")
        await w.quiet(1000)
        await w.settle()
        return w

    w = run(go())
    assert w.ends() == [("cancelled", "")] and w.losses() == ["disconnect"] and not w.speech.paused
    assert w.interrupts()[-1] == ("confirmed", "stop", 1)


def test_waiting_finals_are_bounded():
    async def go():
        w = World(latency=20_000)
        for _ in range(6):
            await w.say("open mail")
            await w.quiet(820)
        waiting = sum(u.ended for u in w.speech._live.values())
        await w.speech.close()
        await w.reader  # events() ends
        return w, waiting

    w, waiting = run(go())
    assert waiting == 3 and w.speech.outcomes["superseded"] == 3
    assert not w.active and not w.speech._live and w.losses() == ["queue_full"] * 3


def test_partial_audio_is_bounded_and_a_remote_recognizer_gets_none():
    async def go(local):
        w = World(window_s=2.0)
        w.speech.decoder.partials = local
        await w.say("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen")
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go(True))
    assert len(w.calls) > 5 and max(w.calls[:-1]) <= 2.0 and w.calls[-1] > 4
    assert len(w.ends()) == 1
    w = run(go(False))
    assert len(w.calls) == 1 and [s for s, _ in w.ends()] == ["final"]
    for url, local in (("http://127.0.0.1:3600/v1", True), ("https://api.openai.com/v1", False)):
        assert RollingDecoder(OpenAITranscription("m", "k", url), RATE).partials is local


def test_lost_audio_inside_a_sentence_drops_it_and_its_tail():
    async def go():
        w = World(busy=True)
        await w.quiet(200)
        w.sample += 999  # lost in silence: nothing to drop
        await w.quiet(200)
        await w.say("do not")
        w.sample += 4800
        await w.say("delete the file")
        await w.quiet(1200)
        await w.say("go back")
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go())
    assert w.losses() == ["discontinuity"] * 2 and w.speech.outcomes == {"gap": 1, "tail": 1, "final": 1}
    assert w.ends() == [("cancelled", ""), ("cancelled", ""), ("final", "go back")]


def test_capture_time_comes_from_the_reference_and_survives_jitter():
    async def go():
        w = World()
        w.vocab[8000] = "pause"
        at = 5_000_000
        for i, level in enumerate([0] * 20 + [8000] * 12 + [0] * 20):
            w.now += STEP
            w.feed(chunk(level), at=at + (i % 3) * 7000)
            at += STEP * 1000
            for _ in range(8):
                await asyncio.sleep(0)
        await w.settle()
        return w.updates[-1]

    u = run(go())
    assert (u.state, u.text) == ("final", "pause")
    assert abs(u.header.span.start_us - 5_400_000) <= u.header.uncertainty_us
    assert abs(u.header.span.end_us - 5_640_000) <= u.header.uncertainty_us


def test_only_this_sessions_microphone_is_heard():
    async def go():
        w = World()
        with pytest.raises(c.ContractError):
            w.feed(chunk(8000), source=c.Source.PLAYBACK)
        w.feed(chunk(0))
        w.seq -= 1
        w.feed(chunk(0))  # a repeat
        await w.settle(100)
        return w.losses()

    assert run(go()) == ["late"]


def test_adopting_a_confirmed_generation_keeps_newer_speech():
    async def go():
        w = World(busy=True)
        await w.say("stop")
        await w.quiet(260)
        await w.say("open mail")
        w.speech.set_generation(1)  # the runtime catches up with the confirmed stop
        await w.quiet(1200)
        await w.settle()
        return w.ends()

    assert run(go()) == [("cancelled", ""), ("final", "open mail")]


def test_an_unfinished_sentence_is_final_but_not_complete():
    async def go():
        w = World()
        await w.say("scroll down and")
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go())
    assert w.ends() == [("final", "scroll down and")] and not w.updates[-1].complete and not w.current(w.updates[-1])


def test_phrase_rules():
    for t in ("Stop.", "Stop, stop!", "no wait, stop it", "Never mind.", "cancel that please",
              "Wait.", "No, wait!", "Hold on.", "Hold on a second.", "Hang on.", "Free fall stop.", "Hey Freefall, stop.",
              "Hold on hold on.", "hang on wait", "hold on wait", "hold on stop", "Hold on just a second.", "Wait, please.",
              "stop wait", "wait wait stop"):
        assert is_stop(t), t
    for t in ("stop the music", "don't stop", "click the stop button", "bus stop", "", "Wait for me outside.", "Click Wait.",
              "hold on to that file", "Wait, the other button.", "free fall"):
        assert not is_stop(t) and not retracts(t), t
    for t in ("Scroll… actually stop.", "scroll actually stop", "open settings, no, never mind", "scroll down. No stop!",
              "scroll down, wait stop", "Scroll down. Stop.", "Scroll down, stop.", "Scroll down stop",
              "Click Save, stop.", "scroll down please stop scrolling",
              "Okay scroll down stop", "Scroll down a lot stop", "scroll down five lines stop",
              "scroll down a lot more stop", "scroll down quite a lot stop", "scroll down just a little stop",
              "scroll down a few more lines stop", "Scroll down no stop.", "Scroll down, no stop.", "scroll down wait stop",
              "Click Harbor No Wait Stop.", "Click Harbor, no wait stop.", "Click Save, wait.", "Click Save. Hold on.", "Scroll down wait.", "click save hold on stop"):
        assert retracts(t), t
    for word in ("wait", "stop", "hold on", "wait please", "stop wait"):
        assert not is_stop(f"{word} " * 200 + "x") and not retracts(f"{word} " * 200 + "x")  # and quickly
    for t in ("find a route with no stop", "Find a route, no stop.", "click no cancel", "click the stop button",
              "Did it actually stop?", "book a non-stop",
              "scroll down in the bus stop"):
        assert not retracts(t), t
    assert unclear("click no cancel") and not unclear("a route with no stop")
    assert is_stop("Stop the task.") and is_stop("cancel that task") and not is_stop("stop the task manager")
    for t in ("circle the Save button", "Okay, highlight the Help link please."):
        assert complete_command(t), t
    for t in ("circle the Save", "circle the button", "circle the Save button and", "circle the Save button...",
              "circle the menu bar", "don't circle the Save button", "click the Save button"):
        assert not complete_command(t), t
    assert stands_alone("then open mail") and not stands_alone("to the bottom") and not stands_alone("delete it")
    for t in ("Scroll down.", "scroll down a little more please", "Go back", "next tab"):
        assert complete_command(t), t
    for t in ("scroll", "scroll down and", "scroll down...", "scroll down to the end", "go back to", "play", "delete it"):
        assert not complete_command(t), t


    assert _dangling("open the") and not _dangling("turn it on") and not _dangling("Open Mail.")


@pytest.mark.parametrize("text", ["wait", "hold on", "free fall stop", "scroll down no stop", "click harbor no wait stop",
                                  "click harbor stop", "circle harbor stop", "click harbor wait", "hold on hold on",
                                  "circle harbor stop it", "circle harbor cancel", "click harbor stop it", "scroll down wait please"])
def test_no_stop_waits_for_the_addressee_check(text):
    async def go():
        w = World(busy=True, directed=False)
        await w.say(text)
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go())
    assert ("confirmed", "stop", 1) in w.interrupts() and w.speech.outcomes == {"stop": 1}


@pytest.mark.parametrize("text,busy", [("click harbor stop", False), ("click the stop", True), ("click stop", True),
                                       ("click the stop button", True), ("find the bus stop", True), ("wait for me", True),
                                       ("click wait", True), ("circle harbor stop", False), ("mark the stop", True)])
def test_a_request_that_only_looks_like_a_stop_is_kept(text, busy):
    async def go():
        w = World(busy=busy)
        await w.say(text)
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go())
    assert w.ends() == [("final", text)] and w.updates[-1].complete


def test_wait_in_the_middle_of_a_sentence_drops_nothing():
    async def go():
        w = World(busy=True, every_ms=40)  # decodes fast enough to hear "wait" alone twice
        await w.say("wait the other button")
        await w.quiet(1200)
        await w.settle()
        return w

    w = run(go())
    assert w.ends() == [("final", "wait the other button")]


def test_a_final_that_runs_words_together_keeps_the_spaces_of_the_partial():
    assert _respaced("No clicksaddle.", "No click saddle.") == "No click saddle."
    for final, partial in (("No click saddle.", "No clicksaddle."), ("Click YouTube.", "Click You Tube."),
                           ("Open Dropbox.", "Open Drop box."), ("Click Save.", "Click Safe."), ("Click Save.", ""),
                           ("Don't click Save.", "Click Save.")):
        assert _respaced(final, partial) == final


def test_bad_timings_are_rejected():
    with pytest.raises(ValueError):
        LocalSpeechStream(None, FakeClock(), "s", None, None, short_ms=900, long_ms=300)

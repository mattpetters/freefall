"""Screen history in Live (`live_timeline`, checkpoint I2), through the real binary media path.

Time is simulated (`run_idle`), so the load of the machine does not matter.
The app here has a clock of its own and stamps media as the Mac app does: sound when it is
sent, frames after encoding. Speech is a tone with scripted words. No model, microphone or screen.
"""
import asyncio
import time
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from freefall.live import contracts as c
from freefall.live.history import ScreenHistory, is_bookmark, past
from freefall.live.timeline import Timeline
from freefall.live.trace import read_trace
from freefall.server.session import HEADER, Session
from live_fixtures import FakeClock, run_idle
from test_live import tone
from test_live_fast_loop import DELETE, SAVE, App, button_at

CHUNK = 1920  # 40 ms
R = c.Reason
QUESTION = "What color was the light when I said mark?"


class Mac(App):
    """The app with a running microphone and honest stamps."""

    origin = time.monotonic() - 500  # its session clock started long before the brain's
    history_on, color, pcm = True, "black", b""

    def now(self):
        return time.monotonic() - self.origin

    def frame(self, color=None, size=(640, 400), ts=None, missed=False):
        """`missed`: the app did not notice the change, so it only sends its heartbeat."""
        before, self.color = self.color, color or self.color
        self.seq += 1
        b = BytesIO()
        Image.new("RGB", size, self.color).save(b, "JPEG")
        self.s.media(HEADER.pack(1, self.now() if ts is None else ts, self.seq) + b.getvalue())
        changed = [0, 0, *size] if color and color != before and not missed else []
        asyncio.get_running_loop().create_task(self.tell("media.frame.meta", seq=self.seq, display=1, scale=1.0,
                                                         changed_rect=changed))

    async def heartbeat(self):
        while True:
            await asyncio.sleep(0.2)
            self.frame()

    async def microphone(self):
        due = time.monotonic()
        while True:
            due += 0.04
            await asyncio.sleep(max(0, due - time.monotonic()))
            chunk, self.pcm = (self.pcm[:CHUNK] or b"").ljust(CHUNK, b"\0"), self.pcm[CHUNK:]
            self.mic_seq += 1
            self.s.media(HEADER.pack(2, self.now(), self.mic_seq) + chunk)

    async def start(self, monkeypatch, fast=True):
        await super().start(monkeypatch, fast)
        if self.history_on:
            await self.tell("live.settings", rev=2, settings={"live_fast_commands": True, "live_timeline": True})
        self.mic = asyncio.create_task(self.microphone())
        await asyncio.sleep(0.8)  # the clock mapping settles
        return self

    async def say(self, text, wait=True, seconds=0.4):
        self.said = text
        self.pcm += tone(seconds)
        await asyncio.sleep(seconds + 1.1)
        if wait:
            await self.idle()

    async def end(self):
        self.mic.cancel()
        await super().end()

    def lookups(self):
        return [(r.outcome.value, r.reason) for r in read_trace(self.trace().splitlines()) if r.kind == "lookup"]


@pytest.fixture
def mac(tmp_path, monkeypatch):
    def run(scenario, history=True, **options):
        async def main():
            app = Mac(tmp_path, **options)
            app.history_on = history
            await app.start(monkeypatch)
            try:
                await scenario(app)
            finally:
                await app.end()
            return app
        return run_idle(monkeypatch, main())
    return run


def picture(messages):
    """The colour of the one picture that the model was given."""
    import base64
    url, = [p["image_url"]["url"] for m in messages if isinstance(m["content"], list) for p in m["content"]
            if p["type"] == "image_url"]
    with Image.open(BytesIO(base64.b64decode(url.partition(",")[2]))) as im:
        return im.convert("RGB").getpixel((5, 5))


async def flash(app, text="Mark."):
    """The screen is red only while the word is spoken."""
    app.frame("red")
    await asyncio.sleep(0.3)
    app.said = text
    app.pcm += tone(0.4)
    await asyncio.sleep(0.75)
    app.frame("black")
    await asyncio.sleep(0.8)
    await app.idle()


# ------------------------------------------------------------------ the transient
def test_a_question_about_a_brief_change_is_answered_from_that_moment(mac):
    async def scenario(app):
        app.answers = [{"content": "The light was red."}]
        await flash(app)
        await app.say(QUESTION)

    app = mac(scenario)
    red = picture(app.asked[0])
    assert red[0] > 200 and red[1] < 60  # the screen is black again by now
    assert app.notices()[-1] == "The light was red." and len(app.asked) == 1 and not app.commands()
    assert app.lookups() == [("ok", None)]
    text = app.trace().lower()
    assert "light" not in text and "red" not in text.replace("redacted", "") and "mark" not in text


def test_a_moment_is_known_even_if_the_word_was_not_meant_for_freefall(mac):
    async def scenario(app):
        app.p = 0.02
        await flash(app)
        app.p = 0.95
        await app.say(QUESTION)

    assert mac(scenario).lookups() == [("ok", None)]


def test_the_old_picture_gives_the_model_no_tools(mac):
    offered = []

    async def scenario(app):
        chat = app.backend.chat

        async def watch(messages, tools):
            offered.append(tools)
            return await chat(messages, tools)
        app.backend.chat = watch
        app.answers = [{"content": "", "tool_calls": [{"id": "x", "function": {"name": "act", "arguments": "{}"}}]}]
        await flash(app)
        await app.say(QUESTION)

    app = mac(scenario)
    assert offered == [[]] and not app.commands() and "can't tell" in app.notices()[-1]


# ------------------------------------------------------------------ targets of the past
def test_a_past_target_is_clicked_where_it_is_now(mac):
    async def scenario(app):
        await app.say("Mark.")
        app.elements = [button_at(300), *DELETE]
        app.frame("gray")
        await app.say("Click the Save button that was there when I said mark")

    app = mac(scenario)
    assert app.lines() == ["click 340 110"] and not app.asked


def test_a_mark_on_a_past_target_is_drawn_where_it_is_now(mac):
    async def scenario(app):
        await app.say("Mark.")
        app.elements = [button_at(300), *DELETE]
        app.frame("gray")
        await app.say("Circle the Save button that was there when I said mark")

    app = mac(scenario)
    ink, = app.of("ink.draw")
    assert ink["params"]["x"] == 300.0 and not app.commands()


@pytest.mark.parametrize("then, now", [((SAVE,), DELETE), (DELETE[:1], (SAVE,))])
def test_a_past_target_that_is_gone_or_was_never_there_is_asked_about(mac, then, now):
    async def scenario(app):
        app.elements = list(then)
        app.frame("gray")
        await app.say("Mark.")
        app.elements = list(now)
        app.frame("white")
        await app.say("Click the Save button that was there when I said mark")

    app = mac(scenario)
    assert not app.commands() and not app.asked and app.notices()[-1].endswith("?")


# ------------------------------------------------------------------ abstain and ask
@pytest.mark.parametrize("words", [QUESTION, "Click the Save button that was there when I said mark"])
def test_an_unknown_moment_is_asked_about(mac, words):
    app = mac(lambda app: app.say(words))
    assert app.lookups() == [("abstain", R.MISSING)]
    assert app.notices()[-1].endswith("?") and not app.asked and not app.commands()


def test_a_change_that_came_with_a_heartbeat_is_asked_about(mac):
    async def scenario(app):
        app.screen.cancel()
        await asyncio.sleep(1)
        app.frame("red")
        app.said = "Mark."
        app.pcm += tone(0.4)  # the light turns green about now
        await asyncio.sleep(1)
        app.frame((0, 128, 0), missed=True)
        app.screen = asyncio.create_task(app.heartbeat())
        await asyncio.sleep(0.6)
        await app.say(QUESTION)

    app = mac(scenario)
    assert app.lookups() == [("abstain", R.GAP)] and app.notices()[-1].endswith("?") and not app.asked


def test_a_word_inside_a_longer_utterance_is_not_dated_to_its_middle(mac):
    async def scenario(app):
        app.said = "Okay Freefall, um, please, mark."
        app.pcm += tone(1.6)
        await asyncio.sleep(1.25)
        app.frame("red")  # before the last word
        await asyncio.sleep(1.5)
        await app.idle()
        await app.say(QUESTION)

    app = mac(scenario)
    assert app.lookups() == [("abstain", R.AMBIGUOUS)] and not app.asked


@pytest.mark.parametrize("words", ["Don't click the Save button that was there when I said scroll down",
                                   "Don't click Save, when I said mark", "Stop, when I said mark"])
def test_a_refusal_or_stop_about_the_past_never_reaches_the_planner(mac, words):
    async def scenario(app):
        await app.say("Mark.")
        await app.say(words)
        assert bool(app.s.history._heard) != words.startswith("Stop")  # a stop forgets the moment

    app = mac(scenario)
    assert not app.asked and not app.commands() and not app.lookups()


def test_words_said_twice_are_asked_about(mac):
    async def scenario(app):
        await app.say("Mark.")
        await app.say("Mark.")
        await app.say(QUESTION)

    app = mac(scenario)
    assert app.lookups() == [("abstain", R.AMBIGUOUS)] and "Which moment" in app.notices()[-1] and not app.asked


def test_a_moment_with_lost_frames_is_asked_about(mac):
    async def scenario(app):
        app.screen.cancel()
        app.pcm += tone(0.4)
        app.said = "Mark."
        app.seq += 3  # frames that never arrived
        await asyncio.sleep(0.6)
        app.frame("red")
        app.screen = asyncio.create_task(app.heartbeat())
        await asyncio.sleep(1)
        await app.say(QUESTION)

    app = mac(scenario)
    assert app.lookups()[0][0] == "abstain" and app.notices()[-1].endswith("?") and not app.asked


def test_an_uncertain_request_about_the_past_sends_nothing(mac):
    async def scenario(app):
        app.backend.cues_enabled = True
        await app.say("Mark.")
        app.p = 0.6
        await app.say("Click the Save button that was there when I said mark")

    app = mac(scenario)
    assert not app.commands() and not app.asked and app.notices()[-1].startswith("Was that for me?")


def test_other_requests_work_as_before(mac):
    async def scenario(app):
        await app.say("click the Save button")
        await app.say("scroll down")
        await app.say("what is on my screen")

    app = mac(scenario)
    assert app.lines() == ["click 140 110", "scroll 320 200 0 400"] and len(app.asked) == 1 and not app.lookups()


@pytest.mark.parametrize("words", ["scroll down", "click Save"])
def test_a_request_never_follows_the_user_into_another_app(mac, words):
    async def scenario(app):
        await app.tell("client.state", frontmost_app="Notes")
        await asyncio.sleep(0.3)
        app.said = words
        app.pcm += tone(0.5)
        await asyncio.sleep(0.25)
        await app.tell("client.state", frontmost_app="Mail")
        app.frame("gray")
        await asyncio.sleep(1.4)
        await app.idle()
        assert not app.commands() and "app in front changed" in app.notices()[-1]
        await app.say(words)  # asked again, now for the new app

    assert len(mac(scenario).commands()) == 1


# ------------------------------------------------------------------ privacy
class Guard:
    def __init__(self, tripped="", passes=False):
        self.tripped, self.unknown, self.passes = tripped, False, passes

    def __call__(self, jpeg):
        return self.passes


def holds(app):
    h = app.s.history
    return bool(h and (h.timeline.stats()["frames"] or h._heard)) or bool(app.s.live and app.s.live.targets._seen)


def test_a_guard_trip_clears_the_memory_before_anything_else_runs(mac):
    async def scenario(app):
        await app.say("Mark.")
        memory = app.s.history
        assert holds(app) and memory.timeline.stats()["frames"]
        app.s.frame_guard = Guard("outside the window")
        app.frame("red")  # no await from here on
        assert not holds(app) and memory.timeline.stats()["frames"] == 0
        await app.until(lambda: app.s.live is None)
        assert app.s.history is None

    mac(scenario)


def test_only_frames_past_the_guard_enter(mac):
    async def scenario(app):
        app.screen.cancel()
        before = app.s.history.timeline.stats()
        app.s.frame_guard = Guard()
        app.frame("red")  # held, not tripped
        after = app.s.history.timeline.stats()
        assert after["frames"] == before["frames"] and after["losses"] == before["losses"] + 1
        app.s.frame_guard = Guard(passes=True)
        app.frame("black")
        assert app.s.history.timeline.stats()["frames"] == before["frames"] + 1
        await app.say("Mark.", wait=False)
        app.frame()

    mac(scenario)


async def _switch(app):
    await app.tell("client.state", frontmost_app="Other")


async def _stop(app):
    await app.s.stop()


async def _takeover(app):
    await app.tell("computer.input.nack", scope="user-input", cmd_ids=[], released=[])


async def _display(app):
    await app.tell("media.frame.meta", seq=app.seq, display=2, scale=1.0)


@pytest.mark.parametrize("how", [_switch, _stop, _takeover, _display])
def test_the_memory_is_cleared_and_starts_again(mac, how):
    async def scenario(app):
        app.screen.cancel()
        await app.tell("client.state", frontmost_app="Notes")
        await app.tell("media.frame.meta", seq=app.seq, display=1, scale=1.0)
        app.frame()
        await app.say("Mark.", wait=False)
        app.frame()
        assert holds(app)
        memory = app.s.history
        await how(app)
        assert app.s.history is memory and not holds(app)
        await asyncio.sleep(0.2)
        app.frame("white")
        assert memory.timeline.stats()["frames"] == 1

    mac(scenario)


@pytest.mark.parametrize("how", ["timeline off", "fast off", "live off", "disconnect"])
def test_the_memory_is_gone_when_it_may_not_run(mac, how):
    async def scenario(app):
        await app.say("Mark.")
        memory = app.s.history
        assert holds(app)
        if how == "live off":
            await app.tell("live.stop")
        elif how == "disconnect":
            await app.s.close()
        else:
            await app.tell("live.settings", rev=3, settings={"live_fast_commands": how != "fast off",
                                                             "live_timeline": how != "timeline off"})
        assert app.s.history is None and not memory.timeline.stats()["frames"] and not memory._heard
        assert not (app.s.live and app.s.live.targets._seen)

    mac(scenario)


@pytest.mark.parametrize("how", [_switch, _display])
def test_an_answer_about_a_forgotten_moment_is_not_given(mac, how):
    async def scenario(app):
        app.answers = [{"content": "It was red."}]
        await flash(app)
        app.gate = asyncio.Event()
        await app.say(QUESTION, wait=False)
        await app.until(lambda: app.asked)
        await how(app)
        app.gate.set()
        await app.idle()

    app = mac(scenario)
    assert "It was red." not in app.notices() and "no longer have" in app.notices()[-1]


def test_a_new_connection_knows_nothing_of_the_last_one(mac, tmp_path):
    async def scenario(app):
        await app.say("Mark.")
        assert Session(app.cfg, app).history is None

    mac(scenario)


# ------------------------------------------------------------------ settings and timing
def state(app):
    f = app.of("live.settings")[-1]["features"]["live_timeline"]
    return f["state"], f["reason"]


def test_the_report_follows_the_memory(mac):
    async def scenario(app):
        assert state(app) == ("on", "")
        await app.tell("live.settings", rev=3, settings={"live_timeline": True})
        assert state(app) == ("unavailable", "missing") and app.s.history is None
        await app.tell("live.settings", rev=4, settings={"live_fast_commands": True, "live_timeline": True})
        assert state(app) == ("on", "")
        await app.tell("live.stop")
        assert state(app) == ("ready", "")

    mac(scenario)


def test_switched_off_nothing_is_kept_and_times_are_arrival_times(mac):
    heads = []

    async def scenario(app):
        feed = app.backend.stream.feed
        app.backend.stream.feed = lambda ref, pcm: heads.append(ref.header) or feed(ref, pcm)
        await app.say("Mark.")
        assert app.s.history is None and state(app) == ("off", "")
        assert app.s.newest_ref().header.basis is c.Basis.RECEIPT
        await app.say("click the Save button")

    app = mac(scenario, history=False)
    assert {(h.basis, h.uncertainty_us) for h in heads} == {(c.Basis.RECEIPT, 200_000)}
    assert app.lines() == ["click 140 110"] and not app.lookups()


def test_stamps_survive_the_audio_queue_and_the_brain_waits(mac):
    """Chunks that wait in the queue keep the time at which they were captured."""
    heads = []

    async def scenario(app):
        feed = app.backend.stream.feed
        app.backend.stream.feed = lambda ref, pcm: heads.append((ref.header, app.s.live.clock.now_us())) or feed(ref, pcm)
        app.mic.cancel()
        sent = app.s.live.clock.now_us()
        for i in range(5):
            app.mic_seq += 1
            app.s.media(HEADER.pack(2, app.now() + (i - 4) * 0.04, app.mic_seq) + bytes(CHUNK))
        time.sleep(0.4)  # the event loop is busy
        await asyncio.sleep(0.05)
        assert len(heads) == 5
        for i, (h, fed) in enumerate(heads):
            assert h.basis is not c.Basis.RECEIPT and fed - h.span.end_us > 300_000
            assert abs(h.span.end_us - (sent + (i - 4) * 40_000)) < 100_000
        app.s.media(HEADER.pack(2, app.now(), app.mic_seq) + bytes(CHUNK))  # a repeat
        await asyncio.sleep(0.05)
        assert len(heads) == 5
        samples = app.s.live.mic_samples
        app.s.media(HEADER.pack(2, app.now(), app.mic_seq + 3) + bytes(CHUNK))  # two are missing
        assert app.s.live.mic_samples > samples + CHUNK // 2  # the speech stream sees the hole

    mac(scenario)


def test_frames_are_placed_by_the_clients_clock(mac):
    async def scenario(app):
        app.screen.cancel()
        now = app.s.live.clock.now_us()
        app.frame("red", ts=app.now() - 0.3)  # 300 ms on the way
        head = app.s.newest_ref().header
        assert head.basis is c.Basis.CLIENT and abs(now - 300_000 - head.span.start_us) < 100_000
        assert head.uncertainty_us >= 250_000  # its own delay may also be the clock

    mac(scenario)


# ------------------------------------------------------------------ units
@pytest.mark.parametrize("text, expected", [
    (QUESTION, ("mark", "What color was the light ?")),
    ("When I said mark, what color was the light?", ("mark", "what color was the light?")),
    ("Click the Save button that was there when I said mark.", ("mark", "Click the Save button .")),
    ("What was on screen at the moment I said hello there?", ("hello there", "What was on screen ?")),
    ("As I said click Save", None), ("What color is it now?", None), ("Click Save when I say go", None)])
def test_requests_about_the_past(text, expected):
    assert past(text) == expected


def test_a_bookmark_is_only_the_bare_word():
    assert [is_bookmark(t) for t in ("Mark.", "Okay, mark", "Mark this moment", "Mark Save", "Mark it")] == [
        True, True, True, False, False]


class Screen:
    """Frames on a fake clock: times in ms."""

    def __init__(self):
        self.clock = FakeClock()
        self.t, self.seq = Timeline("s", self.clock), 0

    def at(self, ms, color, noticed=c.Box(x0=0.0, y0=0.0, x1=64.0, y1=40.0), **ref):
        self.clock.set(ms * 1000)
        self.seq += 1
        b = BytesIO()
        im = color if isinstance(color, Image.Image) else Image.new("RGB", (64, 40), color)
        im.save(b, "JPEG")
        head = c.Header(session="s", source=c.Source.SCREEN, seq=self.seq, span=c.Span(start_us=ms * 1000, end_us=ms * 1000),
                        uncertainty_us=50_000, basis=c.Basis.CLIENT, received_us=ms * 1000)
        ref = c.FrameRef(**dict(header=head, width=im.width, height=im.height, display_id=1, geometry_rev=1,
                                target_rev=1) | ref)
        self.t.add_frame(ref, b.getvalue())
        self.t.revise(ref, noticed)
        return self

    def shown(self, ms, error=90):
        got = self.t.shown(ms * 1000, error * 1000)
        return got.reason if isinstance(got, c.Abstention) else [int(i.split(":")[1], 16) for i in got.source_ids]


def test_the_picture_at_a_time_is_the_last_one_before_it():
    s = Screen().at(1000, "black").at(2000, "black").at(2500, "red").at(3500, "black").at(4000, "black")
    assert s.shown(2900) == [3]
    assert s.shown(1900) == [1, 2]
    assert s.shown(3300) is R.AMBIGUOUS  # black could have been there already
    assert s.shown(2600) is R.AMBIGUOUS  # red came only just before
    assert s.shown(900) is R.MISSING
    assert s.shown(3900) is R.LOW_CONFIDENCE  # a change could still be on its way


def test_a_change_that_the_app_did_not_notice_has_no_time():
    """It arrives with a heartbeat, up to a second late. Red and this green are equally bright to the app."""
    green = (0, 128, 0)
    s = Screen().at(0, "red").at(1000, "red").at(2000, green, noticed=None).at(3000, green, noticed=None)
    assert s.shown(1500, 140) is R.GAP
    assert s.shown(500, 140) == [1, 2]  # red was seen on both sides
    assert s.shown(2500, 140) == [3, 4]
    s = Screen().at(1000, "red").at(2000, green, noticed=c.Box(x0=0.0, y0=0.0, x1=5.0, y1=5.0)).at(3000, green)
    assert s.shown(1500, 140) is R.GAP  # it noticed something else
    s = Screen().at(1000, "red")
    s.clock.set(1_900_000)
    assert s.shown(1300, 140) is R.LOW_CONFIDENCE  # no next sighting yet


def drawn(*shapes, size=(1280, 800)):
    """A gray screen with coloured boxes and discs, drawn large and shrunk so that edges are soft, as on a Mac."""
    im = Image.new("RGB", (size[0] * 2, size[1] * 2), (200, 200, 200))
    d = ImageDraw.Draw(im)
    for kind, box, color in shapes:
        getattr(d, kind)([2 * v for v in box], fill=color)
    return im.resize(size, Image.Resampling.LANCZOS)


def shown_between(first, then, noticed):
    """What was on screen at 1450 ms: `first` was seen at 0 and 1000 ms, `then` at 1900 ms with one noticed box."""
    s = Screen()
    everywhere = c.Box(x0=0.0, y0=0.0, x1=1280.0, y1=800.0)
    s.at(0, first, everywhere).at(1000, first, None).at(1900, then, noticed).at(2400, then, None)
    return s.shown(1450, 140)


LIGHT = (600, 360, 680, 440)
CORNERS = [("rectangle", (100, 100, 140, 120), "black"), ("rectangle", (1100, 700, 1140, 720), "black")]


def test_a_missed_change_inside_a_noticed_box_has_no_time():
    """The light turned green unseen. Later, changes in two corners put one box around it."""
    around = c.Box(x0=100.0, y0=100.0, x1=1140.0, y1=720.0)
    red, green = ("ellipse", LIGHT, "red"), ("ellipse", LIGHT, (0, 128, 0))
    assert shown_between(drawn(red), drawn(green, *CORNERS), around) is R.GAP
    assert shown_between(drawn(red), drawn(red, *CORNERS), around) == [1, 2]  # the light did not change


@pytest.mark.parametrize("before, after", [("black", "red"), ("black", "blue"), ("red", "yellow"), ("white", "green"),
                                           ("black", "white")])
def test_a_bright_change_has_a_time_in_spite_of_its_soft_edge(before, after):
    box = c.Box(x0=600.0, y0=360.0, x1=680.0, y1=440.0)
    assert shown_between(drawn(("ellipse", LIGHT, before)), drawn(("ellipse", LIGHT, after)), box) == [1, 2]


def test_holes_moves_and_privacy_make_the_picture_unknown():
    s = Screen().at(1000, "black").at(2000, "red")
    s.seq += 1
    s.at(2800, "red").at(3300, "red")
    assert s.shown(2300) is R.GAP
    s = Screen().at(1000, "black").at(1500, "black", geometry_rev=2).at(2000, "black", geometry_rev=2)
    assert s.shown(1200) is R.GEOMETRY_CHANGED
    s = Screen().at(1000, "black").at(1500, "black", target_rev=2).at(2000, "black", target_rev=2)
    assert s.shown(1200) is R.TARGET_CHANGED
    s = Screen().at(1000, "black").at(3000, "black")  # silent for longer than the app's heartbeat
    assert s.shown(1900) is R.GAP
    s = Screen().at(1000, "black")
    s.t.add(c.Loss(session="s", source=c.Source.SCREEN, count=1, reason=c.LossReason.PRIVACY,
                   span=c.Span(start_us=1_200_000, end_us=1_300_000)))
    s.at(1900, "black").at(2300, "black")
    assert s.shown(1500) is R.GAP
    s.t.clear()
    assert s.shown(1500) in (R.EXPIRED, R.MISSING)


def test_late_metadata_corrects_a_kept_frame():
    s = Screen().at(1000, "black").at(1500, "black").at(2000, "black")
    ref, _ = s.t.frame("screen:2")
    s.t.revise(replace(ref, geometry_rev=2))
    assert s.shown(1200) is R.GEOMETRY_CHANGED


def test_words_leave_the_memory_after_its_horizon():
    clock = FakeClock(5_000_000)
    h = ScreenHistory("s", clock)
    head = c.Header(session="s", source=c.Source.SPEECH, seq=1, span=c.Span(start_us=4_000_000, end_us=4_400_000),
                    uncertainty_us=90_000, basis=c.Basis.SAMPLES, received_us=5_000_000)
    h.hear(SimpleNamespace(header=head, state=c.SpeechState.FINAL, text="Okay, mark.", utterance_id="u1"))
    assert h.when("mark", "u2") == (4_200_000, 290_000)  # "okay" was part of it
    h.hear(SimpleNamespace(header=head, state=c.SpeechState.FINAL, text="Mark.", utterance_id="u1"))
    assert h.when("mark", "u2") == (4_200_000, 90_000)
    clock.advance(9_000_000)
    assert h.when("mark", "u2").reason is R.MISSING and not h._heard

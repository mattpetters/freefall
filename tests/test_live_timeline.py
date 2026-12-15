"""Visual history (live/timeline.py): lookups, abstention, bounds and clearing."""
import os
import random
import threading
from functools import lru_cache
from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from freefall.live import contracts as c
from freefall.live.timeline import HELD, OBSERVED, Timeline
from live_fixtures import FakeClock, load

MS = 1_000
S = 1_000_000
W, H = 1280, 800


@lru_cache(maxsize=None)
def picture(name="A", size=(W, H)):
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    for y in range(20, size[1], 40):
        d.text((20, y), "The quick brown fox " * 8, fill="black")
    color = {"A": (200, 40, 40), "B": (40, 40, 200), "C": (40, 160, 40)}[name[0]]
    d.rectangle((600, 300, 680, 340), fill=color)
    if name.endswith("digit"):
        d.text((900, 600), "8", fill="black")
    out = BytesIO()
    im.save(out, "JPEG", quality=70)
    return out.getvalue()


def ref(seq, us, *, session="s", error=5 * MS, received=None, size=(W, H), geometry=0, target=0):
    return c.FrameRef(
        header=c.Header(session=session, source=c.Source.SCREEN, seq=seq, span=c.Span(start_us=us, end_us=us),
                        uncertainty_us=error, basis=c.Basis.SYNTHETIC, received_us=us if received is None else received),
        width=size[0], height=size[1], display_id=1, geometry_rev=geometry, target_rev=target)


def evidence(us, *, seq=1, value="secret label", expires=None):
    return c.Evidence(header=ref(seq, us).header, source_ids=("screen:1",), confidence=0.9,
                      expires_us=us + 8 * S if expires is None else expires, value=value)


def loss(a, b, source=c.Source.SCREEN):
    return c.Loss(session="s", source=source, span=c.Span(start_us=a, end_us=b), count=1,
                  reason=c.LossReason.SEQUENCE_GAP)


def timeline(*frames, now=None, **limits):
    """Frames are (seq, microseconds, picture name[, ref options])."""
    t = Timeline("s", FakeClock(), **limits)
    for seq, us, name, *options in frames:
        t.clock.set(max(t.clock.us, us))
        t.add_frame(ref(seq, us, **(options[0] if options else {})), picture(name))
    if now is not None:
        t.clock.set(now)
    return t


def why(answer):
    assert isinstance(answer, c.Abstention), answer
    return answer.reason


def test_shared_fixture_finds_the_brief_change_and_abstains_in_the_hole():
    t = Timeline("fixture-1", FakeClock())
    for e in load():
        received = getattr(getattr(e, "header", None), "received_us", t.clock.us)
        t.clock.set(max(t.clock.us, received))
        if isinstance(e, c.FrameRef):
            t.add_frame(e, picture("B" if e.header.seq == 2 else "A"))
        elif isinstance(e, (c.Evidence, c.Loss)):
            t.add(e)
    assert t.at(1_610_000, 50 * MS).source_ids == ("screen:2",)
    assert t.at(1_900_000, 50 * MS).source_ids == ("screen:3",)  # arrived 350 ms late
    assert why(t.at(2_100_000, 50 * MS)) is c.Reason.GAP
    assert why(t.at(3_000_000, 50 * MS)) is c.Reason.GAP  # sequence 3 -> 6, outside the reported loss
    kinds = [type(e) for e in t.recent(8 * S)]
    assert kinds.count(c.FrameRef) == 4 and c.Evidence in kinds and c.Loss in kinds


def test_rapid_a_b_a():
    t = timeline((1, 1000 * MS, "A"), (2, 1250 * MS, "B"), (3, 1500 * MS, "A"))
    assert [t.at(us, 60 * MS).header.seq for us in (1010 * MS, 1240 * MS, 1520 * MS)] == [1, 2, 3]
    assert t.at(1250 * MS, 60 * MS).confidence == OBSERVED
    between = t.at(1125 * MS, 60 * MS)  # no frame near enough to say A or B
    assert between == c.Abstention(reason=c.Reason.AMBIGUOUS, candidates=2)
    assert why(t.at(1250 * MS, 300 * MS)) is c.Reason.AMBIGUOUS  # so vague that all three fit


def test_unchanged_spans_hold_only_when_warranted():
    still = timeline((1, 1 * S, "A"), (2, 2 * S, "A"), (3, 3 * S, "B"))
    held = still.at(1500 * MS, 0)
    assert held.confidence == HELD and set(held.source_ids) == {"screen:1", "screen:2"}
    assert held.header.span == c.Span(start_us=1 * S, end_us=2 * S)
    assert why(still.at(2500 * MS, 0)) is c.Reason.AMBIGUOUS
    assert why(still.at(3500 * MS, 100 * MS)) is c.Reason.MISSING  # nothing seen since
    # The same picture again proves nothing across a skipped frame, a reported loss or a long silence.
    assert why(timeline((1, 1 * S, "A"), (3, 2 * S, "A")).at(1500 * MS, 0)) is c.Reason.GAP
    assert why(timeline((1, 1 * S, "A"), (2, 4 * S, "A")).at(2 * S, 0)) is c.Reason.GAP
    still.add(loss(1400 * MS, 1450 * MS))
    assert why(still.at(1420 * MS, 0)) is why(still.at(1700 * MS, 0)) is c.Reason.GAP
    assert still.at(1 * S, 50 * MS).header.seq == 1


def test_only_a_screen_loss_affects_the_screen():
    t = timeline((1, 1 * S, "A"), (2, 2 * S, "A"))
    t.add(loss(1400 * MS, 1600 * MS, c.Source.MIC))
    assert t.at(1500 * MS, 0).confidence == HELD


def test_reordered_delivery_fills_the_gap_and_corrects_the_neighbours():
    t = timeline((1, 1 * S, "A"), (3, 1500 * MS, "A"))
    assert t.changed("screen:3") == ()
    t.add_frame(ref(2, 1250 * MS, received=1600 * MS), picture("B"))
    assert t.at(1250 * MS, 50 * MS).header.seq == 2
    assert len(t.changed("screen:3")) == 1
    assert [e.header.seq for e in t.recent(8 * S)] == [1, 2, 3]
    t.add_frame(ref(2, 1250 * MS), picture("A"))  # a repeat never replaces
    assert t.dropped[c.LossReason.INVALID] == 1


def test_changed_region_and_small_changes():
    t = timeline((1, 1 * S, "A"), (2, 1250 * MS, "Adigit"), (3, 1500 * MS, "Bdigit"))
    digit, = t.changed("screen:2")
    assert 890 <= digit.x0 < digit.x1 <= 915 and 590 <= digit.y0 < digit.y1 <= 620
    box, = t.changed("screen:3")  # same brightness class, other color
    assert box.x0 <= 600 and box.x1 >= 680 and box.x1 - box.x0 < 110
    assert t.changed("screen:1") == (c.Box(x0=0.0, y0=0.0, x1=1280.0, y1=800.0),)
    assert why(t.changed("screen:9")) is c.Reason.MISSING


def test_compression_noise_is_not_a_change():
    t, again = timeline((1, 1 * S, "A")), BytesIO()
    Image.open(BytesIO(picture())).save(again, "JPEG", quality=70)  # a second generation
    assert again.getvalue() != picture()
    t.clock.set(2 * S)
    t.add_frame(ref(2, 2 * S), again.getvalue())
    assert t.changed("screen:2") == ()


@pytest.mark.parametrize("options, reason", [
    ({"geometry": 1}, c.Reason.GEOMETRY_CHANGED), ({"target": 1}, c.Reason.TARGET_CHANGED)])
def test_geometry_or_target_change_ends_the_span(options, reason):
    t = timeline((1, 1 * S, "A"), (2, 1200 * MS, "A", options))
    assert why(t.at(1100 * MS, 0)) is why(t.at(1100 * MS, 150 * MS)) is reason
    assert t.at(1200 * MS, 50 * MS).header.seq == 2
    assert t.frame("screen:2")[0].geometry_rev == options.get("geometry", 0)


def test_tolerance_must_cover_the_clock_error():
    t = timeline((1, 2 * S, "A", {"error": 500 * MS}))  # arrival time only
    assert why(t.at(2 * S, 100 * MS)) is c.Reason.LOW_CONFIDENCE
    assert t.at(2 * S, 600 * MS).header.uncertainty_us == 500 * MS
    for bad in ((-1, 0), (0, -1), (True, 0), (1.5, 0)):
        with pytest.raises(c.ContractError):
            t.at(*bad)
    assert why(Timeline("s", FakeClock()).at(0, 100)) is c.Reason.MISSING


def test_horizon_expires_frames_evidence_and_losses_even_when_idle():
    t = timeline((1, 1 * S, "A"), (2, 2 * S, "B"))
    t.add(evidence(2 * S))
    t.add(loss(1 * S, 1100 * MS))
    t.clock.set(9500 * MS)
    assert why(t.at(1 * S, 50 * MS)) is why(t.frame("screen:1")) is c.Reason.EXPIRED
    assert t.at(2 * S, 50 * MS).expires_us == 10 * S
    t.clock.set(20 * S)
    t.prune()
    assert t._frames == [] and not t._evidence and not t._losses and t.stats()["image_bytes"] == 0
    t.add_frame(ref(3, 3 * S, received=20 * S), picture())  # too late to matter
    assert t.dropped[c.LossReason.LATE] == 1 and t.recent(8 * S) == []


def noise(size=(W, H)):
    out = BytesIO()
    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(out, "JPEG", quality=70)
    return out.getvalue()


def test_burst_traffic_stays_inside_every_bound():
    """Incompressible frames, so the byte cap is what bites."""
    t, jpeg = Timeline("s", FakeClock(), max_bytes=4 << 20), noise()
    for i in range(1, 121):
        t.clock.set(i * 16 * MS)
        t.add_frame(ref(i, t.clock.us), jpeg)
        t.add(evidence(t.clock.us, seq=i))
        assert t.stats()["image_bytes"] <= 4 << 20 and len(t._frames) <= 64
    held = t.stats()["frames"]
    assert 0 < held < 64 and t.dropped[c.LossReason.CAPACITY] == 120 - held
    assert why(t.at(16 * MS, 8 * MS)) is why(t.frame("screen:1")) is c.Reason.EXPIRED
    assert t.at(t.clock.us, 10 * MS).header.seq == 120
    for e in t._frames:  # the count matches what is really held, and no original is kept
        assert e.size == len(e.thumb) + len(e.print.tobytes()) and Image.open(BytesIO(e.thumb)).size == (640, 400)


def test_count_caps():
    t = timeline(*((i, i * 10 * MS, "A") for i in range(1, 11)), max_frames=4, max_events=3)
    assert [e.header.seq for e in t.recent(8 * S)] == [7, 8, 9, 10]
    for i in range(5):
        t.add(loss(70 * MS + i, 70 * MS + i))
        t.add(evidence(80 * MS, seq=i))
    assert t.stats() | {"image_bytes": 0, "dropped": 0} == {
        "frames": 4, "image_bytes": 0, "evidence": 3, "losses": 3, "dropped": 0}
    assert why(t.at(70 * MS, 0)) is c.Reason.EXPIRED  # a forgotten loss cannot turn into an answer


@pytest.mark.parametrize("event", ["guard trip", "disconnect", "session reset"])
def test_clear_is_immediate_and_late_work_cannot_bring_content_back(event):
    t = timeline((1, 1 * S, "A"), (2, 1250 * MS, "A"))
    t.add(evidence(1 * S))
    t.add(loss(1 * S, 1 * S))
    t.clock.set(1300 * MS)
    t.clear()
    assert not t._frames and not t._evidence and not t._losses and t._bytes == 0
    assert t.recent(8 * S) == [] and why(t.frame("screen:1")) is why(t.at(1 * S, 0)) is c.Reason.MISSING
    t.clock.set(1400 * MS)
    t.add_frame(ref(3, 1290 * MS, received=1400 * MS), picture())  # captured before, delivered after
    t.add(evidence(1250 * MS))  # an observer's answer about a cleared frame
    assert t.recent(8 * S) == [] and t.dropped[c.LossReason.LATE] == 2
    t.add_frame(ref(1, 1400 * MS), picture("B"))  # a new stream may count from 1 again
    assert t.at(1400 * MS, 10 * MS).header.seq == 1


def test_clear_wins_over_a_frame_still_being_decoded(monkeypatch):
    t = timeline(now=1 * S)
    decoding, cleared = threading.Event(), threading.Event()
    load_frame = t._load

    def slow(*args):
        entry = load_frame(*args)
        decoding.set()
        assert cleared.wait(5)
        return entry

    monkeypatch.setattr(t, "_load", slow)
    worker = threading.Thread(target=t.add_frame, args=(ref(1, 1 * S), picture()))
    worker.start()
    assert decoding.wait(5)
    t.clear()
    cleared.set()
    worker.join(5)
    assert not worker.is_alive() and t.stats()["frames"] == 0


@pytest.mark.parametrize("error", [50 * MS, 500 * MS])
def test_frames_at_the_very_start_of_a_session_are_kept(error):
    t = timeline(*((i, i * 20 * MS, "A", {"error": error}) for i in range(5)))
    assert t.stats()["frames"] == 5 and t.at(0, error).header.seq == 0
    t = timeline((0, 0, "A"))
    t.clear()  # a clear at time zero still counts
    t.add_frame(ref(1, 0), picture())
    assert t.stats()["frames"] == 0


@pytest.mark.filterwarnings("error")
def test_an_oversized_image_is_counted_not_raised():
    out, t = BytesIO(), timeline(now=1 * S)
    Image.new("L", (10000, 9000)).save(out, "JPEG")
    t.add_frame(ref(1, 1 * S, size=(100, 100)), out.getvalue())
    assert t.dropped[c.LossReason.INVALID] == 1


def test_bad_input():
    t = timeline(now=1 * S)
    for frame, jpeg in ((ref(1, 1 * S), b"not a jpeg"), (ref(1, 1 * S), picture()[:2000]),
                        (ref(1, 1 * S, size=(640, 400)), picture()), (ref(1, 60 * S), picture())):
        t.add_frame(frame, jpeg)
    assert t.stats()["frames"] == 0 and t.dropped[c.LossReason.INVALID] == 4
    with pytest.raises(c.ContractError):
        t.add_frame(ref(1, 1 * S, session="other"), picture())
    with pytest.raises(c.ContractError):
        t.add(ref(1, 1 * S))
    assert why(t.frame("screen:zz")) is why(t.frame("")) is c.Reason.MISSING


def test_every_answer_is_true_within_tolerance():
    """Random screens, delays, clock errors and lost frames, checked against the truth."""
    rng, answered, wrong, worst = random.Random(4), 0, 0, 0
    for _ in range(12):
        t, now, shown, history = Timeline("s", FakeClock()), S, "A", []
        for seq in range(1, 33):
            now += rng.randrange(200, 300) * MS
            if rng.random() < 0.3:
                shown = rng.choice("ABC")
            history.append((now, shown))
            error = rng.randrange(0, 20) * MS
            t.clock.set(now + 20 * MS)
            if rng.random() < 0.9:
                t.add_frame(ref(seq, now + rng.randint(-error, error), error=error), picture(shown))
        for _ in range(150):
            us, tolerance = rng.randrange(now - 7 * S, now), rng.choice([20, 60, 120]) * MS
            got = t.at(us, tolerance)
            if isinstance(got, c.Abstention):
                continue
            answered += 1
            true_us, name = history[got.header.seq - 1]
            # The picture is the one changed-gated truth shows somewhere in the window.
            visible = {n for (a, n), (b, _) in zip(history, [*history[1:], (now + S, "")])
                       if a <= us + tolerance and b > us - tolerance}
            wrong += name not in visible
            if got.confidence == OBSERVED:
                worst = max(worst, abs(true_us - us) - tolerance)
    assert answered > 300 and wrong == 0 and worst <= 0

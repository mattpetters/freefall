"""Armed sound cues in application audio. Every sound here is generated.

Run this file directly to print onset error and false triggers per sound:
    PYTHONPATH=src:tests .venv/bin/python tests/test_live_acoustics.py
"""
import asyncio
import math
import random
from array import array
from dataclasses import replace

import pytest

from freefall.live import contracts as c
from freefall.live.acoustics import CUE_TTL_US, OnsetCue
from live_fixtures import FakeClock

RATE = c.MEDIA_RATE
CHUNK = 960  # 40 ms, as the app sends
BEATS = [0.6 + 0.5 * k for k in range(10)]  # 120 bpm, seconds


# ------------------------------------------------------------------- sounds
def silence(seconds=6.0):
    return [0.0] * int(seconds * RATE)


def add(out, at, length, fn):
    i = round(at * RATE)
    for k in range(min(round(length * RATE), len(out) - i)):
        out[i + k] += fn(k / RATE)
    return out


def beats(kind, level=0.5, times=BEATS, over=None):
    rng, out = random.Random(1), over or silence()
    shapes = {"click": lambda t: rng.uniform(-1, 1) * math.exp(-t / 0.01),
              "kick": lambda t: math.sin(2 * math.pi * 60 * t) * math.exp(-t / 0.08),
              "tone": lambda t: math.sin(2 * math.pi * 880 * t) * (1 if t < 0.15 else 0)}
    for at in times:
        add(out, at, 0.2, lambda t: level * shapes[kind](t))
    return out


def pad(level=0.05, seconds=6.0):
    """Sustained chord that fades in."""
    return [level / 3 * min(1, i / RATE) * sum(math.sin(2 * math.pi * f * i / RATE) for f in (220, 277, 330))
            for i in range(int(seconds * RATE))]


def speech(level=0.3, seconds=6.0, seed=2, plosives=False):
    """Speech-shaped: voiced harmonics, syllables that swell over 35-70 ms, pauses.
    With plosives, each syllable starts with a short burst, as in "p", "t" or "k"."""
    rng, out, at = random.Random(seed), silence(seconds), 0.2
    while at < seconds - 0.5:
        length, swell, f0 = rng.uniform(0.12, 0.3), rng.uniform(0.035, 0.07), rng.uniform(95, 220)
        loud = level * rng.uniform(0.4, 1)
        add(out, at, length, lambda t: loud / 2 * min(1, t / swell, (length - t) / 0.05)
            * sum(math.sin(2 * math.pi * f0 * n * t) / n for n in range(1, 9)))
        if plosives:
            add(out, at - 0.03, 0.02, lambda t: loud * rng.uniform(-1, 1) * math.exp(-t / 0.005))
        at += length + rng.choice((0.02, 0.05, 0.3))
    return out


def noise(level=0.1, seconds=6.0):
    rng = random.Random(3)
    return [rng.gauss(0, level) * min(1, i / RATE) for i in range(int(seconds * RATE))]


def chunks(sound, size=CHUNK):
    pcm = array("h", (max(-32768, min(32767, round(v * 32767))) for v in sound))
    return [pcm[i:i + size].tobytes() for i in range(0, len(pcm), size)]


# ------------------------------------------------------------------ plumbing
class Rig:
    """Feeds chunks in order, as if each arrived when its last sample was captured."""

    def __init__(self, uncertainty_us=0):
        self.clock = FakeClock()
        self.cue = OnsetCue("s_1", self.clock)
        self.seq = self.sample = 0
        self.uncertainty_us = uncertainty_us

    def ref(self, pcm, start_us=None, **change):
        n = len(pcm) // 2
        start = self.sample * 1_000_000 // RATE if start_us is None else start_us
        end = start + n * 1_000_000 // RATE
        self.seq += 1
        head = c.Header(session="s_1", source=c.Source.PLAYBACK, seq=self.seq, span=c.Span(start_us=start, end_us=end),
                        uncertainty_us=self.uncertainty_us, basis=c.Basis.SYNTHETIC, received_us=end)
        ref = c.AudioRef(header=replace(head, **change), rate=RATE, first_sample=self.sample, samples=n)
        self.sample += n
        self.clock.set(max(end, self.clock.us))
        return ref

    def play(self, sound, size=CHUNK, rearm=False):
        found = []
        for pcm in chunks(sound, size):
            got = self.cue.feed(self.ref(pcm), pcm)
            found += got
            if got and rearm:
                self.cue.arm("onset", self.clock.us + 60_000_000)
        return found


def detect(sound, size=CHUNK):
    rig = Rig()
    rig.cue.arm("onset", 60_000_000)
    return [e.header.span.start_us for e in rig.play(sound, size, rearm=True)]


def compare(found, times=BEATS, window_us=50_000):
    """(signed errors in us of matched beats, missed beats, false triggers)"""
    want = [round(t * 1_000_000) for t in times]
    errors = [min((f - w for f in found), key=abs) for w in want if any(abs(f - w) <= window_us for f in found)]
    false = [f for f in found if all(abs(f - w) > window_us for w in want)]
    return errors, len(want) - len(errors), len(false)


def mixed(*sounds):
    return [sum(v) for v in zip(*sounds)]


SOUNDS = {  # name: (make, beats in it)
    "click": (lambda: beats("click"), BEATS),
    "kick": (lambda: beats("kick"), BEATS),
    "tone": (lambda: beats("tone"), BEATS),
    "quiet click": (lambda: beats("click", 0.03), BEATS),
    "click over music": (lambda: mixed(beats("click"), pad()), BEATS),
    "kick over music": (lambda: mixed(beats("kick"), pad()), BEATS),
    "click over quiet speech": (lambda: mixed(beats("click", 0.8), speech(0.05)), BEATS),
    "click over loud speech": (lambda: mixed(beats("click"), speech()), BEATS),
    "silence": (silence, []),
    "speech alone": (speech, []),
    "speech with plosives": (lambda: speech(plosives=True), []),  # a known limit: reported, not asserted
    "music alone": (pad, []),
    "noise alone": (noise, []),
}


# ----------------------------------------------------------------- detection
@pytest.mark.parametrize("name", ["click", "kick", "tone", "quiet click", "click over music", "kick over music",
                                  "click over quiet speech"])
def test_every_beat_is_found_within_five_milliseconds(name):
    make, times = SOUNDS[name]
    errors, missed, false = compare(detect(make()), times)
    assert (missed, false) == (0, 0)
    assert max(map(abs, errors)) <= 5_000


@pytest.mark.parametrize("name", ["silence", "speech alone", "music alone", "noise alone"])
def test_silence_speech_and_steady_sound_do_not_trigger(name):
    assert detect(SOUNDS[name][0]()) == []


@pytest.mark.parametrize("size", [1, 119, 480, 4800])
def test_chunk_size_does_not_change_the_result(size):
    sound = beats("click", times=[0.6])[:RATE]
    [at] = detect(sound, size)
    assert at == pytest.approx(600_000, abs=100)


def test_evidence_names_its_source_chunks_and_expires():
    rig = Rig(uncertainty_us=2_000)
    rig.cue.arm("onset", 30_000_000)
    [heard] = rig.play(beats("click"))
    at = heard.header.span.start_us
    assert heard.header.source is c.Source.ACOUSTIC and heard.value == "onset"
    assert heard.header.uncertainty_us == 7_000  # the chunk's own error plus one hop
    assert heard.source_ids[0] == f"playback:{at * RATE // 1_000_000 // CHUNK + 1:x}"
    assert 0.5 <= heard.confidence <= 1 and heard.expires_us == at + CUE_TTL_US
    assert c.load_event(c.dump_event(heard)) == heard


def test_timing_follows_each_chunk_when_the_audio_clock_drifts():
    rig = Rig()
    rig.cue.arm("onset", 60_000_000)
    ppm, found = 500, []
    for pcm in chunks(beats("click")):
        true_start = rig.sample * 1_000_000 // RATE * (1_000_000 + ppm) // 1_000_000
        got = rig.cue.feed(rig.ref(pcm, start_us=true_start), pcm)
        found += [e.header.span.start_us for e in got]
        if got:
            rig.cue.arm("onset", 60_000_000)
    errors, missed, false = compare(found, [t * (1 + ppm / 1e6) for t in BEATS])
    assert (missed, false) == (0, 0) and max(map(abs, errors)) <= 1_000


# ---------------------------------------------------------------- arm, disarm
def test_nothing_fires_unless_armed_and_a_cue_fires_once():
    rig = Rig()
    assert rig.play(beats("click")) == []
    rig.cue.arm("onset", rig.clock.us + 30_000_000)
    assert len(rig.play(beats("click"))) == 1
    assert not rig.cue.armed


def test_disarm_drops_the_request_and_the_audio():
    rig = Rig()
    rig.cue.arm("onset", 30_000_000)
    rig.play(silence(0.5))
    rig.cue.disarm()
    assert not rig.cue.armed and not rig.cue._hops and not rig.cue._rest
    assert rig.play(beats("click")) == []


def test_an_expired_cue_never_fires():
    rig = Rig()
    rig.cue.arm("onset", 500_000)  # the first beat is at 600 ms
    assert rig.play(beats("click")) == []
    assert not rig.cue.armed


def test_sound_captured_before_arming_never_fires():
    rig = Rig()
    rig.clock.set(700_000)
    rig.cue.arm("onset", 30_000_000)  # the 600 ms beat is still in the pipe
    [heard] = rig.play(beats("click"))
    assert heard.header.span.start_us == pytest.approx(1_100_000, abs=5_000)


def test_audio_that_arrives_too_late_never_fires():
    rig = Rig()
    rig.cue.arm("onset", 30_000_000)
    rig.clock.set(CUE_TTL_US + 5_200_000)  # every beat is over a second old
    assert rig.play(beats("click")) == []


@pytest.mark.parametrize("label, expires", [("speech", 10), ("", 10), ("onset", 0), ("onset", 1.5), ("onset", True)])
def test_a_bad_request_is_refused_and_leaves_nothing_armed(label, expires):
    rig = Rig()
    rig.clock.set(1)
    rig.cue.arm("onset", 100)
    with pytest.raises(c.ContractError):
        rig.cue.arm(label, expires)
    assert not rig.cue.armed


def test_a_gap_restarts_the_quiet_period():
    """Silence, lost audio, then loud music already playing: that is no beat."""
    rig = Rig()
    rig.cue.arm("onset", 30_000_000)
    rig.play(silence(0.4))
    rig.sample += 12_000  # half a second lost
    tone = [0.5 * math.sin(2 * math.pi * 440 * i / RATE) for i in range(RATE)]
    assert rig.play(tone) == []


# ------------------------------------------- playback never authorizes anything
def test_microphone_and_foreign_audio_are_refused():
    """One source per cue, so speakers heard by the microphone cannot fire it twice."""
    rig = Rig()
    rig.cue.arm("onset", 30_000_000)
    pcm = chunks(silence(0.04))[0]
    for change in (dict(source=c.Source.MIC), dict(session="s_2")):
        with pytest.raises(c.ContractError):
            rig.cue.feed(rig.ref(pcm, **change), pcm)
    with pytest.raises(c.ContractError):
        rig.cue.feed(rig.ref(pcm), pcm[:-2])


def test_a_cue_or_playback_cannot_become_a_command():
    rig = Rig()
    rig.cue.arm("onset", 30_000_000)
    [heard] = rig.play(beats("click"))
    playback = rig.ref(chunks(silence(0.04))[0]).header

    def command(header):
        return c.SpeechUpdate(header=header, utterance_id="utt:1", generation=0, state=c.SpeechState.FINAL,
                              text="press enter", directed=True, complete=True)

    assert command(replace(playback, source=c.Source.SPEECH)).complete  # only the source is wrong below
    for header in (heard.header, playback):
        with pytest.raises(ValueError):
            command(header)


@pytest.mark.parametrize("live", [True, False])
def test_todays_brain_never_gives_application_audio_to_speech_recognition(live):
    from freefall.config import Config
    from freefall.server.session import HEADER, Session

    heard = []

    class Backend:
        def feed_audio(self, pcm):
            heard.append(pcm)

    session = Session(Config())
    session.live = Backend() if live else None
    pcm = chunks(beats("click"))[0]
    with pytest.raises(ValueError):
        session.media(HEADER.pack(c.MEDIA_PLAYBACK, 0.0, 1) + pcm)
    assert heard == [] and not session.audio


if __name__ == "__main__":
    print(f"{'sound':<26}{'beats':>6}{'missed':>8}{'false':>7}{'mean err ms':>13}{'worst ms':>10}")
    for name, (make, times) in SOUNDS.items():
        errors, missed, false = compare(detect(make()), times)
        ms = [abs(e) / 1000 for e in errors]
        print(f"{name:<26}{len(times):>6}{missed:>8}{false:>7}"
              + (f"{sum(ms) / len(ms):>13.2f}{max(ms):>10.2f}" if ms else f"{'-':>13}{'-':>10}"))

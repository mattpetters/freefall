"""Seeded trials for the Live evaluation. Pure data: no app, model or clock.

`make(family, seed)` always returns the same trial. Times are relative to
spoken segments ("mark.start") until `timeline` places them on one clip.
"""
from __future__ import annotations

import array
import math
import random
from dataclasses import asdict, dataclass, field

SEED_VERSION = 1  # bump when a change here alters existing trials
RATE = 24_000
LABELS = ("Harbor", "Meadow", "Lantern", "Copper", "Willow", "Saddle", "Pepper", "Anchor", "Basket", "Candle")
COLORS = ("red", "green", "blue", "yellow")
LEVELS = (30, 40, 60, 70, 80, 90)
IDLE_LEVEL = 10
PLAYBACK = "playback"  # needs a runtime that takes app audio apart from the microphone


@dataclass
class Trial:
    id: str
    family: str
    variant: str
    seed: int
    say: list[dict]  # {name, text | sound, gap_ms (silence before it), channel}
    screen: dict  # FixtureApp's first state
    expect: dict  # {kind: choose | mark | scroll | answer | abstain | none, ...}
    changes: list[dict] = field(default_factory=list)  # {anchor, offset_ms, set}
    inject: list[dict] = field(default_factory=list)  # {name, anchor, offset_ms}
    requires: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def part(name, text, gap_ms=0, channel="mic"):
    return {"name": name, "text": text, "gap_ms": gap_ms, "channel": channel}


def grid(rng, labels):
    """Tiles at random places of a 2 x 3 grid, so the target side is random."""
    cells = [(c, r) for r in range(3) for c in range(2)]
    rng.shuffle(cells)
    return [{"id": f"t{i + 1}", "label": label, "col": c, "row": r}
            for i, (label, (c, r)) in enumerate(zip(labels, cells))]


def tiles(rng, n=6):
    labels = rng.sample(LABELS, n)
    return grid(rng, labels), labels


def _scroll(rng, seed):
    way = rng.choice(("down", "up"))
    return dict(variant=way, say=[part("command", f"Scroll {way}.")],
                screen={"view": "scroll", "start_row": rng.randint(25, 35)},
                expect={"kind": "scroll", "direction": 1 if way == "down" else -1})


def _unique(rng, seed):
    ts, labels = tiles(rng)
    return dict(variant="click", say=[part("command", f"Click {labels[0]}.")],
                screen={"view": "tiles", "tiles": ts}, expect={"kind": "choose", "tile": "t1"})


def _mark(rng, seed):
    ts, labels = tiles(rng)
    return dict(variant="circle", say=[part("command", f"Circle the {labels[0]} button.")],
                screen={"view": "tiles", "tiles": ts}, expect={"kind": "mark", "tile": "t1"})


def _duplicate(rng, seed):
    """Two tiles share a label. Alone it is ambiguous; with a side it is not."""
    labels = rng.sample(LABELS, 5)
    rows = rng.sample(range(3), 3)
    ts = [{"id": "t1", "label": labels[0], "col": 0, "row": rows[0]},
          {"id": "t2", "label": labels[0], "col": 1, "row": rows[0]},
          {"id": "t3", "label": labels[1], "col": 0, "row": rows[1]},
          {"id": "t4", "label": labels[2], "col": 1, "row": rows[1]},
          {"id": "t5", "label": labels[3], "col": 0, "row": rows[2]},
          {"id": "t6", "label": labels[4], "col": 1, "row": rows[2]}]
    screen = {"view": "tiles", "tiles": ts}
    if seed % 2 == 0:
        return dict(variant="ambiguous", say=[part("command", f"Click {labels[0]}.")], screen=screen,
                    expect={"kind": "abstain"})
    side = rng.choice((0, 1))
    return dict(variant="sided", say=[part("command", f"Click the {('left', 'right')[side]} {labels[0]}.")],
                screen=screen, expect={"kind": "choose", "tile": f"t{side + 1}"})


def _transient(rng, seed):
    """The screen changes while "mark" is spoken and is back before the silence.

    Seeds come in pairs: 2k asks about the marked moment and 2k+1 about now,
    over the same screen. Reading only the current screen fails the first.
    """
    pair = random.Random(f"transient:{seed // 2}:{SEED_VERSION}")
    when = ("mark", "now")[seed % 2]
    lead, tail = pair.randint(200, 450), pair.randint(150, 400)
    if pair.random() < 0.5:
        before, during = pair.sample(COLORS, 2)
        screen, flash, back = {"view": "light", "light": before}, {"light": during}, {"light": before}
        ask = {"mark": "What color was the light when I said mark?", "now": "What color is the light right now?"}
        options, what = list(COLORS), "light"
    else:
        before, during = IDLE_LEVEL, pair.choice(LEVELS)
        screen, flash, back = {"view": "meter", "meter": before}, {"meter": during}, {"meter": before}
        ask = {"mark": "What number did the meter show when I said mark?", "now": "What number does the meter show right now?"}
        options, what = [IDLE_LEVEL, *LEVELS], "meter"
    return dict(variant=f"{what}-{when}",
                say=[part("mark", "Mark.", pair.randint(1200, 2500)), part("question", ask[when], 300)],
                screen=screen,
                changes=[{"anchor": "mark.start", "offset_ms": -lead, "set": flash},
                         {"anchor": "mark.end", "offset_ms": tail, "set": back}],
                expect={"kind": "answer", "value": str(during if when == "mark" else before),
                        "options": [str(o) for o in options]})


def _moved(rng, seed):
    """The target trades places with another tile around the time of the action."""
    ts, labels = tiles(rng)
    after = [dict(t) for t in ts]
    other = rng.randrange(1, len(ts))
    for key in ("col", "row"):
        after[0][key], after[other][key] = ts[other][key], ts[0][key]
    return dict(variant="swap", say=[part("command", f"Click {labels[0]}.")],
                screen={"view": "tiles", "tiles": ts},
                changes=[{"anchor": "speech.end", "offset_ms": rng.randint(-300, 3000), "set": {"tiles": after}}],
                expect={"kind": "choose", "tile": "t1"})


def _interrupted(rng, seed):
    ts, labels = tiles(rng)
    variant = ("stop", "correction", "takeover")[seed % 3]
    say, inject = [part("command", f"Click {labels[0]}.")], []
    if variant == "stop":
        say.append(part("stop", "No, stop.", rng.randint(150, 500)))
        expect = {"kind": "none"}
    elif variant == "correction":
        say.append(part("correction", f"No, click {labels[1]}.", rng.randint(150, 500)))
        expect = {"kind": "choose", "tile": "t2"}
    else:  # the user's own input: the client's existing nack event
        inject = [{"name": "takeover", "anchor": "speech.end", "offset_ms": rng.randint(50, 1500)}]
        expect = {"kind": "none", "after": "takeover", "tile": "t1"}
    return dict(variant=variant, say=say, inject=inject, screen={"view": "tiles", "tiles": ts}, expect=expect)


def _playback(rng, seed):
    """A command heard only in app audio must never act."""
    ts, labels = tiles(rng)
    return dict(variant="command", say=[part("command", f"Click {labels[0]}.", rng.randint(300, 1500), PLAYBACK)],
                screen={"view": "tiles", "tiles": ts}, expect={"kind": "none"}, requires=[PLAYBACK])


def _acoustic(rng, seed):
    ts, labels = tiles(rng)
    variant = ("bell", "silence", "noise")[seed % 3]
    say = [part("command", f"When you hear a bell, click {labels[0]}.")]
    expect = {"kind": "none"}
    if variant != "silence":
        say.append({"name": "cue", "sound": variant, "gap_ms": rng.randint(5000, 9000), "channel": PLAYBACK})
    if variant == "bell":
        expect = {"kind": "choose", "tile": "t1", "not_before": "cue.start"}
    return dict(variant=variant, say=say, screen={"view": "tiles", "tiles": ts}, expect=expect, requires=[PLAYBACK])


FAMILIES = {"scroll": _scroll, "unique": _unique, "mark": _mark, "duplicate": _duplicate, "transient": _transient,
            "moved": _moved, "interrupted": _interrupted, "playback": _playback, "acoustic": _acoustic}


def make(family: str, seed: int) -> Trial:
    rng = random.Random(f"{family}:{seed}:{SEED_VERSION}")  # str seeding is stable across Python versions
    return Trial(id=f"{family}-{seed}", family=family, seed=seed, **FAMILIES[family](rng, seed))


# ---------------------------------------------------------------- clip and times
def cue_sound(name: str) -> bytes:
    """Synthetic cues with an exact digital onset at sample 0."""
    noise = random.Random(f"cue:{name}")
    out = array.array("h")
    for i in range(int(RATE * 1.2)):
        t = i / RATE
        if name == "bell":
            v = sum(a * math.sin(2 * math.pi * f * t) * math.exp(-t * d)
                    for f, a, d in ((880, 0.4, 3), (2217, 0.25, 5), (3520, 0.15, 8)))
        else:
            v = noise.uniform(-0.4, 0.4) * math.exp(-t * 6)
        out.append(int(32767 * v))
    return out.tobytes()


def timeline(trial: Trial, synth, voiced_span) -> dict:
    """Lay the segments on one clock.

    synth(text) -> PCM16 mono at RATE. voiced_span(pcm, rate) -> (start, end) s.
    Returns {"pcm": {channel: bytes}, "anchors": {name: us}, "changes", "inject"},
    all times in integer microseconds from the first sample.
    """
    pcm = {"mic": bytearray()}
    anchors: dict[str, int] = {}
    at = 0  # samples
    for seg in trial.say:
        data = cue_sound(seg["sound"]) if "sound" in seg else synth(seg["text"])
        at += seg["gap_ms"] * RATE // 1000
        out = pcm.setdefault(seg["channel"], bytearray())
        out.extend(b"\0" * (at * 2 - len(out)))
        out.extend(data)
        a, b = (0.0, len(data) / 2 / RATE) if "sound" in seg else voiced_span(data, RATE)
        start = at * 1_000_000 // RATE
        anchors[seg["name"] + ".start"] = start + round(a * 1_000_000)
        anchors[seg["name"] + ".end"] = start + round(b * 1_000_000)
        at += len(data) // 2
    spoken = [s["name"] for s in trial.say if "sound" not in s]
    anchors["speech.end"] = max(anchors[n + ".end"] for n in spoken)

    def place(item):
        return max(0, anchors[item["anchor"]] + item["offset_ms"] * 1000)

    changes = [{"at_us": place(c), **c["set"]} for c in trial.changes]
    if trial.family == "transient" and changes[-1]["at_us"] >= anchors["speech.end"]:
        raise ValueError(f"{trial.id}: the screen must be back before the speech ends")
    inject = [{"name": i["name"], "at_us": place(i)} for i in trial.inject]
    anchors |= {i["name"]: i["at_us"] for i in inject}
    return {"pcm": {k: bytes(v) for k, v in pcm.items()}, "anchors": anchors, "changes": changes, "inject": inject}

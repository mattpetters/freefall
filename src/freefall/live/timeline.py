"""Short, bounded, in-memory history of what the screen showed and when.

`Timeline` implements `contracts.TimelineIndex`. It keeps small copies of frames
the privacy guard already admitted, never the originals, and writes nothing to
disk. The runtime's `FrameRing` stays the source of current frames.

    timeline = Timeline(session_id, SessionMicros(session.clock))
    timeline.add_frame(ref, jpeg)              # only after the privacy guard
    found = timeline.at(spoken_us, 150_000)    # Evidence, or Abstention: ask the user
    timeline.clear()                           # guard trip, stop, disconnect, reset

`at` answers only if the picture it names was on screen within `tolerance_us` of
the time asked, counting the worst-case clock error, and no different picture
could also have been. A tolerance below the frames' own uncertainty therefore
finds nothing except inside an unchanged span.
"""
from __future__ import annotations

import threading
from bisect import insort
from collections import Counter, deque
from dataclasses import dataclass, replace
from io import BytesIO
from typing import Sequence

from PIL import Image, ImageChops, ImageFilter

from ..capture.gate import downscale, encode_jpeg, fit_size
from .contracts import (
    MAX_INT, Abstention, Box, Clock, ContractError, Evidence, FrameRef, Header, Loss, LossReason, Reason, Source, Span,
)

MAX_PIXELS = 16_000_000  # same limit as Session.media
PRINT_EDGE = 320  # long edge of the copy used to compare two frames
DIFFERENT = [255 if v > 12 else 0 for v in range(256)] * 3  # above JPEG noise, per color channel
# The brightness in which the app looks for changes (FrameGate.swift). It needs a step of more than 6.
# Two more here, because JPEG and shrinking move a value a little.
APP_LUMA = (77 / 256, 150 / 256, 29 / 256, 0)
APP_SEES = [255 if v > 8 else 0 for v in range(256)]
OBSERVED, HELD = 1.0, 0.9  # confidence: seen directly, or unchanged between two sightings


@dataclass(eq=False)
class _Entry:
    ref: FrameRef
    thumb: bytes
    print: Image.Image  # small RGB copy for comparison
    size: int
    changed: tuple[Box, ...] = ()  # against the frame kept before it
    noticed: Box | None = None  # where the app itself saw a change when it sent this frame

    @property
    def seq(self) -> int:
        return self.ref.header.seq

    @property
    def start(self) -> int:
        return self.ref.header.span.start_us

    @property
    def end(self) -> int:
        return self.ref.header.span.end_us

    @property
    def error(self) -> int:
        return self.ref.header.uncertainty_us


def _view(ref: FrameRef) -> tuple[int, ...]:
    return ref.target_rev, ref.geometry_rev, ref.display_id, ref.width, ref.height


def _difference(a: _Entry, b: _Entry) -> tuple[Box, ...]:
    """Box in `b`'s pixels around everything that differs; () when they look the same."""
    w, h = b.ref.width, b.ref.height
    if _view(a.ref) != _view(b.ref):
        return (Box(x0=0.0, y0=0.0, x1=float(w), y1=float(h)),)
    box = ImageChops.difference(a.print, b.print).point(DIFFERENT).getbbox()
    if box is None:
        return ()
    sx, sy = w / b.print.width, h / b.print.height
    return (Box(x0=box[0] * sx, y0=box[1] * sy, x1=min(w, box[2] * sx), y1=min(h, box[3] * sy)),)


class Timeline:
    """`TimelineIndex` for one session. Thread-safe.

    `max_hold_us` is the longest silence between two equal, consecutive frames
    that still counts as "nothing changed". The client repeats an unchanged
    frame about every second, so a longer silence means it could not see.
    """

    def __init__(self, session: str, clock: Clock, *, horizon_us: int = 8_000_000, max_frames: int = 64,
                 max_bytes: int = 24 << 20, max_events: int = 256, thumb_edge: int = 640,
                 max_hold_us: int = 1_500_000):
        if min(horizon_us, max_frames, max_bytes, max_events, thumb_edge) <= 0 or max_hold_us < 0:
            raise ValueError("timeline limits must be positive")
        self.session, self.clock = session, clock
        self.horizon_us, self.max_hold_us = horizon_us, max_hold_us
        self.max_frames, self.max_bytes, self.max_events = max_frames, max_bytes, max_events
        self.thumb_edge = thumb_edge
        self.dropped: Counter[LossReason] = Counter()  # for telemetry: counts only
        self._lock = threading.Lock()
        self._cleared_us: int | None = None  # nothing captured up to here may come back
        self._empty()

    def _empty(self) -> None:
        self._frames: list[_Entry] = []  # by sequence number
        self._evidence: deque[Evidence] = deque()
        self._losses: deque[Loss] = deque()
        self._bytes = 0
        self._gone_us = self._gone_seq = -1  # newest time and frame no longer covered

    # ------------------------------------------------------------------ input
    def add_frame(self, ref: FrameRef, jpeg: bytes) -> None:
        """Index one frame the privacy guard admitted. Unusable frames are counted in `dropped`."""
        if not isinstance(ref, FrameRef):
            raise ContractError("not a frame")
        self._own(ref.header.session)
        entry = self._load(ref, jpeg)  # decoding stays outside the lock
        with self._lock:
            now = self._prune()
            if entry is None or any(e.seq == ref.header.seq for e in self._frames):
                self.dropped[LossReason.INVALID] += 1
                return
            if not self._admit(ref.header, now):
                return
            insort(self._frames, entry, key=lambda e: e.seq)
            self._bytes += entry.size
            self._compare(entry)
            while len(self._frames) > self.max_frames or self._bytes > self.max_bytes:
                self._forget(self._frames[0])
                self.dropped[LossReason.CAPACITY] += 1

    def revise(self, ref: FrameRef, noticed: Box | None = None) -> None:
        """Complete a kept frame with its metadata, which arrives after its picture. `noticed` is
        where the app saw a change. None: it saw none (a heartbeat), or did not say."""
        with self._lock:
            entry = next((e for e in self._frames if e.seq == ref.header.seq), None)
            if entry is not None:
                entry.noticed = noticed
                if entry.ref != ref:
                    entry.ref = ref
                    self._compare(entry)

    def add(self, event: Evidence | Loss) -> None:
        if not isinstance(event, (Evidence, Loss)):
            raise ContractError("the timeline takes evidence and losses")
        self._own(event.session if isinstance(event, Loss) else event.header.session)
        with self._lock:
            now = self._prune()
            if isinstance(event, Loss):
                self._losses.append(event)
                if len(self._losses) > self.max_events:
                    # Without the record a lookup there could look safe.
                    self._gone_us = max(self._gone_us, self._losses.popleft().span.end_us)
                    self.dropped[LossReason.CAPACITY] += 1
            elif event.expires_us <= now:
                self.dropped[LossReason.LATE] += 1
            elif self._admit(event.header, now):
                self._evidence.append(event)
                if len(self._evidence) > self.max_events:
                    self._evidence.popleft()
                    self.dropped[LossReason.CAPACITY] += 1

    def clear(self) -> None:
        """Drop every buffer now, and refuse late arrivals captured before now."""
        with self._lock:
            self._cleared_us = self.clock.now_us()
            self._empty()

    def prune(self) -> None:
        """Drop what is past the horizon. Every call does this; use it when the stream is idle."""
        with self._lock:
            self._prune()

    # ---------------------------------------------------------------- lookups
    def at(self, us: int, tolerance_us: int) -> Evidence | Abstention:
        """Which frame shows the screen at `us`, or why that is not known."""
        for v in (us, tolerance_us):
            if type(v) is not int or not 0 <= v <= MAX_INT:
                raise ContractError("time is out of range")

        def no(reason: Reason, candidates: int = 0) -> Abstention:
            return Abstention(reason=reason, candidates=candidates)

        with self._lock:
            now = self._prune()
            lo, hi = us - tolerance_us, us + tolerance_us
            if us < now - self.horizon_us or max(0, lo) <= self._gone_us:
                return no(Reason.EXPIRED)
            if any(x.source is Source.SCREEN and x.span.start_us <= hi and x.span.end_us >= lo for x in self._losses):
                return no(Reason.GAP)
            runs = self._runs()
            possible = [r for r in runs if r[0].start - r[0].error <= hi and r[-1].end + r[-1].error >= lo]
            sure = [r for r in possible if r[0].start + r[0].error <= hi and r[-1].end - r[-1].error >= lo]
            if not possible:
                before = next((r for r in reversed(runs) if r[-1].end < us), None)
                after = next((r for r in runs if r[0].start > us), None)
                if before is None or after is None:
                    return no(Reason.MISSING)
                a, b = before[-1], after[0]
                if b.seq != a.seq + 1 or not _difference(a, b):
                    return no(Reason.GAP)
                return no(self._conflict([a, b]), 2)
            nearest = [min(r, key=lambda e: self._distance(e, us)) for r in possible]
            if any(_difference(nearest[0], e) for e in nearest[1:]):
                return no(self._conflict(nearest), len(nearest))
            if not sure:
                return no(Reason.LOW_CONFIDENCE, len(possible))
            return self._answer(min(sure, key=lambda r: min(self._distance(e, us) for e in r)), us, tolerance_us)

    def shown(self, us: int, error_us: int, every_us: int = 250_000) -> Evidence | Abstention:
        """Which picture was on screen at `us`, give or take `error_us`, or why that is not known.

        `at` needs a sighting close to the time. This also answers between two sightings. Between two
        equal ones the picture counts as unchanged. Between two different ones it depends on who
        saw the change: the app sends a change that it notices within `every_us` (4 frames a second),
        so the old picture was there until then. It misses some changes (equal brightness, or small),
        and those arrive up to a second late, with a heartbeat or with another change. If `_noticed`
        finds such a part, and while there is no next sighting, this abstains. `_noticed` does not find
        all of them. `source_ids` names every frame that showed the picture.
        """
        # ponytail: 4 frames a second is the app's setting, not a promise. If the app can be slower,
        # it must report its rate, or a change that came late is dated too late here.
        for v in (us, error_us, every_us):
            if type(v) is not int or not 0 <= v <= MAX_INT:
                raise ContractError("time is out of range")

        def no(reason: Reason, candidates: int = 0) -> Abstention:
            return Abstention(reason=reason, candidates=candidates)

        with self._lock:
            now = self._prune()
            lo, until = us - error_us, us + error_us + every_us
            if us < now - self.horizon_us or max(0, lo) <= self._gone_us:
                return no(Reason.EXPIRED)
            if until > now:
                return no(Reason.LOW_CONFIDENCE)  # a change may still be on its way
            runs = self._runs()
            before = [i for i, r in enumerate(runs) if r[0].start + r[0].error <= lo]
            if not before:
                return no(Reason.MISSING)
            run, rest = runs[before[-1]], runs[before[-1] + 1:]
            last = run[-1]
            rivals = [r[0] for r in rest if r[0].start - r[0].error <= until]
            if any(_difference(last, e) for e in rivals):
                return no(self._conflict([last, *rivals]), 1 + len(rivals))
            if last.start - last.error <= until:  # nothing may be missing from there to the next sighting
                if not rest:
                    return no(Reason.LOW_CONFIDENCE)
                after = rest[0][0]
                if (rivals or after.start - last.end > self.max_hold_us or after.seq != last.seq + 1
                        or not self._noticed(last, after)
                        or any(x.source is Source.SCREEN and x.span.start_us <= until and x.span.end_us >= last.end
                               for x in self._losses)):
                    return no(Reason.GAP)
            return replace(self._answer(run, us, error_us), confidence=HELD, source_ids=tuple(e.ref.header.id for e in run[-64:]))

    def frame(self, frame_id: str) -> tuple[FrameRef, bytes] | Abstention:
        """The original frame's reference with its kept thumbnail (JPEG)."""
        with self._lock:
            e = self._find(frame_id)
            return e if isinstance(e, Abstention) else (e.ref, e.thumb)

    def changed(self, frame_id: str) -> tuple[Box, ...] | Abstention:
        """What differs from the frame kept before it, in this frame's pixels.

        () means it looks the same. The whole frame is returned when there was
        nothing comparable before it. Small, faint changes can be missed.
        """
        with self._lock:
            e = self._find(frame_id)
            return e if isinstance(e, Abstention) else e.changed

    def recent(self, duration_us: int) -> Sequence[FrameRef | Evidence | Loss]:
        """Everything that touches the last `duration_us`, oldest first."""
        if type(duration_us) is not int or duration_us < 0:
            raise ContractError("duration is out of range")
        with self._lock:
            since = self._prune() - min(duration_us, self.horizon_us)
            spans = [(e.ref.header.span, e.ref) for e in self._frames]
            spans += [(e.header.span, e) for e in self._evidence]
            spans += [(x.span, x) for x in self._losses]
            return [item for span, item in sorted(spans, key=lambda p: p[0].start_us) if span.end_us >= since]

    def stats(self) -> dict[str, int]:
        """Sizes only, safe for telemetry."""
        with self._lock:
            return {"frames": len(self._frames), "image_bytes": self._bytes, "evidence": len(self._evidence),
                    "losses": len(self._losses), "dropped": sum(self.dropped.values())}

    # --------------------------------------------------------------- internal
    def _own(self, session: str) -> None:
        if session != self.session:
            raise ContractError("event belongs to another session")

    def _compare(self, entry: _Entry) -> None:
        i = self._frames.index(entry)
        for j in (i, i + 1):  # a late frame also changes what the next one is compared with
            if j < len(self._frames):
                e = self._frames[j]
                e.changed = _difference(self._frames[j - 1], e) if j else (
                    Box(x0=0.0, y0=0.0, x1=float(e.ref.width), y1=float(e.ref.height)),)

    def _load(self, ref: FrameRef, jpeg: bytes) -> _Entry | None:
        if ref.width * ref.height > MAX_PIXELS:
            return None
        try:
            with Image.open(BytesIO(jpeg), formats=["JPEG"]) as im:
                if im.size != (ref.width, ref.height):
                    return None
                rgb = im.convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
            return None
        small = rgb.resize(fit_size(rgb.width, rgb.height, PRINT_EDGE), Image.Resampling.BOX)
        thumb = encode_jpeg(downscale(rgb, self.thumb_edge))
        return _Entry(ref, thumb, small, len(thumb) + small.width * small.height * 3)

    def _admit(self, header: Header, now: int) -> bool:
        earliest = header.span.start_us - header.uncertainty_us
        if earliest > now:
            self.dropped[LossReason.INVALID] += 1  # the future
        elif (self._cleared_us is not None and earliest <= self._cleared_us) or header.span.end_us < now - self.horizon_us:
            self.dropped[LossReason.LATE] += 1
        else:
            return True
        return False

    def _prune(self) -> int:
        now = self.clock.now_us()
        oldest = now - self.horizon_us
        for e in [e for e in self._frames if e.end < oldest]:
            self._forget(e)
        self._evidence = deque(e for e in self._evidence if e.expires_us > now and e.header.span.end_us >= oldest)
        self._losses = deque(x for x in self._losses if x.span.end_us >= oldest)
        return now

    def _forget(self, entry: _Entry) -> None:
        self._frames.remove(entry)
        self._bytes -= entry.size
        self._gone_us = max(self._gone_us, entry.end + entry.error)
        self._gone_seq = max(self._gone_seq, entry.seq)

    def _find(self, frame_id: str) -> _Entry | Abstention:
        self._prune()
        for e in self._frames:
            if e.ref.header.id == frame_id:
                return e
        prefix, _, number = frame_id.partition(":")
        try:
            gone = prefix == Source.SCREEN and int(number, 16) <= self._gone_seq
        except ValueError:
            gone = False
        return Abstention(reason=Reason.EXPIRED if gone else Reason.MISSING)

    def _runs(self) -> list[list[_Entry]]:
        """Frames grouped into spans over which the screen did not change."""
        runs: list[list[_Entry]] = []
        for e in self._frames:
            if runs and self._holds(runs[-1], e):
                runs[-1].append(e)
            else:
                runs.append([e])
        return runs

    def _holds(self, run: list[_Entry], e: _Entry) -> bool:
        a = run[-1]
        return (not e.changed and e.seq == a.seq + 1 and 0 <= e.start - a.end <= self.max_hold_us
                and not any(x.source is Source.SCREEN and x.span.start_us <= e.start and x.span.end_us >= a.end
                            for x in self._losses)
                and (len(run) == 1 or not _difference(run[0], e)))  # a slow fade is a change too

    @staticmethod
    def _noticed(a: _Entry, b: _Entry) -> bool:
        """Could the app see what differs between these two frames, so that `b` came right after it?

        False if it reported no change, if something differs outside its box, or if this finds a part
        inside that differs too little in the app's brightness. Not certain when True: the box surrounds
        all that the app noticed, so these may have come earlier: a small bright detail between its
        sample points, a faint change right at the edge of a noticed one, a small shape (about 12 to
        16 pixels) that changed colour at equal brightness, because JPEG colour bleed can make it look
        noticed (about 11 of 656 random cases in a review test), and a very slow fade."""
        box = b.noticed
        if box is None or a.print.size != b.print.size:
            return False
        red, green, blue = ImageChops.difference(a.print, b.print).point(DIFFERENT).split()
        differs = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        seen = ImageChops.difference(a.print.convert("L", APP_LUMA), b.print.convert("L", APP_LUMA)).point(APP_SEES)
        # The soft edge of a bright change is faint too: 2 pixels here are one JPEG block of a 1280 pixel frame.
        if ImageChops.subtract(differs, seen.filter(ImageFilter.MaxFilter(5))).getbbox():
            return False
        # The app compares a grid of points and this compares a small copy, so edges differ a little.
        m = 16 + b.ref.width / b.print.width
        return all(d.x0 >= box.x0 - m and d.y0 >= box.y0 - m and d.x1 <= box.x1 + m and d.y1 <= box.y1 + m
                   for d in _difference(a, b))

    @staticmethod
    def _distance(e: _Entry, us: int) -> int:
        return max(e.start - us, us - e.end, 0)

    @staticmethod
    def _conflict(entries: list[_Entry]) -> Reason:
        first = entries[0].ref
        if any(e.ref.target_rev != first.target_rev for e in entries):
            return Reason.TARGET_CHANGED
        if any(_view(e.ref) != _view(first) for e in entries):
            return Reason.GEOMETRY_CHANGED
        return Reason.AMBIGUOUS

    def _answer(self, run: list[_Entry], us: int, tolerance_us: int) -> Evidence:
        near = min(run, key=lambda e: self._distance(e, us))
        used = [near]
        if self._distance(near, us) + near.error > tolerance_us:  # known only from the frames on both sides
            i = run.index(near)
            other = run[i + 1:i + 2] if near.end < us else run[max(0, i - 1):i]
            used += other
        heads = [e.ref.header for e in used]
        return Evidence(
            header=Header(session=self.session, source=Source.SCREEN, seq=near.seq,
                          span=Span(start_us=min(h.span.start_us for h in heads),
                                    end_us=max(h.span.end_us for h in heads)),
                          uncertainty_us=max(h.uncertainty_us for h in heads), basis=near.ref.header.basis,
                          received_us=max(h.received_us for h in heads)),
            source_ids=tuple(h.id for h in heads), confidence=OBSERVED if len(used) == 1 else HELD,
            expires_us=min(h.span.end_us for h in heads) + self.horizon_us)

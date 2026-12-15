"""Place client stamps and PCM sample counts on the session timeline.

A stamp from another clock arrives some unknown, never negative, delay after it
was read. So `received - stamp` is always at least the true clock offset, and
the smallest value seen lately is the best estimate of it.

    mapper = OffsetMapper()                       # one per client connection
    stamp = RawStamp(clock="client", us=to_us(ts))
    mapper.observe(stamp, received_us)
    head = header(session, Source.SCREEN, seq, mapper.to_session(stamp), received_us)

    mic = AudioAligner(session, Source.MIC)       # one per audio source
    for event in mic.place(seq, samples, mapper.to_session(stamp), received_us):
        ...                                       # Loss first if any, then AudioRef
"""
from __future__ import annotations

from collections import deque

from .contracts import (
    MAX_INT, MEDIA_RATE, Abstention, AudioRef, Basis, ContractError, Header, Loss, LossReason, Mapped, RawStamp,
    Reason, Source, Span,
)

RECEIPT_UNCERTAINTY_US = 500_000  # arrival time only: capture, encode and transport are all unknown
_BUCKET_US = 1_000_000


class OffsetMapper:
    """`ClockMapper` for one foreign monotonic clock.

    `base_uncertainty_us` covers what one-way stamps cannot show: the smallest
    transport delay, and how long after capture the client read its clock
    (today after JPEG encoding). It is an assumption to calibrate, not a
    measurement. `drift_ppm` is the largest rate difference expected.

    A clock that paused or stepped back looks just like late delivery. The
    mapped time assumes late delivery, and the uncertainty reaches up to the
    arrival time, which covers the pause too. So a frame that arrives 300 ms
    late is placed well but vouched for only to 300 ms. When nothing but stamps
    more than `jump_us` late has arrived for twice that long (and at least
    `confirm` of them), the clock is taken to have stepped. Map each stamp right
    after observing it: one never observed borrows its neighbor's bound.

    Limits: a delay that stays over `jump_us` for that long is taken for a
    step, and a clock that leaps ahead by less than `jump_us` goes unseen while
    delays hide it. The app's and the brain's monotonic clocks do not leap.
    """

    def __init__(self, *, clock: str = "client", basis: Basis = Basis.CLIENT, window_us: int = 30_000_000,
                 base_uncertainty_us: int = 50_000, warmup_uncertainty_us: int = RECEIPT_UNCERTAINTY_US, warmup: int = 5,
                 drift_ppm: int = 200, jump_us: int = 1_000_000, confirm: int = 4, reach_us: int = 5_000_000):
        self.clock, self.basis = clock, basis
        self.window_us, self.drift_ppm = window_us, drift_ppm
        self.base_uncertainty_us = base_uncertainty_us
        self.warmup_uncertainty_us, self.warmup = warmup_uncertainty_us, warmup
        self.jump_us, self.confirm, self.reach_us = jump_us, confirm, reach_us
        self.epoch = 0  # goes up whenever an established mapping is abandoned
        self._start()

    def _start(self) -> None:
        self._buckets: deque[tuple[int, int, int]] = deque()  # (received bucket, smallest offset, its stamp)
        self._count = 0
        self._low = self._high = 0  # stamps this mapping has seen
        self._recent: deque[tuple[int, int]] = deque(maxlen=64)  # latest (stamp, offset), suspects too
        self._suspects: list[tuple[int, int]] = []  # (stamp, received) that may belong to a stepped clock

    def reset(self) -> None:
        """Forget the mapping (reconnect, session reset)."""
        self.epoch += bool(self._buckets)
        self._start()

    def observe(self, stamp: RawStamp, received_us: int) -> None:
        if stamp.clock != self.clock:
            raise ContractError("stamp is from another clock")
        offset = received_us - stamp.us
        best = self._best()[0] if self._buckets else offset
        if offset < best - self.jump_us or stamp.us < self._high - max(self.jump_us, self.reach_us):
            # A delay cannot be negative, and reordering does not reach back
            # this far: the clock stepped, so the old mapping is wrong.
            self.reset()
            self._take(stamp.us, received_us)
        elif offset > best + self.jump_us:
            # Late delivery or a clock that stopped or stepped back. A backlog
            # arrives at once; after a step every stamp stays off as time passes.
            self._suspects.append((stamp.us, received_us))
            if len(self._suspects) >= self.confirm and received_us - self._suspects[0][1] >= 2 * self.jump_us:
                again = self._suspects
                self.reset()
                for s, r in again:
                    self._take(s, r)
        else:
            self._suspects = []
            self._take(stamp.us, received_us)
        self._recent.append((stamp.us, offset))

    def _take(self, stamp_us: int, received_us: int) -> None:
        offset, bucket = received_us - stamp_us, received_us // _BUCKET_US
        self._low = min(self._low, stamp_us) if self._count else stamp_us
        self._high = max(self._high, stamp_us) if self._count else stamp_us
        self._count += 1
        if self._buckets and bucket <= self._buckets[-1][0]:
            if offset < self._buckets[-1][1]:
                self._buckets[-1] = (self._buckets[-1][0], offset, stamp_us)
        else:
            self._buckets.append((bucket, offset, stamp_us))
        while (self._buckets[-1][0] - self._buckets[0][0]) * _BUCKET_US > self.window_us:
            self._buckets.popleft()

    def _best(self) -> tuple[int, int]:
        return min((offset, stamp) for _, offset, stamp in self._buckets)

    def to_session(self, stamp: RawStamp) -> Mapped | Abstention:
        got = self.estimate(stamp)
        if isinstance(got, Abstention):
            return got
        # A stamp is read before it arrives, so its own arrival bounds how far
        # the clock may have fallen behind. Other stamps cannot: after a step
        # back, an older reading may have a larger stamp.
        own = min(reversed(self._recent), key=lambda p: abs(p[0] - stamp.us))[1]
        rise = max(0, own - self._best()[0])
        return Mapped(us=got.us, uncertainty_us=got.uncertainty_us + rise, basis=got.basis)

    def estimate(self, stamp: RawStamp) -> Mapped | Abstention:
        """`to_session` assuming every rise is late delivery. The caller must bound that itself."""
        unmapped = Abstention(reason=Reason.UNMAPPED_CLOCK)
        if stamp.clock != self.clock or not self._buckets:
            return unmapped
        if not self._low - self.reach_us <= stamp.us <= self._high + self.reach_us:
            return unmapped
        offset, anchor = self._best()
        uncertainty = self.base_uncertainty_us + abs(stamp.us - anchor) * self.drift_ppm // 1_000_000
        if self._count < self.warmup:
            uncertainty += self.warmup_uncertainty_us  # every delay so far may have been a slow one
        us = stamp.us + offset
        if us < -uncertainty or us > MAX_INT:
            return unmapped
        return Mapped(us=max(0, us), uncertainty_us=uncertainty, basis=self.basis)


def or_receipt(placed: Mapped | Abstention, received_us: int) -> Mapped:
    """`placed`, or the arrival time marked as such when there is no mapping."""
    if isinstance(placed, Abstention):
        return Mapped(us=received_us, uncertainty_us=RECEIPT_UNCERTAINTY_US, basis=Basis.RECEIPT)
    return placed


def header(session: str, source: Source, seq: int, placed: Mapped | Abstention, received_us: int) -> Header:
    """Header for something that happened at one instant, such as a frame."""
    at = or_receipt(placed, received_us)
    us = min(at.us, received_us)  # nothing is captured after it arrived
    return Header(session=session, source=source, seq=seq, span=Span(start_us=us, end_us=us),
                  uncertainty_us=at.uncertainty_us, basis=at.basis, received_us=received_us)


def sample_span(ref: AudioRef, start: int, end: int) -> Span:
    """Session time of samples [start, end) of one chunk, counted from its first sample."""
    if not 0 <= start <= end <= ref.samples:
        raise ContractError("samples are outside the chunk")
    t0 = ref.header.span.start_us
    return Span(start_us=t0 + start * 1_000_000 // ref.rate, end_us=t0 + end * 1_000_000 // ref.rate)


class AudioAligner:
    """Times PCM chunks by counting samples, anchored to their mapped stamps.

    Counting removes the jitter of single stamps. Playback chunks always carry
    the time of their first sample. Microphone chunks do so only when the client
    promises `live.timedMedia.v1`: pass `stamp_at_end=False` then. Today's
    client stamps them when it sends them, which is the default.

    A stamp later than the count means a delayed chunk or lost samples. Until
    that is settled the counted time stays, and the uncertainty reaches up to
    the stamp, so it covers both. A lasting hole over `gap_us` is reported as a
    Loss. A smaller one without a skipped sequence number is not: it shows only
    as that wider uncertainty until the old anchor leaves the 30 s window.

    A send stamp used as a new anchor may itself be late. For `settle_us` the
    uncertainty therefore reaches back to the earliest time the chunk can have,
    right after the one before it. Limit: a backlog that never empties for that
    long, or delays the very first chunks by more than `warmup_uncertainty_us`,
    is taken for the normal delay.
    """

    def __init__(self, session: str, source: Source, *, rate: int = MEDIA_RATE, stamp_at_end: bool | None = None,
                 gap_us: int = 200_000, settle_us: int = 1_000_000, warmup_uncertainty_us: int = RECEIPT_UNCERTAINTY_US):
        self.session, self.source, self.rate, self.gap_us = session, source, rate, gap_us
        self.stamp_at_end = source is not Source.PLAYBACK if stamp_at_end is None else stamp_at_end
        self.settle_us = settle_us
        self.warmup_uncertainty_us = warmup_uncertainty_us  # for the very first chunks, with none before them
        # A sample counter is one more foreign clock: the mapped stamp plays
        # the part of the arrival time. The stamps bring their own base error.
        self._clock = OffsetMapper(clock="samples", basis=Basis.SAMPLES, base_uncertainty_us=0,
                                   warmup_uncertainty_us=0, jump_us=gap_us)
        self.reset()

    def reset(self) -> None:
        self._clock.reset()
        self._count = 0  # samples so far
        self._restart = 0  # value of the count at the last lost data
        self._seq: int | None = None
        self._end_us: int | None = None  # where the last chunk ended
        self._floor_us: int | None = None  # the earliest it can have ended
        self._anchored_us: int | None = None  # stamp that set an unproven anchor
        self._hole: tuple[int, int] | None = None  # time that may have passed without samples
        self._error_us = 0  # of the last usable stamp

    def place(self, seq: int, samples: int, placed: Mapped | Abstention, received_us: int) -> list[Loss | AudioRef]:
        """The chunk's AudioRef, after a Loss when audio went missing before it.

        A repeated or overtaken chunk gives []: its time was already reported
        lost. A chunk without a usable stamp is placed by counting alone, or by
        arrival time when nothing anchors the count yet.
        """
        if type(samples) is not int or samples <= 0:
            raise ContractError("a chunk needs at least one sample")
        if self._seq is not None and seq <= self._seq:
            return []
        missing = 0 if self._seq is None else seq - self._seq - 1
        lost = (missing, LossReason.SEQUENCE_GAP) if missing else None
        length = samples * 1_000_000 // self.rate
        at = or_receipt(placed, received_us)
        stamped = min(at.us + (0 if self.stamp_at_end else length), received_us)
        if missing:
            self._clock.reset()
            self._anchored_us = self._hole = None
            self._restart = self._count
        raw = RawStamp(clock="samples", us=(self._count + samples) * 1_000_000 // self.rate)
        expected, epoch = self._clock.estimate(raw), self._clock.epoch
        if at.basis is Basis.RECEIPT:
            stamped = received_us  # still the latest the chunk can have ended
        else:
            self._error_us = at.uncertainty_us
            self._clock.observe(raw, stamped)
            if isinstance(expected, Abstention):
                self._anchored_us = stamped
            elif self._clock.epoch != epoch:
                self._anchored_us = stamped
                if stamped > expected.us:  # time moved on without samples, and has for a while
                    self._restart = self._count
                    lost = lost or (1, LossReason.DISCONTINUITY)
        counted = self._clock.estimate(raw)
        earliest = None if self._floor_us is None else self._floor_us + length
        if isinstance(counted, Mapped):
            end, basis = counted.us, counted.basis
            error = counted.uncertainty_us + self._error_us
            if self._anchored_us is not None and stamped - self._anchored_us >= self.settle_us:
                self._anchored_us = None  # no earlier stamp since: the anchor was not late
            if self._anchored_us is None or not self.stamp_at_end:
                earliest = max(earliest or 0, end - error)
            uncertainty = max(error + max(0, stamped - end),
                              error + self.warmup_uncertainty_us if earliest is None else end - earliest)
        else:
            end, basis, uncertainty = stamped, at.basis, at.uncertainty_us
        start = max(0, end - length)
        out: list[Loss | AudioRef] = []
        if lost is not None and self._end_us is not None:
            # Always reported, even when the estimates leave no room for it.
            # A discontinuity is confirmed a few chunks after it happened.
            a, b = sorted(self._hole or (self._end_us, start))
            out.append(Loss(session=self.session, source=self.source, span=Span(start_us=a, end_us=b),
                            count=lost[0], reason=lost[1]))
        out.append(AudioRef(
            header=Header(session=self.session, source=self.source, seq=seq, span=Span(start_us=start, end_us=end),
                          uncertainty_us=uncertainty, basis=basis, received_us=received_us),
            rate=self.rate, first_sample=self._count - self._restart, samples=samples))
        if at.basis is not Basis.RECEIPT:
            if stamped - end <= self.gap_us:
                self._hole = None
            elif self._hole is None and self._end_us is not None:
                self._hole = (self._end_us, max(0, stamped - length))
        self._seq, self._end_us, self._floor_us = seq, end, earliest
        self._count += samples
        return out

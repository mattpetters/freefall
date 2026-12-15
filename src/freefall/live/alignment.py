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

    A clock that paused or stepped back looks just like late delivery. Past
    `jump_us` such stamps are unmapped until `confirm` of them agree. Below it
    the mapped time assumes late delivery, and the uncertainty reaches up to the
    arrival time, which covers a pause of any length. So a frame that arrives
    300 ms late is placed well but vouched for only to 300 ms.

    Limit: a clock that leaps ahead by less than `jump_us` goes unseen while
    delays hide it. The app and the brain both read monotonic clocks that cannot.
    """

    def __init__(self, *, clock: str = "client", basis: Basis = Basis.CLIENT, window_us: int = 30_000_000,
                 base_uncertainty_us: int = 50_000, warmup_uncertainty_us: int = 100_000, warmup: int = 5,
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
        self._recent: deque[tuple[int, int]] = deque(maxlen=64)  # latest accepted (stamp, offset)
        self._suspects: list[tuple[int, int]] = []  # (stamp, received) that may belong to a stepped clock

    def reset(self) -> None:
        """Forget the mapping (reconnect, session reset)."""
        self.epoch += bool(self._buckets)
        self._start()

    def observe(self, stamp: RawStamp, received_us: int) -> None:
        if stamp.clock != self.clock:
            raise ContractError("stamp is from another clock")
        if not self._buckets:
            self._take(stamp.us, received_us)
            return
        offset = received_us - stamp.us
        best = self._best()[0]
        if offset < best - self.jump_us or stamp.us < self._high - max(self.jump_us, self.reach_us):
            # A delay cannot be negative, and reordering does not reach back
            # this far: the clock stepped, so the old mapping is wrong.
            self.reset()
            self._take(stamp.us, received_us)
        elif offset > best + self.jump_us:
            # Late delivery or a clock that stopped or stepped back. A backlog
            # arrives at once, so its offsets shrink as fast as its stamps
            # advance; a stepped clock's stay together while time passes.
            self._suspects = [*self._suspects, (stamp.us, received_us)][-self.confirm:]
            offsets = [r - s for s, r in self._suspects]
            spread, passed = max(offsets) - min(offsets), received_us - self._suspects[0][1]
            if len(offsets) == self.confirm and spread <= self.jump_us // 10 and passed > spread:
                again = self._suspects
                self.reset()
                for s, r in again:
                    self._take(s, r)
        else:
            self._suspects = []
            self._take(stamp.us, received_us)

    def _take(self, stamp_us: int, received_us: int) -> None:
        offset, bucket = received_us - stamp_us, received_us // _BUCKET_US
        self._low = min(self._low, stamp_us) if self._count else stamp_us
        self._high = max(self._high, stamp_us) if self._count else stamp_us
        self._count += 1
        self._recent.append((stamp_us, offset))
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
        if self._suspects and stamp.us >= min(s for s, _ in self._suspects):
            return Abstention(reason=Reason.UNMAPPED_CLOCK)  # not known yet whether the clock stepped
        got = self.estimate(stamp)
        if isinstance(got, Abstention):
            return got
        # Nothing was read after it arrived, so this stamp and every later one
        # bound how far the clock may have fallen behind by then.
        bound = min((o for s, o in self._recent if s >= stamp.us), default=self._recent[-1][1])
        rise = max(0, bound - self._best()[0])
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
    """

    def __init__(self, session: str, source: Source, *, rate: int = MEDIA_RATE, stamp_at_end: bool | None = None,
                 gap_us: int = 200_000):
        self.session, self.source, self.rate = session, source, rate
        self.stamp_at_end = source is not Source.PLAYBACK if stamp_at_end is None else stamp_at_end
        # A sample counter is one more foreign clock: the mapped stamp plays
        # the part of the arrival time. The stamps bring their own base error.
        self._clock = OffsetMapper(clock="samples", basis=Basis.SAMPLES, base_uncertainty_us=0,
                                   warmup_uncertainty_us=0, jump_us=gap_us)
        self.reset()

    def reset(self) -> None:
        self._clock.reset()
        self._next = 0  # first sample of the next chunk
        self._seq: int | None = None
        self._end_us: int | None = None  # where the last chunk ended
        self._hole: tuple[int, int] | None = None  # time that may have passed without samples
        self._error_us = 0

    def _raw(self, sample: int) -> RawStamp:
        return RawStamp(clock="samples", us=sample * 1_000_000 // self.rate)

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
        reason = LossReason.SEQUENCE_GAP if missing else None
        length = samples * 1_000_000 // self.rate
        previous = self._end_us
        at = or_receipt(placed, received_us)
        end = min(at.us + (0 if self.stamp_at_end else length), received_us)
        if missing:
            self._clock.reset()
            self._next = 0
            self._hole = None
        if at.basis is not Basis.RECEIPT:
            epoch = self._clock.epoch
            self._clock.observe(self._raw(self._next + samples), end)
            if self._clock.epoch != epoch:  # time moved on without samples
                self._clock.reset()
                self._next = 0
                self._clock.observe(self._raw(samples), end)
                reason = reason or LossReason.DISCONTINUITY
        stamped = end
        counted = self._clock.estimate(self._raw(self._next + samples))
        if isinstance(counted, Mapped):
            end, basis = counted.us, counted.basis
            if at.basis is not Basis.RECEIPT:
                self._error_us = at.uncertainty_us + max(0, stamped - end)
            uncertainty = counted.uncertainty_us + self._error_us
        else:
            basis, uncertainty = at.basis, at.uncertainty_us
        start = max(0, end - length)
        out: list[Loss | AudioRef] = []
        if reason is not None and previous is not None:
            # Always reported, even when the estimates leave no room for it.
            # A discontinuity is confirmed a few chunks after it happened.
            a, b = sorted(self._hole or (previous, start))
            out.append(Loss(session=self.session, source=self.source, span=Span(start_us=a, end_us=b),
                            count=max(1, missing), reason=reason))
        out.append(AudioRef(
            header=Header(session=self.session, source=self.source, seq=seq, span=Span(start_us=start, end_us=end),
                          uncertainty_us=uncertainty, basis=basis, received_us=received_us),
            rate=self.rate, first_sample=self._next, samples=samples))
        if at.basis is not Basis.RECEIPT:
            if stamped - end <= self._clock.jump_us:
                self._hole = None
            elif self._hole is None and previous is not None:
                self._hole = (previous, max(0, stamped - length))
        self._seq, self._end_us = seq, end
        self._next += samples
        return out

"""Armed sound cues in application audio. Arithmetic only: no model, no speech recognition.

The one cue so far is "onset": a sound that starts abruptly, such as a beat, a
click or a tone. It hears media kind 4 (application audio) and nothing else.

    beats = AudioAligner(session, Source.PLAYBACK, stamp_at_end=False)   # task D
    cue = OnsetCue(session, clock)
    cue.arm("onset", clock.now_us() + 10_000_000)      # only for a request the user made
    for item in beats.place(seq, len(pcm) // 2, mapper.to_session(stamp), received_us):
        if isinstance(item, AudioRef):
            for heard in cue.feed(item, pcm):           # at most one Evidence, then disarmed
                ...

Evidence is never permission. The caller keeps the spoken request that armed the
cue and passes that to `check_dispatch`. Call `disarm()` on stop, takeover,
correction, when playback ends and when the target app changes.
"""
from __future__ import annotations

import math
from array import array
from collections import deque
from typing import NamedTuple, Sequence

from .contracts import AudioRef, Clock, ContractError, Evidence, Header, Source, Span

LABELS = ("onset",)
CUE_TTL_US = 1_000_000  # a cue older than this is too late to act on

# Tuned on the synthetic sounds in tests/test_live_acoustics.py, not on real recordings.
HOPS_PER_S = 200  # 5 ms hops
PAST = 20  # quieter hops needed before an onset: 100 ms, also the blind time after arming or a gap
AHEAD = 5  # hops after it that must not keep growing: 25 ms, the detection delay
RISE_DB = 12.0
SHARP_DB = 3.0  # a beat peaks within two hops, a spoken syllable swells for longer
QUIET_DB = -60.0  # everything below counts as silence, so an onset must reach -48 dBFS


class _Hop(NamedTuple):
    us: int
    pcm: array
    db: float
    peak: int
    ids: tuple[str, ...]


def _hop(us: int, pcm: array, ids: tuple[str, ...]) -> _Hop:
    power = sum(v * v for v in pcm) / len(pcm) / 32768**2
    return _Hop(us, pcm, max(QUIET_DB, 10 * math.log10(power)) if power else QUIET_DB, max(map(abs, pcm)), ids)


class OnsetCue:
    """`SoundCueDetector`: fires once per arming, for sound captured after it."""

    def __init__(self, session: str, clock: Clock) -> None:
        self.session, self._clock = session, clock
        self._seq = 0
        self.disarm()

    @property
    def armed(self) -> bool:
        return self._armed is not None

    def arm(self, label: str, expires_us: int) -> None:
        self.disarm()
        now = self._clock.now_us()
        if label not in LABELS:
            raise ContractError("unsupported sound cue")
        if type(expires_us) is not int or expires_us <= now:
            raise ContractError("a sound cue needs a future expiry")
        self._armed = (label, now, expires_us)

    def disarm(self) -> None:
        """Forget the request and every sample heard for it."""
        self._armed: tuple[str, int, int] | None = None
        self._clear()

    def _clear(self) -> None:
        self._hops: deque[_Hop] = deque(maxlen=PAST + 2 + AHEAD)
        self._rest = array("h")  # samples of an unfinished hop
        self._rest_ids: tuple[str, ...] = ()
        self._next: tuple[int, int] | None = None  # (rate, first sample) that continues this audio

    def feed(self, ref: AudioRef, pcm: bytes) -> Sequence[Evidence]:
        if ref.header.source is not Source.PLAYBACK or ref.header.session != self.session:
            raise ContractError("not this session's application audio")
        if len(pcm) != ref.samples * 2:
            raise ContractError("audio does not match its reference")
        if self._armed is None:
            return ()
        label, armed_us, expires_us = self._armed
        now = self._clock.now_us()
        if now > expires_us:
            self.disarm()
            return ()
        if self._next != (ref.rate, ref.first_sample):
            self._clear()  # audio is missing: silence before the gap proves nothing
        self._next = (ref.rate, ref.first_sample + ref.samples)

        # Each chunk brings its own time, so clock drift cannot add up.
        carried = len(self._rest)
        data = self._rest + array("h", pcm)
        size = ref.rate // HOPS_PER_S
        start = ref.header.span.start_us - carried * 1_000_000 // ref.rate
        for i in range(0, len(data) - size + 1, size):
            ids = (*self._rest_ids, ref.header.id) if i < carried else (ref.header.id,)
            self._hops.append(_hop(start + i * 1_000_000 // ref.rate, data[i:i + size], ids))
            found = self._onset(ref.rate)
            if found is None:
                continue
            us, confidence, sources = found
            error = ref.header.uncertainty_us + 1_000_000 // HOPS_PER_S
            if us - error < armed_us:
                continue  # may have happened before the request
            if us + error > expires_us or now > us + CUE_TTL_US:
                continue  # too late for the request, or to act on
            self.disarm()
            self._seq += 1
            return (Evidence(
                header=Header(session=self.session, source=Source.ACOUSTIC, seq=self._seq,
                              span=Span(start_us=us, end_us=us), uncertainty_us=error,
                              basis=ref.header.basis, received_us=ref.header.received_us),
                source_ids=sources, confidence=confidence, expires_us=min(expires_us, us + CUE_TTL_US), value=label),)
        used = len(data) // size * size
        if used or not carried:
            self._rest_ids = ()
        if used < len(data):
            self._rest_ids = (*self._rest_ids, ref.header.id)
        self._rest = data[used:]
        return ()

    def _onset(self, rate: int) -> tuple[int, float, tuple[str, ...]] | None:
        """Time, confidence and source chunks of an onset in the hop before the last AHEAD."""
        if len(self._hops) < self._hops.maxlen:
            return None
        hops = list(self._hops)
        before, (edge, hit, after) = hops[:PAST], hops[PAST:PAST + 3]
        rise = hit.db - max(h.db for h in before)
        if rise < RISE_DB or max(hit.db, after.db) < max(h.db for h in hops[PAST + 1:]) - SHARP_DB:
            return None
        # The attack may begin inside the hop before: find its first loud sample.
        loud = max(max(h.peak for h in before), max(hit.peak, after.peak) // 4)
        us, sources = hit.us, hit.ids
        for h in (edge, hit):
            at = next((i for i, v in enumerate(h.pcm) if abs(v) > loud), None)
            if at is not None:
                us, sources = h.us + at * 1_000_000 // rate, tuple(dict.fromkeys((*h.ids, *hit.ids)))
                break
        # A ranking, not a calibrated probability: 0.5 at the threshold, 1 at twice the rise.
        return max(0, us), min(1.0, rise / (2 * RISE_DB)), sources[:64]  # the contract's limit

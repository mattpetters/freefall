"""Clock and PCM alignment (live/alignment.py) against simulated true times."""
import random

import pytest

from freefall.live import contracts as c
from freefall.live.alignment import AudioAligner, OffsetMapper, header, or_receipt, sample_span

MS = 1_000
S = 1_000_000


def raw(us, clock="client"):
    return c.RawStamp(clock=clock, us=us)


def feed(mapper, times, *, offset=7 * S, ppm=0, delay=lambda i: 3 * MS):
    """Client stamps read at true session times; returns (stamp, true time) pairs."""
    out = []
    for i, t in enumerate(times):
        stamp = raw(t * (1_000_000 + ppm) // 1_000_000 + offset)
        mapper.observe(stamp, t + delay(i))
        out.append((stamp, t))
    return out


def test_jitter_and_a_late_frame_map_to_capture_time():
    rng = random.Random(1)
    m = OffsetMapper()
    feed(m, range(0, 5 * S, 100 * MS), delay=lambda i: rng.randrange(1 * MS, 60 * MS))
    late = raw(5 * S + 7 * S)
    m.observe(late, 5 * S + 350 * MS)  # 350 ms in a queue
    got = m.to_session(late)
    assert abs(got.us - 5 * S) <= 10 * MS and got.basis is c.Basis.CLIENT
    h = header("s", c.Source.SCREEN, 9, got, 5 * S + 350 * MS)
    assert h.span.start_us == got.us and h.received_us == 5 * S + 350 * MS


@pytest.mark.parametrize("ppm", [-150, 150])
def test_drift_stays_inside_the_stated_uncertainty(ppm):
    rng = random.Random(2)
    m, worst = OffsetMapper(base_uncertainty_us=10 * MS), 0
    for t in range(0, 600 * S, 250 * MS):  # 150 ppm is 90 ms off after ten minutes
        (stamp, true), = feed(m, [t], ppm=ppm, delay=lambda i: rng.randrange(1 * MS, 9 * MS))
        got = m.to_session(stamp)
        worst = max(worst, abs(got.us - true))
        assert abs(got.us - true) <= got.uncertainty_us
    assert worst < 15 * MS
    assert len(m._buckets) <= 31  # bounded for any session length


def test_unknown_clock_and_unmapped_times_abstain():
    m = OffsetMapper()
    unmapped = c.Abstention(reason=c.Reason.UNMAPPED_CLOCK)
    assert m.to_session(raw(5)) == unmapped
    with pytest.raises(c.ContractError):
        m.observe(raw(5, "other"), 5)
    feed(m, [S])
    assert m.to_session(raw(8 * S, "other")) == unmapped
    assert m.to_session(raw(60 * S)) == unmapped  # far past anything observed
    m.reset()
    assert m.to_session(raw(8 * S)) == unmapped
    at = or_receipt(unmapped, 3 * S)
    assert at.us == 3 * S and at.basis is c.Basis.RECEIPT and at.uncertainty_us >= 250 * MS


@pytest.mark.parametrize("step", [-60 * S, -3 * S, 30 * S])
def test_a_stepped_clock_is_never_mapped_with_the_old_offset(step):
    m = OffsetMapper()
    feed(m, range(0, 5 * S, 250 * MS), offset=100 * S)
    for t in range(5 * S, 8 * S, 250 * MS):
        (stamp, true), = feed(m, [t], offset=100 * S + step)
        got = m.to_session(stamp)
        assert isinstance(got, c.Abstention) or abs(got.us - true) <= got.uncertainty_us
    assert isinstance(got, c.Mapped) and m.epoch == 1  # recovered


def test_a_draining_backlog_is_not_a_clock_step():
    m = OffsetMapper()
    feed(m, range(0, 5 * S, 250 * MS))
    for i in range(8):  # two seconds of frames arrive together
        m.observe(raw(5 * S + i * 250 * MS + 7 * S), 7 * S + i * MS)
    feed(m, [7 * S + 250 * MS])
    assert m.epoch == 0
    assert abs(m.to_session(raw(5 * S + 7 * S)).us - 5 * S) <= 10 * MS


# ---------------------------------------------------------------------- audio
N, CHUNK = 2400, 100 * MS  # 100 ms at 24 kHz


def at(us, error=5 * MS):
    return c.Mapped(us=us, uncertainty_us=error, basis=c.Basis.CLIENT)


def test_counting_samples_removes_stamp_jitter():
    rng = random.Random(3)
    a, worst = AudioAligner("s", c.Source.MIC), 0
    for i in range(300):
        end = S + (i + 1) * CHUNK
        sent = end + rng.randrange(0, 40 * MS)
        ref, = a.place(i + 1, N, at(sent), sent + MS)
        assert ref.first_sample == i * N and ref.header.basis is c.Basis.SAMPLES
        if i > 30:
            worst = max(worst, abs(ref.header.span.end_us - end))
    assert worst <= 10 * MS
    assert sample_span(ref, 1200, 2400).start_us == ref.header.span.start_us + 50 * MS
    with pytest.raises(c.ContractError):
        sample_span(ref, 0, N + 1)


def test_dropped_chunks_restart_the_count_and_report_the_hole():
    a = AudioAligner("s", c.Source.MIC)
    for i in (1, 2):
        a.place(i, N, at(i * CHUNK), i * CHUNK)
    loss, ref = a.place(6, N, at(6 * CHUNK), 6 * CHUNK)
    assert (loss.count, loss.reason) == (3, c.LossReason.SEQUENCE_GAP)
    assert loss.span == c.Span(start_us=2 * CHUNK, end_us=5 * CHUNK)
    assert ref.first_sample == 0 and ref.header.span == c.Span(start_us=5 * CHUNK, end_us=6 * CHUNK)
    assert a.place(4, N, at(4 * CHUNK), 7 * CHUNK) == []  # overtaken: already reported lost


def test_time_without_samples_is_reported_where_it_happened():
    """The sender paused for a second without skipping a sequence number."""
    a, losses = AudioAligner("s", c.Source.MIC), []
    for i in range(1, 21):
        end = i * CHUNK + (S if i > 10 else 0)
        for e in a.place(i, N, at(end), end):
            if isinstance(e, c.Loss):
                losses.append(e)
            else:
                assert abs(e.header.span.end_us - end) <= e.header.uncertainty_us
    loss, = losses
    assert loss.reason is c.LossReason.DISCONTINUITY
    assert loss.span == c.Span(start_us=S, end_us=2 * S)


def test_missing_stamps_use_the_count_then_arrival_time():
    none = c.Abstention(reason=c.Reason.UNMAPPED_CLOCK)
    a = AudioAligner("s", c.Source.MIC)
    ref, = a.place(1, N, none, S)
    assert ref.header.basis is c.Basis.RECEIPT and ref.header.uncertainty_us >= 250 * MS
    a.place(2, N, at(S + CHUNK), S + CHUNK)
    ref, = a.place(3, N, none, S + 5 * CHUNK)  # arrived late, but the count still knows
    assert ref.header.basis is c.Basis.SAMPLES and ref.header.span.end_us == S + 2 * CHUNK


@pytest.mark.parametrize("a", [
    AudioAligner("s", c.Source.PLAYBACK), AudioAligner("s", c.Source.MIC, stamp_at_end=False)])
def test_first_sample_stamps(a):
    ref, = a.place(1, N, at(S), S + 2 * CHUNK)
    assert ref.header.span == c.Span(start_us=S, end_us=S + CHUNK)


@pytest.mark.parametrize("hole", [5 * MS, 50 * MS, 199 * MS])
def test_one_skipped_playback_number_reports_and_reanchors_a_short_hole(hole):
    """The app skips one number when capture loses audio, however little."""
    a = AudioAligner("s", c.Source.PLAYBACK)
    for i in range(10):
        a.place(i + 1, N, at(S + i * CHUNK), 3 * S)
    start = S + 10 * CHUNK + hole
    loss, ref = a.place(12, N, at(start), 3 * S)
    assert (loss.source, loss.count, loss.reason) == (c.Source.PLAYBACK, 1, c.LossReason.SEQUENCE_GAP)
    assert loss.span == c.Span(start_us=S + 10 * CHUNK, end_us=start)
    assert ref.first_sample == 0 and ref.header.span.start_us == start
    ref, = a.place(13, N, at(start + CHUNK), 3 * S)  # and stays on the new anchor
    assert ref.first_sample == N and ref.header.span.start_us == start + CHUNK

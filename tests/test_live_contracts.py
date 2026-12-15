"""Contracts and trace (live/contracts.py, live/trace.py) on synthetic events."""
import io
import json
from dataclasses import replace
from pathlib import Path

import pytest

from freefall.clock import SessionClock
from freefall.live import contracts as c
from freefall.live.trace import Outcome, TraceKind, TraceWriter, read_trace, stopwatch
from live_fixtures import CORRECTION, CORRECTION_TRACE, FakeClock, load

TRACE_KIND = {
    c.Intent: TraceKind.INTENT, c.Evidence: TraceKind.LOOKUP, c.Abstention: TraceKind.LOOKUP,
    c.TargetProposal: TraceKind.BIND, c.Loss: TraceKind.DROP,
}


def find(cls, **match):
    return next(e for e in load() if isinstance(e, cls) and all(getattr(e, k) == v for k, v in match.items()))


def replay():
    """A minimal consumer: drop stale work, trace the rest, act once."""
    clock, out = FakeClock(), io.StringIO()
    trace = TraceWriter(out, "fixture-1", clock)
    generation, paused, newest, speech, intent, acted, seen = 0, False, None, None, None, [], set()
    for e in load():
        received = getattr(getattr(e, "header", None), "received_us", clock.us)
        clock.set(max(clock.us, received))
        if isinstance(e, c.Interruption):
            paused = e.state is c.InterruptState.SUSPECTED
            if e.state is c.InterruptState.CONFIRMED:
                generation = e.generation
                trace.emit(TraceKind.CANCEL, e, reason=c.Reason.CORRECTION)
            continue
        if isinstance(e, c.FrameRef):
            newest = e if newest is None or e.header.seq > newest.header.seq else newest
            continue
        if isinstance(e, c.AudioRef):
            continue
        if hasattr(e, "generation"):
            try:
                c.require_current(e, generation)
            except c.ContractError:
                trace.emit(TraceKind.CANCEL, e, outcome=Outcome.REJECTED, reason=c.Reason.STALE_GENERATION)
                continue
        if isinstance(e, c.SpeechUpdate):
            speech = e
            if e.utterance_id not in seen:
                seen.add(e.utterance_id)
                trace.emit(TraceKind.SPEECH_START, e)
            trace.emit(TraceKind.SPEECH_END if e.state is c.SpeechState.FINAL else TraceKind.PARTIAL, e)
            continue
        trace.emit(TRACE_KIND[type(e)], e)
        if isinstance(e, c.Intent):
            intent = e
        if isinstance(e, c.TargetProposal):
            state = c.DispatchState(session="fixture-1", generation=generation, now_us=clock.us,
                                    paused=paused, newest=newest, window_id=7)
            assert c.check_dispatch(speech, intent, e, state) is None
            acted.append(e.id)
            trace.emit(TraceKind.DISPATCH, e, action_id="action:1")
            for step, kind in enumerate((TraceKind.ACK, TraceKind.MARK_VISIBLE, TraceKind.VERIFY), 1):
                clock.advance(10_000)
                trace.emit(kind, action_id="action:1", generation=generation, outcome=Outcome.OK,
                           duration_us=step * 1000)
    return out.getvalue(), acted


def test_every_event_round_trips_byte_for_byte():
    lines = CORRECTION.read_text().splitlines()
    assert [c.dump_event(e) for e in load()] == lines
    assert {type(e) for e in load()} == set(c.EVENTS.values())


def test_replay_acts_once_and_matches_the_golden_trace():
    text, acted = replay()
    assert acted == ["target:1"]
    assert text == CORRECTION_TRACE.read_text()
    records = list(read_trace(text.splitlines()))
    rejected = [r for r in records if r.reason is c.Reason.STALE_GENERATION]
    assert [(r.utterance_id, r.state) for r in rejected] == [
        ("utt:1", c.SpeechState.CANCELLED), ("utt:1", c.SpeechState.FINAL)]


def test_trace_has_no_payload_text():
    text, _ = replay()
    for secret in ("mark the", "red", "blue", "button", "unique"):
        assert secret not in text
    out = io.StringIO()
    trace = TraceWriter(out, "s", FakeClock())
    for bad in ({"text": "open my bank"}, {"route": "open my bank"}, {"action_id": "open my bank"},
                {"utterance_id": "utt:open"}, {"confidence": float("nan")}, {"duration_us": -1},
                {"count": True}, {"reason": "open my bank"}):
        with pytest.raises(c.ContractError) as err:
            trace.emit(TraceKind.DISPATCH, **bad)
        assert "bank" not in str(err.value)
    assert out.getvalue() == ""


def test_private_text_stays_out_of_repr_and_errors():
    events = load()
    assert not any(s in repr(events) for s in ("mark the", "red peak", "blue button", "button/blue", "unique"))
    raw = json.loads(c.dump_event(find(c.SpeechUpdate, utterance_id="utt:2")))
    raw["data"]["generation"] = "my secret"
    raw["data"]["my secret"] = 1
    with pytest.raises(c.ContractError) as err:
        c.load_event(json.dumps(raw))
    assert "secret" not in str(err.value) and "generation" in str(err.value)
    with pytest.raises(ValueError) as err:
        c.Word(text="my secret" * 99, span=c.Span(start_us=0, end_us=1))
    assert "secret" not in str(err.value)


def target(path, value):
    raw = json.loads(c.dump_event(find(c.TargetProposal)))
    at = raw["data"]
    *parents, leaf = path.split(".")
    for key in parents:
        at = at[key]
    at[leaf] = value
    return json.dumps(raw)


@pytest.mark.parametrize("path,value", [
    ("confidence", float("nan")), ("confidence", float("inf")), ("confidence", 1.1), ("confidence", "0.9"),
    ("expires_us", 1.5), ("expires_us", -1), ("expires_us", True), ("expires_us", 2**53), ("expires_us", None),
    ("generation", float("nan")), ("id", "click here"), ("id", "target:1\n"), ("extra", 1),
    ("frame.header.source", "observer"), ("frame.header.basis", "guess"), ("frame.header.session", "../x"),
    ("frame.header.span.end_us", 0), ("frame.width", 0), ("box.x1", 1), ("box.x1", 5000), ("box.y0", float("-inf")),
])
def test_corrupt_fields_are_rejected(path, value):
    with pytest.raises(c.ContractError):
        c.load_event(target(path, value))


@pytest.mark.parametrize("line", [
    "", "{", "[]", "null", "NaN", "{}", '{"v":2,"type":"abstention","data":{"reason":"gap"}}',
    '{"v":true,"type":"abstention","data":{"reason":"gap"}}', '{"v":1,"type":"tool_call","data":{}}',
    '{"v":1,"type":[],"data":{}}', '{"v":1,"type":"abstention","data":null}', b"\xff", "[" * 100_000,
])
def test_corrupt_lines_are_rejected(line):
    with pytest.raises(c.ContractError):
        c.load_event(line)


def test_one_id_names_one_observation():
    named = {}
    for e in load():
        if hasattr(e, "header") and not isinstance(e, c.Evidence):  # evidence carries its frame's id
            assert named.setdefault(e.header.id, e) is e
    assert {"mic:1", "speech:1", "screen:1"} <= set(named)


def test_speech_and_microphone_chunks_cannot_share_a_source():
    chunk, speech, interruption = find(c.AudioRef), find(c.SpeechUpdate), find(c.Interruption)
    for event, source in ((chunk, c.Source.SPEECH), (speech, c.Source.MIC), (interruption, c.Source.MIC)):
        with pytest.raises(ValueError):
            replace(event, header=replace(event.header, source=source))
    assert replace(interruption, header=replace(interruption.header, source=c.Source.INPUT))


def test_only_recognized_speech_can_speak():
    speech = find(c.SpeechUpdate, utterance_id="utt:2")
    for source in set(c.Source) - {c.Source.SPEECH}:
        with pytest.raises(ValueError):
            replace(speech, header=replace(speech.header, source=source))
    with pytest.raises(ValueError):
        replace(speech, state=c.SpeechState.STABLE)  # still claims to be complete
    with pytest.raises(ValueError):
        replace(speech, state=c.SpeechState.CANCELLED, complete=False)  # still has text


def dispatch(speech=None, intent=None, proposal="fixture", lag=0, age=c.MAX_FRAME_AGE_US, **state):
    base = dict(session="fixture-1", generation=1, now_us=4_400_000, paused=False,
                newest=find(c.TargetProposal).frame, window_id=7)
    result = c.check_dispatch(
        replace(find(c.SpeechUpdate, utterance_id="utt:2"), **(speech or {})),
        replace(find(c.Intent), **(intent or {})),
        find(c.TargetProposal) if proposal == "fixture" else proposal,
        c.DispatchState(**{**base, **state}), max_frame_lag_us=lag, max_frame_age_us=age)
    return result and result.reason


def test_dispatch_needs_current_final_directed_speech():
    R = c.Reason
    assert dispatch() is None
    assert dispatch(generation=2) is R.STALE_GENERATION
    assert dispatch(generation=0) is R.STALE_GENERATION
    assert dispatch(intent={"generation": 0}) is R.STALE_GENERATION
    assert dispatch(proposal=replace(find(c.TargetProposal), generation=0)) is R.STALE_GENERATION
    assert dispatch(session="other") is R.WRONG_SESSION
    assert dispatch(paused=True) is R.PAUSED
    for state in (c.SpeechState.PROVISIONAL, c.SpeechState.STABLE):
        assert dispatch(speech={"state": state, "complete": False}) is R.NOT_FINAL
    assert dispatch(speech={"directed": False}) is R.NOT_DIRECTED
    assert dispatch(speech={"complete": False}) is R.INCOMPLETE
    assert dispatch(intent={"utterance_id": "utt:1"}) is R.MISSING


def test_dispatch_needs_a_fresh_matching_target():
    R, frame = c.Reason, find(c.TargetProposal).frame
    assert dispatch(now_us=6_299_999, age=10_000_000) is None
    assert dispatch(now_us=6_300_000, age=10_000_000) is R.EXPIRED  # the proposal's own expiry
    assert dispatch(now_us=5_800_000) is None
    assert dispatch(now_us=5_800_001) is R.EXPIRED  # capture stalled
    assert dispatch(now_us=4_295_000) is None
    assert dispatch(now_us=4_294_999) is R.EXPIRED  # from the future, beyond its uncertainty
    assert dispatch(window_id=8) is R.TARGET_CHANGED
    assert dispatch(window_id=None) is R.TARGET_CHANGED
    assert dispatch(newest=None) is R.MISSING
    assert dispatch(newest=replace(frame, target_rev=2)) is R.TARGET_CHANGED
    for moved in ({"geometry_rev": 2}, {"display_id": 2}, {"width": 1281}):
        assert dispatch(newest=replace(frame, **moved)) is R.GEOMETRY_CHANGED
    assert dispatch(newest=replace(frame, header=replace(frame.header, session="other"))) is R.WRONG_SESSION
    assert dispatch(intent={"id": "intent:2"}) is R.MISSING

    later = replace(frame, header=replace(frame.header, seq=7, span=c.Span(start_us=4_350_000, end_us=4_350_000)))
    assert dispatch(newest=later) is R.EXPIRED
    assert dispatch(newest=later, lag=50_000) is None
    assert dispatch(newest=later, lag=49_999) is R.EXPIRED
    older = replace(frame, header=replace(frame.header, seq=3))
    assert dispatch(newest=older, lag=1_000_000) is R.EXPIRED


def test_only_untargeted_scroll_or_a_plan_may_lack_a_target():
    assert dispatch(proposal=None) is c.Reason.MISSING
    assert dispatch(proposal=None, intent={"kind": c.IntentKind.SCROLL}) is c.Reason.MISSING
    assert dispatch(proposal=None, intent={"kind": c.IntentKind.SCROLL, "target": ""}) is None
    assert dispatch(proposal=None, intent={"kind": c.IntentKind.PLAN, "target": ""}) is None
    assert dispatch(proposal=None, intent={"kind": c.IntentKind.PLAN, "target": ""}, generation=2) is not None


def test_clocks_do_not_mix():
    a, b = c.RawStamp(clock="client", us=5), c.RawStamp(clock="client", us=9)
    assert b.since(a) == 4
    with pytest.raises(c.ContractError):
        b.since(c.RawStamp(clock="brain", us=5))
    assert c.to_us(1.5) == 1_500_000
    for bad in (float("nan"), float("inf"), -1.0, 1e300, True, "1", None):
        with pytest.raises(c.ContractError):
            c.to_us(bad)
    assert 0 <= c.SessionMicros(SessionClock()).now_us() < 60_000_000
    with stopwatch() as t:
        pass
    assert t.us >= 0
    clock = FakeClock(5)
    with pytest.raises(ValueError):
        clock.set(4)


def test_settings_default_off_and_need_the_timeline():
    assert c.effective_settings({}) == dict.fromkeys(c.SETTINGS, False)
    assert c.effective_settings({c.FAST_COMMANDS: "false", c.TIMELINE: 1}) == dict.fromkeys(c.SETTINGS, False)
    assert not any(c.effective_settings({c.PLAYBACK: True, c.OBSERVER: True}).values())
    assert all(c.effective_settings(dict.fromkeys(c.SETTINGS, True)).values())


def test_trace_reader_rejects_damage():
    lines = CORRECTION_TRACE.read_text().splitlines()
    other = lines[1].replace("fixture-1", "fixture-2")
    back = json.dumps({**json.loads(lines[-1]), "at_us": 0})
    for bad in (lines[1:], [lines[0], lines[2]], [lines[0], other], [*lines[:-1], back],
                [lines[0][:-5]], [lines[0].replace('"v":1', '"v":2')], [*lines, ""]):
        with pytest.raises(c.ContractError):
            list(read_trace(bad))


def test_a_failed_trace_write_does_not_stop_the_session(capsys):
    class Full(io.StringIO):
        writes = 0

        def write(self, text):
            self.writes += 1
            raise OSError("disk full")

    out = Full()
    trace = TraceWriter(out, "s", FakeClock())
    trace.emit(TraceKind.DROP)
    trace.emit(TraceKind.DROP)
    assert out.writes == 1 and "OSError" in capsys.readouterr().err


def test_every_reason_reads_back_as_itself():
    out = io.StringIO()
    trace = TraceWriter(out, "s", FakeClock())
    reasons = [*c.LossReason, *c.Reason]
    for reason in reasons:
        trace.emit(TraceKind.DROP, reason=reason)
    assert all(a.reason is b for a, b in zip(read_trace(out.getvalue().splitlines()), reasons, strict=True))


def test_items_without_a_generation_are_never_current():
    c.require_current(find(c.Intent), 1)
    for item in (find(c.Intent), c.Abstention(reason=c.Reason.GAP), find(c.Evidence)):
        with pytest.raises(c.ContractError):
            c.require_current(item, 0)


def test_the_documented_example_runs():
    doc = (Path(__file__).parents[1] / "docs" / "live-contracts.md").read_text()
    exec(doc.split("```python\n")[1].split("```")[0], {})


def test_real_session_ids_fit():
    from freefall.config import Config
    from freefall.server.session import Session

    assert TraceWriter(io.StringIO(), Session(Config(), None).id, FakeClock()).emit(TraceKind.DROP) is None

"""Redacted JSONL trace of one Live session (version 1). Local file only.

A record has IDs, enums, counts and times. There is no free-text field, so
speech, labels, screenshots, PCM and keys cannot be written by mistake.

Three kinds of time, never mixed:
  at_us        session time when the record was made
  media        capture interval the record is about (contracts.Span)
  duration_us  elapsed time of a step, measured with `stopwatch`
"""
from __future__ import annotations

import sys
import threading
import time
from enum import StrEnum
from typing import Any, Iterable, Iterator, Literal, TextIO

from pydantic import TypeAdapter, ValidationError

from .contracts import (Abstention, AudioRef, Clock, ContractError, Count, EventId, Evidence, FrameRef, Intent,
                        Interruption, Loss, LossReason, Micros, Probability, Reason, SessionId, Source, Span,
                        SpeechState, SpeechUpdate, TargetProposal, contract)

TRACE_VERSION: Literal[1] = 1


class TraceKind(StrEnum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"  # media.end_us = last voiced sample
    PARTIAL = "partial"
    INTENT = "intent"
    LOOKUP = "lookup"
    PLANNER = "planner"
    BIND = "bind"
    DISPATCH = "dispatch"  # input was requested
    ACK = "ack"  # the client says it posted the input
    MARK_VISIBLE = "mark_visible"  # a presentation signal, not a request
    VERIFY = "verify"  # the outcome was checked on a later frame
    CANCEL = "cancel"
    DROP = "drop"


class Outcome(StrEnum):
    OK = "ok"
    ABSTAIN = "abstain"
    REJECTED = "rejected"
    FAILED = "failed"
    CANCELLED = "cancelled"


@contract
class TraceRecord:
    v: Literal[1] = TRACE_VERSION
    n: Count  # record number in this file, from 0, no gaps
    session: SessionId
    kind: TraceKind
    at_us: Micros
    media: Span | None = None
    uncertainty_us: Micros | None = None
    duration_us: Micros | None = None
    generation: Count | None = None
    utterance_id: EventId | None = None
    intent_id: EventId | None = None
    target_id: EventId | None = None
    action_id: EventId | None = None
    frame_id: EventId | None = None
    source: Source | None = None
    state: SpeechState | None = None
    outcome: Outcome | None = None
    reason: Reason | LossReason | None = None
    route: Literal["grammar", "ax", "ocr", "planner", "grounder", "timeline", "observer"] | None = None
    confidence: Probability | None = None
    count: Count | None = None  # lost items, candidates or characters, by kind


_RECORD = TypeAdapter(TraceRecord)


def describe(event: Any) -> dict[str, Any]:
    """The trace fields that are safe to record for a contract event."""
    if isinstance(event, SpeechUpdate):
        return dict(media=event.header.span, uncertainty_us=event.header.uncertainty_us, source=event.header.source,
                    generation=event.generation, utterance_id=event.utterance_id, state=event.state,
                    count=len(event.text))
    if isinstance(event, Interruption):
        return dict(media=event.header.span, uncertainty_us=event.header.uncertainty_us, source=event.header.source,
                    generation=event.generation)
    if isinstance(event, Intent):
        return dict(generation=event.generation, utterance_id=event.utterance_id, intent_id=event.id,
                    media=event.refers_to, outcome=Outcome.OK)
    if isinstance(event, TargetProposal):
        return dict(generation=event.generation, intent_id=event.intent_id, target_id=event.id,
                    frame_id=event.frame.header.id, media=event.frame.header.span,
                    uncertainty_us=event.frame.header.uncertainty_us, confidence=event.confidence,
                    route=event.route, outcome=Outcome.OK)
    if isinstance(event, Evidence):
        frame = next((i for i in event.source_ids if i.startswith("screen:")), None)
        return dict(media=event.header.span, uncertainty_us=event.header.uncertainty_us, source=event.header.source,
                    frame_id=frame, confidence=event.confidence, outcome=Outcome.OK)
    if isinstance(event, Abstention):
        return dict(outcome=Outcome.ABSTAIN, reason=event.reason, count=event.candidates)
    if isinstance(event, Loss):
        return dict(media=event.span, source=event.source, reason=event.reason, count=event.count)
    if isinstance(event, (FrameRef, AudioRef)):
        frame = event.header.id if isinstance(event, FrameRef) else None
        return dict(media=event.header.span, uncertainty_us=event.header.uncertainty_us,
                    source=event.header.source, frame_id=frame)
    raise ContractError("not a contract event")


class stopwatch:
    """`with stopwatch() as t: ...` then `duration_us=t.us`. Not a session time."""

    us = 0

    def __enter__(self) -> stopwatch:
        self._start = time.perf_counter_ns()
        return self

    def __exit__(self, *exc) -> None:
        self.us = (time.perf_counter_ns() - self._start) // 1000


class TraceWriter:
    """Writes validated records to an open text file. Thread-safe.

    Invalid fields raise: that is a caller bug. A failed disk write only turns
    the trace off, because tracing must not stop a Live session.
    """

    def __init__(self, out: TextIO, session: str, clock: Clock) -> None:
        self._out: TextIO | None = out
        self._session = session
        self._clock = clock
        self._n = 0
        self._lock = threading.Lock()

    def emit(self, kind: TraceKind, event: Any = None, **fields: Any) -> None:
        """Record `kind`, with fields taken from `event` and then overridden."""
        if event is not None:
            fields = {**describe(event), **fields}
        # ponytail: one small flushed write per event on the caller's thread.
        # Use a queue if traces ever show it delaying dispatch.
        with self._lock:
            if self._out is None:
                return
            try:
                record = TraceRecord(n=self._n, session=self._session, kind=kind, at_us=self._clock.now_us(), **fields)
            except (ValidationError, TypeError):
                raise ContractError("invalid trace fields") from None
            line = _RECORD.dump_json(record, exclude_none=True).decode()
            try:
                self._out.write(line + "\n")
                self._out.flush()
            except (OSError, ValueError) as exc:
                self._out = None
                print(f"Live trace stopped: {type(exc).__name__}", file=sys.stderr, flush=True)
                return
            self._n += 1


def read_trace(lines: Iterable[str]) -> Iterator[TraceRecord]:
    """Parse one session's trace. Raises on corrupt, missing or mixed records."""
    session, last_us = None, 0
    for n, line in enumerate(lines):
        try:
            record = _RECORD.validate_json(line)
        except ValidationError:
            raise ContractError(f"invalid trace record {n}") from None
        if record.n != n or record.at_us < last_us or record.session != (session or record.session):
            raise ContractError(f"trace record {n} is out of order or from another session")
        session, last_us = record.session, record.at_us
        yield record

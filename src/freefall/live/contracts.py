"""Frozen event contracts for the experimental Live paths (version 1).

Producers and consumers of speech, frames, sounds, observations and target
proposals share these types. They hold references and timing, never media:
JPEG and PCM bytes travel beside a `FrameRef` or `AudioRef`, not inside one.
See docs/live-contracts.md for the rules and worked examples.

Time: every `*_us` value is an integer microsecond on the brain's session
timeline (zero = `SessionClock` start). A stamp from any other clock is a
`RawStamp` until a `ClockMapper` places it on that timeline.
"""
from __future__ import annotations

import json
import math
from enum import StrEnum
from typing import Annotated, Any, AsyncIterator, Protocol, Sequence, TypeVar, dataclass_transform

from pydantic import ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError, model_validator
from pydantic.dataclasses import dataclass

CONTRACT_VERSION = 1

# ------------------------------------------------------------------- settings
FAST_COMMANDS = "live_fast_commands"
TIMELINE = "live_timeline"
PLAYBACK = "live_playback"
OBSERVER = "live_observer"
SETTINGS = (FAST_COMMANDS, TIMELINE, PLAYBACK, OBSERVER)  # all default to False
NEEDS_TIMELINE = (PLAYBACK, OBSERVER)


def effective_settings(requested) -> dict[str, bool]:
    """The switches that may really run. Only a literal True enables one."""
    on = {name: requested.get(name) is True for name in SETTINGS}
    for name in NEEDS_TIMELINE:
        on[name] = on[name] and on[TIMELINE]
    return on


# ------------------------------------------------- media extension (with F, H, I)
# The 13-byte media header is unchanged. A client advertises these in
# session.create; without them the brain keeps the legacy behavior.
CAP_TIMED_MEDIA = "live.timedMedia.v1"  # kind 1/2 stamps are capture times, see docs
CAP_PLAYBACK = "live.playback.v1"  # can send kind 4 when asked
MEDIA_PLAYBACK = 4  # client -> brain: app audio, PCM16LE 24 kHz mono; never sent to STT
MEDIA_RATE = 24_000

# ------------------------------------------------------------------ primitives
T = TypeVar("T")
MAX_INT = 2**53 - 1  # exact in JSON readers that use doubles
_CONFIG = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)


@dataclass_transform(frozen_default=True, kw_only_default=True, field_specifiers=(Field,))
def contract(cls: type[T]) -> type[T]:
    """Frozen, keyword-only, strictly validated dataclass."""
    return dataclass(frozen=True, kw_only=True, config=_CONFIG)(cls)  # type: ignore[return-value]


Count = Annotated[int, Field(ge=0, le=MAX_INT)]
Micros = Count
Probability = Annotated[float, Field(ge=0, le=1)]
SessionId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,80}$")]
# IDs are a fixed prefix plus a number or hex token, so one cannot carry text.
ID_PREFIXES = ("mic", "speech", "playback", "screen", "ax", "acoustic", "observer", "input",
               "utt", "intent", "target", "action")
EventId = Annotated[str, StringConstraints(pattern=rf"^({'|'.join(ID_PREFIXES)}):[0-9a-f]{{1,32}}$")]
Text = Annotated[str, StringConstraints(max_length=4000)]
Label = Annotated[str, StringConstraints(max_length=400)]


class ContractError(ValueError):
    """Invalid, stale or foreign contract data. Messages never quote the data."""


class Source(StrEnum):
    MIC = "mic"  # microphone chunks only
    SPEECH = "speech"  # what was recognized in them: updates and interruptions
    PLAYBACK = "playback"  # application audio
    SCREEN = "screen"
    AX = "ax"
    ACOUSTIC = "acoustic"  # detected sound cue
    OBSERVER = "observer"  # audiovisual model
    INPUT = "input"  # the user's own mouse or keyboard


class Basis(StrEnum):
    """Where a capture time came from, best first."""

    CAPTURE = "capture"  # device or ScreenCaptureKit stamp, mapped
    SAMPLES = "samples"  # counted PCM samples from a mapped anchor
    CLIENT = "client"  # client clock read near capture or at send, mapped
    RECEIPT = "receipt"  # only the brain's arrival time is known
    SYNTHETIC = "synthetic"  # test data


class SpeechState(StrEnum):
    PROVISIONAL = "provisional"  # any word may still change
    STABLE = "stable"  # all of `text` is a settled prefix: read-only preparation allowed
    FINAL = "final"
    CANCELLED = "cancelled"


class InterruptState(StrEnum):
    SUSPECTED = "suspected"  # pause dispatch, keep the generation
    CONFIRMED = "confirmed"  # carries the new generation; older work is dead
    DISMISSED = "dismissed"  # it was noise: resume


class InterruptKind(StrEnum):
    STOP = "stop"
    TAKEOVER = "takeover"
    CORRECTION = "correction"
    UNKNOWN = "unknown"


class IntentKind(StrEnum):
    SCROLL = "scroll"
    MARK = "mark"
    SELECT = "select"
    PLAN = "plan"  # ambiguous or multi-step: give the whole text to the planner


class Reason(StrEnum):
    """Why a step abstained, was rejected or was cancelled."""

    MISSING = "missing"
    AMBIGUOUS = "ambiguous"
    EXPIRED = "expired"
    GAP = "gap"  # the time asked about falls in lost or unobserved data
    LOW_CONFIDENCE = "low_confidence"
    GEOMETRY_CHANGED = "geometry_changed"
    TARGET_CHANGED = "target_changed"
    STALE_GENERATION = "stale_generation"
    WRONG_SESSION = "wrong_session"
    PAUSED = "paused"
    NOT_FINAL = "not_final"
    NOT_DIRECTED = "not_directed"
    INCOMPLETE = "incomplete"
    UNMAPPED_CLOCK = "unmapped_clock"
    PRIVACY = "privacy"
    UNAVAILABLE = "unavailable"
    UNSUPPORTED = "unsupported"
    TIMEOUT = "timeout"
    STOP = "stop"
    TAKEOVER = "takeover"
    CORRECTION = "correction"
    ERROR = "error"


class LossReason(StrEnum):
    QUEUE_FULL = "queue_full"
    SEQUENCE_GAP = "sequence_gap"
    LATE = "late"
    DISCONTINUITY = "discontinuity"
    CAPACITY = "capacity"
    PRIVACY = "privacy_guard"  # no value is shared with Reason: a trace stores either
    DISCONNECT = "disconnect"
    INVALID = "invalid"


@contract
class RawStamp:
    """A reading of some other clock, such as `client`. Not a session time."""

    clock: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
    us: Micros

    def since(self, earlier: RawStamp) -> int:
        if self.clock != earlier.clock:
            raise ContractError("cannot subtract stamps from different clocks")
        return self.us - earlier.us


def to_us(seconds: float) -> int:
    """Seconds (media header, SessionClock) to integer microseconds."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
        raise ContractError("time is not a finite number")
    us = round(seconds * 1_000_000)
    if not 0 <= us <= MAX_INT:
        raise ContractError("time is out of range")
    return us


@contract
class Span:
    """Closed capture interval. An instant has start_us == end_us."""

    start_us: Micros
    end_us: Micros

    @model_validator(mode="after")
    def _ordered(self):
        if self.end_us < self.start_us:
            raise ValueError("span ends before it starts")
        return self


@contract
class Header:
    """Identity and timing that every observation carries."""

    session: SessionId
    source: Source
    seq: Count  # one counter per session and source; delivery may be reordered
    span: Span  # when it happened
    uncertainty_us: Micros  # each end of `span` may be off by this much
    basis: Basis
    received_us: Micros  # when the brain got it; never a stand-in for `span` unless basis=receipt

    @property
    def id(self) -> str:
        return f"{self.source}:{self.seq:x}"


def _require_source(header: Header, *allowed: Source) -> None:
    if header.source not in allowed:
        raise ValueError("source not allowed for this event")


# ---------------------------------------------------------------- observations
@contract
class FrameRef:
    """One original frame the privacy guard admitted. `header.seq` is the wire seq."""

    header: Header
    width: Annotated[int, Field(gt=0, le=32768)]  # frame pixels
    height: Annotated[int, Field(gt=0, le=32768)]
    display_id: Annotated[int, Field(ge=0, le=0xFFFFFFFF)]
    geometry_rev: Count  # bump on any move, resize, crop or scale change
    target_rev: Count  # bump when the captured app, window or privacy scope changes

    @model_validator(mode="after")
    def _source(self):
        _require_source(self.header, Source.SCREEN)
        return self


@contract
class AudioRef:
    """Timing for one PCM16LE mono chunk whose bytes travel beside it."""

    header: Header
    rate: Annotated[int, Field(ge=8000, le=192_000)]
    first_sample: Count  # offset since this source started or last lost data
    samples: Annotated[int, Field(gt=0, le=MAX_INT)]

    @model_validator(mode="after")
    def _source(self):
        _require_source(self.header, Source.MIC, Source.PLAYBACK)
        return self


@contract
class Loss:
    """Data that will never arrive. Lookups inside `span` must abstain with GAP."""

    session: SessionId
    source: Source
    span: Span
    count: Annotated[int, Field(gt=0, le=MAX_INT)]
    reason: LossReason


@contract
class Word:
    text: Label = Field(repr=False)
    span: Span
    confidence: Probability | None = None


@contract
class SpeechUpdate:
    """The whole current text of one utterance. Each update replaces the last."""

    header: Header
    utterance_id: EventId
    generation: Count
    state: SpeechState
    text: Text = Field(default="", repr=False)
    words: tuple[Word, ...] = Field(default=(), repr=False)
    directed: bool = False  # addressed to Freefall, decided by the existing filter
    complete: bool = False  # a whole command, not a fragment

    @model_validator(mode="after")
    def _authority(self):
        _require_source(self.header, Source.SPEECH)
        if not self.utterance_id.startswith("utt:"):
            raise ValueError("not an utterance id")
        if self.state is SpeechState.CANCELLED and (self.text or self.words):
            raise ValueError("a cancelled utterance carries no text")
        if self.complete and self.state is not SpeechState.FINAL:
            raise ValueError("only final speech can be complete")
        return self


@contract
class Interruption:
    header: Header  # speech (same counter as SpeechUpdate) or input
    generation: Count
    state: InterruptState
    kind: InterruptKind = InterruptKind.UNKNOWN

    @model_validator(mode="after")
    def _source(self):
        _require_source(self.header, Source.SPEECH, Source.INPUT)
        if self.state is InterruptState.CONFIRMED and self.kind is InterruptKind.UNKNOWN:
            raise ValueError("a confirmed interruption needs a kind")
        return self


@contract
class Evidence:
    """Something observed, for lookups, sound cues and observer answers.

    `value` is untrusted data (a label or an answer). It never authorizes an
    action and never enters an instruction channel.
    """

    header: Header
    source_ids: Annotated[tuple[EventId, ...], Field(min_length=1, max_length=64)]  # original frames or events
    confidence: Probability
    expires_us: Micros
    value: Label = Field(default="", repr=False)


@contract
class Abstention:
    """An explicit "I do not know". Callers clarify or stop, never guess."""

    reason: Reason
    candidates: Count = 0


# ------------------------------------------------------------- intent and target
@contract
class Intent:
    """One parsed request. Preparation may use it early; dispatch needs check_dispatch."""

    id: EventId
    utterance_id: EventId
    generation: Count
    kind: IntentKind
    text: Text = Field(default="", repr=False)  # the full request, for PLAN
    target: Label = Field(default="", repr=False)  # what the user named
    dx: Annotated[int, Field(ge=-100, le=100)] = 0  # scroll lines, as in "scroll @x 0 5"
    dy: Annotated[int, Field(ge=-100, le=100)] = 0
    refers_to: Span | None = None  # when the user meant; None = the current screen


@contract
class Box:
    """Pixels of the proposal's own frame, origin top left."""

    x0: Annotated[float, Field(ge=0)]
    y0: Annotated[float, Field(ge=0)]
    x1: Annotated[float, Field(ge=0)]
    y1: Annotated[float, Field(ge=0)]

    @model_validator(mode="after")
    def _area(self):
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("empty box")
        return self


@contract
class TargetProposal:
    """Where an intent would act. A proposal is never permission to act."""

    id: EventId
    intent_id: EventId
    generation: Count
    frame: FrameRef  # the frame `box` was found on: display, geometry and frame ID
    window_id: Annotated[int, Field(ge=0, le=0xFFFFFFFF)] | None
    identity: Label = Field(repr=False)  # resolver's stable key for re-finding it
    box: Box
    confidence: Probability
    route: Annotated[str, StringConstraints(pattern=r"^(ax|ocr|planner|grounder)$")]
    reason: Label = Field(default="", repr=False)  # for the user, not for telemetry
    evidence: tuple[EventId, ...] = ()
    expires_us: Micros

    @model_validator(mode="after")
    def _inside(self):
        if self.box.x1 > self.frame.width or self.box.y1 > self.frame.height:
            raise ValueError("box is outside its frame")
        return self


@contract
class DispatchState:
    """What is true right now, read at the last boundary before input."""

    session: SessionId
    generation: Count
    now_us: Micros
    paused: bool
    newest: FrameRef | None
    window_id: Annotated[int, Field(ge=0, le=0xFFFFFFFF)] | None = None


# The app resends an unchanged screen every 1.0 s (CaptureOptions.heartbeat).
MAX_FRAME_AGE_US = 1_500_000


def check_dispatch(speech: SpeechUpdate, intent: Intent, proposal: TargetProposal | None,
                   state: DispatchState, *, max_frame_lag_us: int = 0,
                   max_frame_age_us: int = MAX_FRAME_AGE_US) -> Abstention | None:
    """None when these contracts allow input, else why not.

    This adds to the safety gate, confirmations and live.bindFrame. It
    replaces none of them. By default the proposal must have been re-found on
    the newest frame itself. `max_frame_lag_us` relaxes that for screens that
    change constantly. The newest frame must itself be recent, because frames
    the privacy guard drops never become `state.newest`.
    """
    def no(reason: Reason) -> Abstention:
        return Abstention(reason=reason)

    if speech.header.session != state.session:
        return no(Reason.WRONG_SESSION)
    if speech.generation != state.generation or intent.generation != state.generation:
        return no(Reason.STALE_GENERATION)
    if state.paused:
        return no(Reason.PAUSED)
    if speech.state is not SpeechState.FINAL:
        return no(Reason.NOT_FINAL)
    if not speech.directed:
        return no(Reason.NOT_DIRECTED)
    if not speech.complete:
        return no(Reason.INCOMPLETE)
    if intent.utterance_id != speech.utterance_id:
        return no(Reason.MISSING)
    if proposal is None:
        # Only an untargeted scroll acts without a target. PLAN may start the
        # planner, whose actions keep their own binding and checks.
        targeted = intent.kind in (IntentKind.MARK, IntentKind.SELECT) or bool(intent.target)
        return no(Reason.MISSING) if targeted else None
    new = state.newest
    if proposal.generation != state.generation:
        return no(Reason.STALE_GENERATION)
    if proposal.intent_id != intent.id or new is None:
        return no(Reason.MISSING)
    if {proposal.frame.header.session, new.header.session} != {state.session}:
        return no(Reason.WRONG_SESSION)
    if state.now_us >= proposal.expires_us:
        return no(Reason.EXPIRED)
    age_us = state.now_us - new.header.span.end_us
    if not -new.header.uncertainty_us <= age_us <= max_frame_age_us:
        return no(Reason.EXPIRED)
    old = proposal.frame
    if old.target_rev != new.target_rev or proposal.window_id != state.window_id:
        return no(Reason.TARGET_CHANGED)
    if (old.display_id, old.geometry_rev, old.width, old.height) != (
            new.display_id, new.geometry_rev, new.width, new.height):
        return no(Reason.GEOMETRY_CHANGED)
    lag_us = new.header.span.start_us - old.header.span.start_us
    if old.header.seq != new.header.seq and not (
            old.header.seq < new.header.seq and 0 <= lag_us <= max_frame_lag_us):
        return no(Reason.EXPIRED)  # re-find it on the newest frame first
    return None


def require_current(item: Any, generation: int) -> None:
    """Raise unless `item` carries this generation. Use after every await.

    `Abstention`, `Evidence`, frames and losses carry none, so they always
    raise. For those, pass the speech, intent or proposal that was awaited on.
    """
    if getattr(item, "generation", None) != generation:
        raise ContractError("stale generation")


# --------------------------------------------------------------------- codec
EVENTS = {
    "frame": FrameRef, "audio": AudioRef, "loss": Loss, "speech": SpeechUpdate,
    "interruption": Interruption, "evidence": Evidence, "abstention": Abstention,
    "intent": Intent, "target": TargetProposal,
}
_ADAPTERS: dict[str, TypeAdapter[Any]] = {name: TypeAdapter(cls) for name, cls in EVENTS.items()}
_NAMES = {cls: name for name, cls in EVENTS.items()}


def dump_event(event: Any) -> str:
    """One JSON line. It holds speech and labels: keep it out of telemetry."""
    name = _NAMES[type(event)]
    data = _ADAPTERS[name].dump_python(event, mode="json")
    return json.dumps({"v": CONTRACT_VERSION, "type": name, "data": data}, allow_nan=False)


def load_event(line: str | bytes) -> Any:
    try:
        raw = json.loads(line)
        if not isinstance(raw, dict) or set(raw) != {"v", "type", "data"}:
            raise ContractError("not a contract event")
        if type(raw["v"]) is not int or raw["v"] != CONTRACT_VERSION:
            raise ContractError("unsupported contract version")
        if not isinstance(raw["type"], str) or raw["type"] not in _ADAPTERS:
            raise ContractError("unknown event type")
        return _ADAPTERS[raw["type"]].validate_json(json.dumps(raw["data"]))
    except ContractError:
        raise
    except ValidationError as exc:
        # Field names only: locations in our own schema, never the input.
        # An unexpected key is input too, so it is not named.
        where = {"unexpected field" if e["type"] in ("extra_forbidden", "unexpected_keyword_argument")
                 else ".".join(map(str, e["loc"])) or "event" for e in exc.errors(include_input=False)}
        raise ContractError("invalid fields: " + ", ".join(sorted(where))) from None
    except (ValueError, RecursionError):
        raise ContractError("not valid JSON") from None


# ------------------------------------------------------------------ interfaces
class Clock(Protocol):
    def now_us(self) -> int: ...


class SessionMicros:
    """`Clock` over the session's existing SessionClock."""

    def __init__(self, clock) -> None:
        self._clock = clock

    def now_us(self) -> int:
        return to_us(self._clock.now())


@contract
class Mapped:
    us: Micros
    uncertainty_us: Micros
    basis: Basis


class ClockMapper(Protocol):  # D
    def observe(self, stamp: RawStamp, received_us: int) -> None: ...
    def to_session(self, stamp: RawStamp) -> Mapped | Abstention: ...
    def reset(self) -> None: ...


class SpeechStream(Protocol):  # C
    def feed(self, ref: AudioRef, pcm: bytes) -> None: ...  # never blocks; mic only
    def events(self) -> AsyncIterator[SpeechUpdate | Interruption | Loss]: ...
    def set_generation(self, generation: int) -> None: ...  # I owns the counter
    async def close(self) -> None: ...


class TimelineIndex(Protocol):  # D
    def add_frame(self, ref: FrameRef, jpeg: bytes) -> None: ...  # after the privacy guard
    def add(self, event: Evidence | Loss) -> None: ...
    def at(self, us: int, tolerance_us: int) -> Evidence | Abstention: ...
    def frame(self, frame_id: str) -> tuple[FrameRef, bytes] | Abstention: ...  # with its kept thumbnail
    def recent(self, duration_us: int) -> Sequence[FrameRef | Evidence | Loss]: ...  # oldest first
    def clear(self) -> None: ...  # synchronous: buffers are gone on return


class IntentParser(Protocol):  # E
    def parse(self, speech: SpeechUpdate) -> Intent | Abstention: ...


class TargetResolver(Protocol):  # E
    async def propose(self, intent: Intent, frame: FrameRef,
                      evidence: Evidence | None = None) -> TargetProposal | Abstention: ...
    async def refind(self, proposal: TargetProposal, newest: FrameRef) -> TargetProposal | Abstention: ...


class SoundCueDetector(Protocol):  # F
    def arm(self, label: str, expires_us: int) -> None: ...
    def feed(self, ref: AudioRef, pcm: bytes) -> Sequence[Evidence]: ...
    def disarm(self) -> None: ...


class AVObserver(Protocol):  # G
    def offer_frame(self, ref: FrameRef, jpeg: bytes) -> bool: ...  # False = dropped; never blocks
    def offer_audio(self, ref: AudioRef, pcm: bytes) -> bool: ...
    def observations(self) -> AsyncIterator[Evidence | Abstention | Loss]: ...
    async def close(self) -> None: ...

"""Find the one visible thing a spoken label names. Returns proposals, never acts.

    resolver = LocalTargetResolver(session, clock, look, ocr)
    resolver.observe(snapshot)                        # every new element table
    proposal = await resolver.propose(intent, newest)  # TargetProposal or Abstention
    proposal = await resolver.refind(proposal, newest)  # again, right before check_dispatch
    resolver.clear()                                   # stop, privacy trip, disconnect

Routes: the accessibility (AX) table of the target app, then text recognition
(OCR) inside the approved crop. Both need an exact, unique label. There is no
scoring: a near match, a duplicate or a stale view abstains, and the caller asks
the user or uses the planner.

A label is first matched on the screens shown while the user spoke. That gives an
identity (role and name). The identity is then found again on the newest frame,
and only that frame supplies coordinates.

Labels are app content. They are compared with what the user said and are never
read as instructions. Snapshots hold labels in memory for at most HISTORY_US.
"""
from __future__ import annotations

import asyncio
import itertools
from collections import Counter
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Sequence

from ..elements import MAX_TEXT, ElementTable
from .contracts import (
    MAX_FRAME_AGE_US, Abstention, Box, Clock, ContractError, Evidence, FrameRef, Intent, IntentKind, Reason,
    Span, TargetProposal,
)
from .fast_commands import normalize
from .resolve import INTERACTIVE, ROLE_WORDS, TEXT_ROLES

HISTORY_US = 10_000_000
MAX_SNAPSHOTS = 32
TTL_US = 2_000_000  # how long a proposal may wait for its final check
MIN_OCR = 0.8
CONTROLS = INTERACTIVE - {"AXStaticText", "AXImage"}
SEP = "\x1f"


@dataclass(frozen=True)
class Snapshot:
    """What one admitted frame showed. Boxes are in that frame's pixels."""

    frame: FrameRef
    window_id: int | None
    elements: Sequence[dict] | None = field(repr=False)  # None: accessibility gave no answer
    region: Box | None = None  # the approved crop. OCR needs one; elements outside it are hidden
    truncated: bool = False

    @classmethod
    def of_table(cls, frame: FrameRef, window_id: int | None, table: ElementTable | None,
                 region: Box | None = None) -> Snapshot:
        """Use `table` only if it was read for exactly this frame."""
        if table is None or table.frame_seq != frame.header.seq or not table.fits(frame.width, frame.height):
            return cls(frame, window_id, None, region)
        return cls(frame, window_id, tuple(table.elements.values()), region, table.truncated)


@dataclass(frozen=True)
class OcrText:
    text: str = field(repr=False)
    box: Box  # frame pixels, not crop pixels
    confidence: float


Look = Callable[[FrameRef], Awaitable[Snapshot | None]]
Ocr = Callable[[FrameRef, Box], Awaitable[Sequence[OcrText] | None]]  # None: no pixels or no reader


@dataclass(frozen=True)
class _Hit:
    route: str
    role: str
    name: str
    box: Box
    confidence: float = 1.0
    enabled: bool = True

    @property
    def key(self) -> tuple[str, str, str]:
        return self.route, self.role, normalize(self.name)


Wanted = Sequence[tuple[str, set[str] | None]]  # normalized label, roles allowed (None: any)


def _no(reason: Reason, candidates: int = 0) -> Abstention:
    return Abstention(reason=reason, candidates=candidates)


def _wanted(target: str) -> Wanted:
    """"Save button" is a label of that name, or a button named "Save"."""
    label = normalize(target)
    name, _, last = label.rpartition(" ")
    if name and last in ROLE_WORDS:
        return [(label, None), (name, ROLE_WORDS[last])]
    return [(label, None)]


def _visible(snap: Snapshot, x0: float, y0: float, x1: float, y1: float) -> Box | None:
    """The part inside the approved area, or None if the centre is not in it."""
    r = snap.region or Box(x0=0.0, y0=0.0, x1=float(snap.frame.width), y1=float(snap.frame.height))
    right, bottom = min(r.x1, snap.frame.width), min(r.y1, snap.frame.height)
    if not (x0 < x1 and y0 < y1 and r.x0 <= (x0 + x1) / 2 < right and r.y0 <= (y0 + y1) / 2 < bottom):
        return None
    return Box(x0=float(max(x0, r.x0)), y0=float(max(y0, r.y0)), x1=float(min(x1, right)), y1=float(min(y1, bottom)))


def _names(el: dict) -> list[str]:
    """What the user can read or hear. The developer's identifier and typed text are not labels."""
    keys = ("title", "label", "placeholder", "value") if el.get("role") == "AXStaticText" else ("title", "label", "placeholder")
    return [el[k][:MAX_TEXT] for k in keys if isinstance(el.get(k), str)]


def _inside(a: Box, b: Box) -> bool:
    return b.x0 <= a.x0 and b.y0 <= a.y0 and a.x1 <= b.x1 and a.y1 <= b.y1


def _distinct(hits: list[_Hit]) -> list[_Hit]:
    """Accessibility lists a control and its own text separately. Keep one of them.

    Two nested controls count as one only if a click on the outer one's centre
    reaches the inner one.
    """
    out: list[_Hit] = []
    for h in sorted(hits, key=lambda h: (h.role not in CONTROLS, (h.box.x1 - h.box.x0) * (h.box.y1 - h.box.y0))):
        x, y = (h.box.x0 + h.box.x1) / 2, (h.box.y0 + h.box.y1) / 2
        same = any((h.role not in CONTROLS and _inside(h.box, k.box))
                   or (_inside(k.box, h.box) and k.box.x0 <= x <= k.box.x1 and k.box.y0 <= y <= k.box.y1) for k in out)
        if not same:
            out.append(h)
    return out


def _find_ax(snap: Snapshot, wanted: Wanted, select: bool) -> _Hit | Abstention:
    hits = []
    for el in snap.elements or ():
        role = el.get("role")
        rect = [v for v in (el.get(k) for k in ("x", "y", "w", "h")) if isinstance(v, (int, float))]
        if not isinstance(role, str) or len(role) > 64 or len(rect) != 4:
            continue
        name = next((n for n in _names(el) for want, roles in wanted
                     if normalize(n) == want and (roles is None or role in roles)), None)
        x, y, w, h = rect
        box = _visible(snap, x, y, x + w, y + h) if name else None
        if name and box:
            hits.append(_Hit("ax", role, name, box, enabled=el.get("enabled") is not False))
    if select and any(h.role in CONTROLS for h in hits):
        hits = [h for h in hits if h.role in CONTROLS]  # a heading with the same text is not a rival
    hits = _distinct(hits)
    if len(hits) > 1:
        return _no(Reason.AMBIGUOUS, len(hits))
    if hits and snap.truncated:
        # ponytail: a cut table cannot prove there is no duplicate. Raise the client's
        # limit, or have it report what was cut, if large pages miss too often.
        return _no(Reason.LOW_CONFIDENCE, 1)
    return hits[0] if hits else _no(Reason.MISSING)


class LocalTargetResolver:
    """`contracts.TargetResolver` for one session. Use it from the session's event loop.

    `look` returns the snapshot for a frame, waiting briefly for its element table.
    `ocr` reads text in a crop of a frame. Without it only accessibility is used.
    Call `contracts.require_current(intent, generation)` after every await on this.
    """

    def __init__(self, session: str, clock: Clock, look: Look, ocr: Ocr | None = None, *, timeout_s: float = 0.5):
        self.session, self.clock, self.look, self.ocr, self.timeout_s = session, clock, look, ocr, timeout_s
        self.stats: Counter[str] = Counter()  # results by route or abstention reason. Holds no labels
        self._seen: dict[int, Snapshot] = {}  # by frame sequence number
        self._ids = itertools.count(1)
        self._epoch = 0

    # ---------------------------------------------------------------- history
    def observe(self, snap: Snapshot) -> None:
        """Remember what a frame showed, so a later command can refer to it."""
        if snap.frame.header.session != self.session:
            raise ContractError("snapshot belongs to another session")
        self._seen[snap.frame.header.seq] = snap
        oldest = self.clock.now_us() - HISTORY_US
        self._seen = {n: s for n, s in sorted(self._seen.items())[-MAX_SNAPSHOTS:]
                      if s.frame.header.span.end_us >= oldest}

    def clear(self) -> None:
        self._epoch += 1  # a look in progress must not bring anything back
        self._seen = {}

    # ----------------------------------------------------------------- public
    async def propose(self, intent: Intent, frame: FrameRef,
                      evidence: Evidence | None = None) -> TargetProposal | Abstention:
        return await self._bounded(self._propose(intent, frame, evidence))

    async def refind(self, proposal: TargetProposal, newest: FrameRef) -> TargetProposal | Abstention:
        return await self._bounded(self._refind(proposal, newest))

    # --------------------------------------------------------------- internal
    async def _bounded(self, work) -> TargetProposal | Abstention:
        try:
            result = await asyncio.wait_for(work, self.timeout_s)
        except TimeoutError:
            result = _no(Reason.TIMEOUT)
        except Exception:  # a failed reader. Its message could hold labels, so it is not reported
            result = _no(Reason.ERROR)
        self.stats[result.route if isinstance(result, TargetProposal) else result.reason.value] += 1
        return result

    async def _propose(self, intent, frame, evidence):
        if intent.kind is IntentKind.PLAN or not normalize(intent.target):
            return _no(Reason.UNSUPPORTED)
        if frame.header.session != self.session or (evidence and evidence.header.session != self.session):
            return _no(Reason.WRONG_SESSION)
        if evidence and evidence.expires_us <= self.clock.now_us():
            return _no(Reason.EXPIRED)
        select, wanted = intent.kind is IntentKind.SELECT, _wanted(intent.target)
        now = await self._see(frame)
        if now is None:
            return _no(Reason.UNAVAILABLE)
        sources: tuple[str, ...] = ()
        route = None
        if evidence or intent.refers_to:
            then = self._screens(intent.refers_to, evidence)
            if not then:
                return _no(Reason.GAP)
            if any(self._other_target(s, now) for s in then):
                return _no(Reason.TARGET_CHANGED)
            found = [await self._find(s, wanted, select) for s in then]
            hits = [f for f in found if isinstance(f, _Hit)]
            unsure = [f for f in found if isinstance(f, Abstention) and f.reason is not Reason.MISSING]
            if unsure or not hits:
                return (unsure or found)[0]
            if len({h.key for h in hits}) > 1:
                return _no(Reason.AMBIGUOUS, len({h.key for h in hits}))
            route, wanted = hits[0].route, [(normalize(hits[0].name), {hits[0].role})]
            sources = tuple(s.frame.header.id for s in then)
        hit = await self._find(now, wanted, select, route)
        return self._bind(hit, now, intent.id, intent.generation, select, sources)

    async def _refind(self, old, newest):
        if {old.frame.header.session, newest.header.session} != {self.session}:
            return _no(Reason.WRONG_SESSION)
        if self.clock.now_us() >= old.expires_us or newest.header.seq < old.frame.header.seq:
            return _no(Reason.EXPIRED)
        if newest.target_rev != old.frame.target_rev:
            return _no(Reason.TARGET_CHANGED)
        use, role, name = old.identity.split(SEP, 2)
        now = await self._see(newest)
        if now is None:
            return _no(Reason.UNAVAILABLE)
        if now.window_id != old.window_id:
            return _no(Reason.TARGET_CHANGED)
        select = use == IntentKind.SELECT
        hit = await self._find(now, [(normalize(name), {role})], select, old.route)
        return self._bind(hit, now, old.intent_id, old.generation, select, old.evidence)

    def _bind(self, hit, snap, intent_id, generation, select, sources):
        if isinstance(hit, Abstention):
            return hit
        if select and not hit.enabled:
            return _no(Reason.UNAVAILABLE, 1)
        use = IntentKind.SELECT if select else IntentKind.MARK
        return TargetProposal(
            id=f"target:{next(self._ids):x}", intent_id=intent_id, generation=generation, frame=snap.frame,
            window_id=snap.window_id, identity=SEP.join((use, hit.role, hit.name)), box=hit.box,
            confidence=hit.confidence, route=hit.route, reason="the only visible match for that name",
            evidence=sources, expires_us=self.clock.now_us() + TTL_US)

    async def _see(self, frame: FrameRef) -> Snapshot | None:
        snap = self._seen.get(frame.header.seq)
        if snap is None or snap.frame != frame or snap.elements is None:
            epoch = self._epoch
            snap = await self.look(frame)
            if snap is None or snap.frame != frame or epoch != self._epoch:
                return None
            self.observe(snap)
        return snap

    def _screens(self, spoken: Span | None, evidence: Evidence | None) -> list[Snapshot]:
        """Every remembered screen the user could have meant, oldest first."""
        seen = [s for _, s in sorted(self._seen.items())]
        if evidence:
            wanted = {i for i in evidence.source_ids if i.startswith("screen:")}
            found = [s for s in seen if s.frame.header.id in wanted]
            return found if wanted and len(found) == len(wanted) else []
        if spoken is None:
            return []
        start, end = spoken.start_us, spoken.end_us
        before, during = [], []
        for s in seen:
            h = s.frame.header
            if h.span.end_us + h.uncertainty_us < start:
                before = [s] if start - h.span.end_us <= MAX_FRAME_AGE_US else []
            elif h.span.start_us - h.uncertainty_us <= end:
                during.append(s)
        return before + during

    @staticmethod
    def _other_target(a: Snapshot, b: Snapshot) -> bool:
        return (a.frame.target_rev, a.window_id) != (b.frame.target_rev, b.window_id)

    async def _find(self, snap: Snapshot, wanted: Wanted, select: bool, route: str | None = None) -> _Hit | Abstention:
        """`route` is set when re-finding: an identity is only valid where it came from."""
        result = _no(Reason.UNAVAILABLE)
        if route != "ocr" and snap.elements is not None:
            result = _find_ax(snap, wanted, select)
            if not (isinstance(result, Abstention) and result.reason is Reason.MISSING):
                return result
        if route == "ax" or self.ocr is None or snap.region is None:
            return result
        # OCR cannot tell a text field from other text.
        names = {want for want, roles in wanted if not (roles and roles <= TEXT_ROLES)}
        lines = await self.ocr(snap.frame, snap.region)
        if lines is None:
            return result
        hits = []
        for line in lines:
            b = line.box
            box = _visible(snap, b.x0, b.y0, b.x1, b.y1) if normalize(line.text) in names else None
            if box:
                hits.append(_Hit("ocr", "text", line.text[:MAX_TEXT], box, line.confidence))
        if len(hits) != 1:
            return _no(Reason.AMBIGUOUS, len(hits)) if hits else _no(Reason.MISSING)
        return hits[0] if hits[0].confidence >= MIN_OCR else _no(Reason.LOW_CONFIDENCE, 1)

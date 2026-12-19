"""What was on screen when the user said something, for Live with `live_timeline` on.

    history = ScreenHistory(session, clock)      # one per connection, while the setting runs
    head = history.frame_header(seq, ts, now)    # time of a frame the privacy guard admitted
    history.timeline.add_frame(ref, jpeg)
    history.hear(speech)                         # every speech update, for "when I said mark"
    when = history.when("mark", utterance_id)    # (microseconds, error), or Abstention: ask
    history.timeline.shown(*when)                # Evidence, or Abstention: ask
    history.clear()                              # at once: no picture and no word is left

It answers "when" and "which picture". It never says where something is now. Everything
stays in memory and is dropped after the timeline's horizon of a few seconds.
"""
from __future__ import annotations

import re
from collections import OrderedDict

from .alignment import AudioAligner, OffsetMapper, header
from .contracts import (
    Abstention, AudioRef, Clock, ContractError, Header, Loss, Mapped, RawStamp, Reason, Source, SpeechState,
    SpeechUpdate, to_us,
)
from .fast_commands import LEAD, QUOTES, TRAIL, _re, normalize
from .timeline import Timeline

MAX_HEARD = 32
# "... when I said mark", "... that was there at the moment I said mark"
_PAST = _re(r"""(?:^|[\s,]+)(?:(?:that|which)\ (?:was|were)(?:\ (?:there|here|shown|showing|visible|on\ (?:the\ )?screen))?\ )?
                (?:when|at\ the\ (?:time|moment)(?:\ when)?)\ i\ (?:said|was\ saying)\ "?(?P<said>[^.,;:!?"]+)"?""")
_LATELY = _re(r"\s+(?:just\ now|earlier|before|a\ (?:second|moment)\ ago)$")
_BOOKMARK = _re(r"^mark(?:\ (?:this|that|the)\ moment)?$")


def past(text: str) -> tuple[str, str] | None:
    """("mark", "what color was the light?") if the request is about the moment those words were said."""
    heard = " ".join(text.translate(QUOTES).split())
    m = _PAST.search(heard)
    if m is None:
        return None
    said = _LATELY.sub("", TRAIL.sub("", m["said"]))
    return said, f"{heard[:m.start()]} {heard[m.end():]}".strip(" ,")


def is_bookmark(text: str) -> bool:
    """A bare "Mark.": it names a moment for later and asks for nothing now."""
    return _BOOKMARK.match(_plain(text)) is not None


def _plain(text: str) -> str:
    return normalize(TRAIL.sub("", LEAD.sub("", " ".join(text.translate(QUOTES).split()))))


class ScreenHistory:
    """Use it from the session's event loop."""

    def __init__(self, session: str, clock: Clock, *, stamp_at_end: bool = True):
        self.session, self.clock = session, clock
        self.timeline = Timeline(session, clock)
        self._client = OffsetMapper()  # frames and sound carry the same clock, and sound comes often
        self._samples = AudioAligner(session, Source.MIC, stamp_at_end=stamp_at_end)
        self._played = AudioAligner(session, Source.PLAYBACK, stamp_at_end=False)
        self._heard: OrderedDict[str, SpeechUpdate] = OrderedDict()  # newest text of each utterance

    # ----------------------------------------------------------------- timing
    def _place(self, ts: float, received_us: int) -> Mapped | Abstention:
        try:
            stamp = RawStamp(clock="client", us=to_us(ts))
        except ContractError:
            return Abstention(reason=Reason.UNMAPPED_CLOCK)
        self._client.observe(stamp, received_us)
        return self._client.to_session(stamp)

    def frame_header(self, seq: int, ts: float, received_us: int) -> Header:
        return header(self.session, Source.SCREEN, seq, self._place(ts, received_us), received_us)

    def mic(self, seq: int, samples: int, ts: float, received_us: int) -> list[Loss | AudioRef]:
        """Timing of one microphone chunk, after a Loss if audio went missing before it."""
        self.prune()  # sound keeps coming when the screen does not
        return self._samples.place(seq, samples, self._place(ts, received_us), received_us)

    def playback(self, seq: int, samples: int, ts: float, received_us: int) -> list[Loss | AudioRef]:
        """The same for one chunk of app audio."""
        return self._played.place(seq, samples, self._place(ts, received_us), received_us)

    # ----------------------------------------------------------------- speech
    def hear(self, speech: SpeechUpdate) -> None:
        """Remember when words were said, also words that were not for Freefall: they only name a time."""
        if speech.state is SpeechState.CANCELLED or past(speech.text):
            return
        self._heard[speech.utterance_id] = speech
        self.prune()

    def when(self, said: str, asking: str) -> tuple[int, int] | Abstention:
        """When the words were said, and how far off that may be. `asking` is the utterance that asks."""
        self.prune()
        want = normalize(said)
        heard = [(s, _plain(s.text)) for i, s in self._heard.items() if i != asking]
        found = [s for s, text in heard if text == want] or [s for s, text in heard if want and f" {want} " in f" {text} "]
        if len(found) != 1:
            return Abstention(reason=Reason.AMBIGUOUS if found else Reason.MISSING, candidates=len(found))
        head = found[0].header
        start, end = head.span.start_us, head.span.end_us
        # Words may be anywhere in what was heard around them, also in "okay" or "please".
        alone = re.findall(r"\w+", normalize(found[0].text)) == re.findall(r"\w+", want)
        return (start + end) // 2, head.uncertainty_us + (0 if alone else (end - start + 1) // 2)

    # ----------------------------------------------------------------- memory
    def prune(self) -> None:
        self.timeline.prune()
        oldest = self.clock.now_us() - self.timeline.horizon_us
        for i in [i for i, s in self._heard.items() if s.header.span.end_us < oldest]:
            del self._heard[i]
        while len(self._heard) > MAX_HEARD:
            self._heard.popitem(last=False)

    def clear(self) -> None:
        """Synchronous: the pictures and words are gone on return. The clock mapping holds neither and stays."""
        self.timeline.clear()
        self._heard.clear()

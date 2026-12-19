"""Deterministic grammar for short spoken commands: scroll, mark and select.

    parser = FastCommandParser()
    parser.parse(speech)  # Intent(SCROLL | MARK | SELECT | PLAN), or Abstention

No model runs here. A request becomes SCROLL, MARK or SELECT only when the whole
sentence fits the grammar. Anything else (several steps, conditions, "that one",
key presses, questions, a bare "no") becomes PLAN with the user's words unchanged,
for the configured planner. A purely negative command ("don't click Save") abstains.
Stop words also abstain: the interruption path acts on those, never a planner.

Parse again when speech is final, even if a stable prefix was parsed before. The
intent ID depends on the parsed request, so a target prepared early is accepted
by `check_dispatch` only if the final sentence asks for the same thing.

A polite ending stays in `Intent.target`, because "No thanks" is also a label. Only
the screen can tell, so the resolver tries each of `readings(target)`, longest first.

Scroll amounts are lines (see `contracts.Intent`). The `scroll X Y DX DY` command
takes screenshot pixels: multiply by `act.events.SCROLL_PX_PER_LINE`.
"""
from __future__ import annotations

import re
import secrets
import unicodedata
from hashlib import blake2b

from .contracts import Abstention, Intent, IntentKind, Reason, Span, SpeechState, SpeechUpdate

LINES, FEW_LINES, MANY_LINES = 10, 3, 25
NUMBERS = {w: n for n, w in enumerate("one two three four five six seven eight nine ten".split(), 1)} | {"twenty": 20}
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def _re(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I | re.X)


LEAD = _re(r"""^(?:(?:hey|ok|okay|um|uh|please|just|no|wait|actually|free\s?fall)\b[\s,.!]*
               |(?:can|could|would|will)\ you\b\s*)+""")
FILLER = _re(r"^(?:(?:hey|um|uh|free\s?fall)\b|\W)*$")
# "now" is not here: "Buy now" and "Update now" are labels.
POLITE = r"[\s,]+(?:please|thanks|thank\ you|for\ me)"
LAST_POLITE = _re(rf"{POLITE}$")
TRAIL = _re(rf"(?:{POLITE}|[\s.,;:!?…]+)+$")
STOP = _re(r"""^(?:stop|halt|abort|cancel|wait|hold\ on|never\ ?mind)
               (?:\ (?:it|that|this|now|everything|scrolling|clicking|moving))*$""")
NEGATIVE = _re(r"^(?:don't|dont|do\ not|never|not)\b")
# A negated command with the first word of its object, which may look like a verb ("Open File").
NEGATED = _re(r"""\b(?:don't|dont|do\ not|never|not)\ (?:scroll\b
                  |(?:click|tap|press|push|hit|select|choose|pick|mark|highlight|circle)(?:\ (?:on|in|into|the))*\ \S+|\w+)""")
COMMAND = _re(r"""\b(?:scroll|click|tap|press|push|hit|select|choose|pick|mark|highlight|circle|point
                  |open|close|type|show|find|play|go)\ \S""")
NEW_CLAUSE = _re(r"[.,;:!?]\s|\b(?:then|but|instead|just)\b")
# More than one step, a condition, a repetition or an exception.
COMPLEX = _re(r"""[.,;:!?]\s|\b(?:and|then|or|but|if|unless|when|whenever|while|until|once|after|before|instead
                  |except|not|never|without|don't|dont|all|every|each|both|everything|twice|times|as)\b""")
LABEL_NEGATION = _re(r"^(?:the\ )?(?:don't|dont|do\ not)\b")  # "Don't Save" is a button

SCROLL = _re(r"""^scroll\ (?:back\ )?(?P<way>up|down|left|right)
    (?:\ (?:by\ )?(?:(?P<few>a\ (?:little|tiny)(?:\ bit)?|a\ bit|slightly)|(?P<many>a\ lot)|(?:some\ )?more
                    |(?P<n>\d{1,3}|[a-z]+)\ lines?))?
    (?:\ (?:(?:in|on)\ )?(?:the|this)\ (?:page|screen|window)|\ (?:in|on)\ (?:the\ )?(?P<target>.+))?$""")
MARK = _re(r"^(?:mark|highlight|circle|point\ (?:at|to|out))\ (?:the\ )?(?P<target>.+)$")
SELECT = _re(r"^(?P<verb>click|tap|press|push|hit|select|choose|pick)(?:\ (?:on|in|into))?\ (?:the\ )?(?P<target>.+)$")
KEYS = _re(r"""^(?:enter|return|escape|esc|tab|space|space\ ?bar|delete|backspace|command|cmd|control|ctrl|option|alt
               |shift|up|down|left|right|home|end|page|arrow|f\d{1,2}|\S)\b""")
POINTING = _re(r"^(?:it|this|that|these|those|them|here|there|on|in|into|now|(?:this|that)\ .*)$")


def normalize(text: str) -> str:
    """Comparison form of a spoken or visible label.

    Ignores case, apostrophes, joining punctuation and what surrounds a word.
    Keeps signs such as + and -, which can be the only difference between labels.
    """
    s = unicodedata.normalize("NFKC", text).translate(QUOTES).casefold().replace("'", "")
    s = re.sub(r"(?<=\w)[-/_.](?=\w)", " ", s)
    return " ".join(w for w in (w.strip('.,:;!?"()[]') for w in s.split()) if w)


def readings(target: str) -> list[str]:
    """What `target` may name, longest first: "Save thanks please", "Save thanks", "Save".

    "No thanks" is never read as "No": there the thanks is part of the refusal.
    """
    out = [target]
    while (shorter := LAST_POLITE.sub("", out[-1])) != out[-1]:
        if shorter.lower() == "no" and "thank" in out[-1][len(shorter):].lower():
            break
        out.append(shorter)
    return out


def request(text: str) -> tuple[IntentKind, str, int, int] | None:
    """(kind, target, dx, dy) if the whole sentence is one simple command."""
    heard = " ".join(text.translate(QUOTES).split())
    return _simple(TRAIL.sub("", LEAD.sub("", heard)))


def _simple(said: str) -> tuple[IntentKind, str, int, int] | None:
    if m := SCROLL.match(said):
        if COMPLEX.search(said):
            return None
        lines = FEW_LINES if m["few"] else MANY_LINES if m["many"] else LINES
        if m["n"]:
            lines = int(m["n"]) if m["n"].isdecimal() else NUMBERS.get(m["n"].lower(), 0)
        target = m["target"] or ""
        if not 1 <= lines <= 100 or POINTING.match(target) or len(target) > 400:
            return None
        lines = -lines if m["way"].lower() in ("up", "left") else lines
        across = m["way"].lower() in ("left", "right")
        return IntentKind.SCROLL, target, lines if across else 0, 0 if across else lines
    mark = MARK.match(said)
    m = mark or SELECT.match(said)
    if m is None:
        return None
    target = m["target"]
    if (COMPLEX.search(LABEL_NEGATION.sub("", target)) or POINTING.match(target) or len(target) > 400
            or not mark and m["verb"].lower() in ("press", "hit", "tap", "push") and KEYS.match(target)):
        return None
    return (IntentKind.MARK if mark else IntentKind.SELECT), target, 0, 0


class FastCommandParser:
    """`contracts.IntentParser`. Holds no speech."""

    def __init__(self) -> None:
        # IDs reach telemetry. The key keeps anyone from testing guessed labels against them.
        self._key = secrets.token_bytes(16)

    def parse(self, speech: SpeechUpdate) -> Intent | Abstention:
        if speech.state not in (SpeechState.STABLE, SpeechState.FINAL):
            return Abstention(reason=Reason.NOT_FINAL)
        final = speech.state is SpeechState.FINAL
        if final and not speech.directed:
            return Abstention(reason=Reason.NOT_DIRECTED)
        if final and not speech.complete:
            return Abstention(reason=Reason.INCOMPLETE)

        heard = " ".join(speech.text.translate(QUOTES).split())
        said = TRAIL.sub("", LEAD.sub("", heard))
        if STOP.match(TRAIL.sub("", heard)) or STOP.match(said):
            return Abstention(reason=Reason.STOP)
        if FILLER.match(heard):
            return Abstention(reason=Reason.INCOMPLETE)
        if NEGATIVE.match(said) and not NEW_CLAUSE.search(said) and not COMMAND.search(NEGATED.sub("", said)):
            return Abstention(reason=Reason.UNSUPPORTED)  # nothing to do, and nothing a planner may act on
        simple = _simple(said)
        if simple is None:
            # A planner acts, so it never starts from a prefix.
            return self._intent(speech, IntentKind.PLAN, text=speech.text) if final else Abstention(reason=Reason.NOT_FINAL)
        kind, target, dx, dy = simple
        if target:
            ending = TRAIL.search(heard)
            target = " ".join([target, *re.findall(r"\w+", ending[0] if ending else "")])[:400]
        return self._intent(speech, kind, target=target, dx=dx, dy=dy)

    def _intent(self, speech: SpeechUpdate, kind: IntentKind, *, text="", target="", dx=0, dy=0) -> Intent:
        what = repr((speech.header.session, speech.utterance_id, speech.generation, kind.value, text, target, dx, dy))
        token = blake2b(what.encode("utf-8", "surrogatepass"), key=self._key, digest_size=8).hexdigest()
        return Intent(id=f"intent:{token}", utterance_id=speech.utterance_id, generation=speech.generation, kind=kind,
                      text=text, target=target, dx=dx, dy=dy, refers_to=_when(speech, target) if target else None)


def _when(speech: SpeechUpdate, target: str) -> Span:
    """When the target was named: its words if they are timed, else the whole utterance."""
    span, want = speech.header.span, normalize(target)
    count = len(target.split())
    for i in range(len(speech.words) - count, -1, -1):  # the last mention counts
        run = speech.words[i:i + count]
        if normalize(" ".join(w.text for w in run)) == want:
            span = Span(start_us=run[0].span.start_us, end_us=run[-1].span.end_us)
            break
    error = speech.header.uncertainty_us
    return Span(start_us=max(0, span.start_us - error), end_us=span.end_us + error)

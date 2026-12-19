"""Local grammar for short spoken commands. Text only: no model, no input."""
from dataclasses import replace

import pytest

from freefall.live import contracts as c
from freefall.live.fast_commands import FastCommandParser, normalize, readings
from live_fixtures import load

K = c.IntentKind
ERROR = 5_000


def say(text, *, state=c.SpeechState.FINAL, directed=True, complete=None, generation=0, utterance="utt:1", words=()):
    final = state is c.SpeechState.FINAL
    return c.SpeechUpdate(
        header=c.Header(session="s", source=c.Source.SPEECH, seq=1, span=c.Span(start_us=1_000_000, end_us=2_000_000),
                        uncertainty_us=ERROR, basis=c.Basis.SYNTHETIC, received_us=2_100_000),
        utterance_id=utterance, generation=generation, state=state, text=text, words=words,
        directed=directed, complete=final if complete is None else complete)


def parse(text, **kw):
    return FastCommandParser().parse(say(text, **kw))


@pytest.mark.parametrize("text,dx,dy,target", [
    ("scroll down", 0, 10, ""), ("Scroll up.", 0, -10, ""), ("Hey Freefall, scroll down a little, please", 0, 3, ""),
    ("could you scroll down a lot?", 0, 25, ""), ("scroll left 4 lines", -4, 0, ""), ("scroll right by two lines", 2, 0, ""),
    ("scroll down the page", 0, 10, ""), ("scroll back up", 0, -10, ""), ("scroll down some more", 0, 10, ""),
    ("scroll down 5 lines in the Sidebar", 0, 5, "Sidebar"),
])
def test_scroll(text, dx, dy, target):
    i = parse(text)
    assert (i.kind, i.dx, i.dy, i.target) == (K.SCROLL, dx, dy, target)
    assert (i.refers_to is None) == (not target)


@pytest.mark.parametrize("text,kind,target", [
    ("mark Save", K.MARK, "Save"), ("highlight the search field", K.MARK, "search field"),
    ("point to Export", K.MARK, "Export"), ("circle the Save button.", K.MARK, "Save button"),
    ("click Save", K.SELECT, "Save"), ("Click on the Save button, please.", K.SELECT, "Save button please"),
    ("okay, can you press Play for me", K.SELECT, "Play for me"), ("click No, thanks", K.SELECT, "No thanks"),
    ("no, click Cancel", K.SELECT, "Cancel"),
    ("click Buy now", K.SELECT, "Buy now"),  # "now" belongs to the label
    ("click Don’t Save", K.SELECT, "Don't Save"), ("click Do Not Disturb", K.SELECT, "Do Not Disturb"),
])
def test_one_target(text, kind, target):
    i = parse(text)
    assert (i.kind, i.target, i.text) == (kind, target, "")


@pytest.mark.parametrize("text", [
    "click Save and scroll down", "Click Save. Then close the window.", "scroll down then click Next",
    "click Save when it finishes", "click Save if the total is right", "scroll down until you see Pricing",
    "click Save, wait, click Cancel", "mark Save not Cancel", "click every Delete button", "click Next twice",
    "click that", "click this one", "mark it", "click", "click on", "press enter", "press command s", "hit escape", "press S",
    "mark the email as read", "scroll to the bottom", "scroll down 500 lines", "scroll down zero lines", "scroll down 300 pixels",
    "double click Save", "right click Save", "open Safari", "what does Save do?", "how do I click Save",
    "don't scroll, click Save instead", "he said click Save",
    "don't click Save click Cancel", "not that click Cancel", "don't scroll click Save", "don't click Save open Safari",
    "no", "No.", "OK", "Okay", "actually", "please", "yes", "no thanks", "um, okay",
])
def test_everything_else_keeps_its_exact_words_for_the_planner(text):
    i = parse(text)
    assert (i.kind, i.text, i.target, i.dx, i.dy) == (K.PLAN, text, "", 0, 0)


@pytest.mark.parametrize("text", [
    "don't click Save", "Do not scroll down.", "never mark Save", "please don't click Save",
    "no, don’t click Save", "dont click save", "don't click Open File", "don't open Safari",
    "don't click the Select All button", "can you not click Save", "don't scroll and don't click",
])
def test_a_negative_command_reaches_neither_the_fast_path_nor_the_planner(text):
    assert parse(text) == c.Abstention(reason=c.Reason.UNSUPPORTED)


@pytest.mark.parametrize("text", ["stop", "Stop!", "stop it", "stop scrolling", "cancel that", "wait", "never mind",
                                  "Freefall, stop", "hold on", "please stop now"])
def test_stop_words_are_left_to_the_interruption_path(text):
    assert parse(text) == c.Abstention(reason=c.Reason.STOP)


def test_only_final_directed_complete_speech_becomes_a_command():
    for state in (c.SpeechState.PROVISIONAL, c.SpeechState.CANCELLED):
        text = "" if state is c.SpeechState.CANCELLED else "click Save"
        assert parse(text, state=state, directed=False).reason is c.Reason.NOT_FINAL
    assert parse("click Save", directed=False).reason is c.Reason.NOT_DIRECTED
    assert parse("click Save", complete=False).reason is c.Reason.INCOMPLETE
    for text in ("um", "Hey Freefall.", "...", ""):
        assert parse(text).reason is c.Reason.INCOMPLETE
    assert parse("no", state=c.SpeechState.STABLE).reason is c.Reason.NOT_FINAL


def test_a_prefix_prepares_but_cannot_stand_in_for_a_different_final():
    p = FastCommandParser()
    early = p.parse(say("mark the red", state=c.SpeechState.STABLE, directed=False))
    assert early.kind is K.MARK and early.target == "red"
    assert p.parse(say("mark the red peak")).id != early.id
    assert p.parse(say("Mark the red.")).id == early.id  # same request: preparation is reusable
    assert p.parse(say("mark the red", generation=1)).id != early.id
    assert p.parse(say("mark the red", utterance="utt:2")).id != early.id
    assert FastCommandParser().parse(say("mark the red")).id != early.id  # labels cannot be guessed from IDs
    # A planner acts, so it never starts from a prefix.
    assert p.parse(say("click Save and", state=c.SpeechState.STABLE)).reason is c.Reason.NOT_FINAL


def test_refers_to_is_when_the_target_was_named():
    def word(text, a, b):
        return c.Word(text=text, span=c.Span(start_us=a, end_us=b))

    words = (word("click", 1_000_000, 1_200_000), word("the", 1_200_000, 1_300_000), word("Save", 1_300_000, 1_500_000),
             word("button", 1_500_000, 1_900_000))
    i = parse("click the Save button", words=words)
    assert i.refers_to == c.Span(start_us=1_300_000 - ERROR, end_us=1_900_000 + ERROR)
    assert parse("click Save").refers_to == c.Span(start_us=1_000_000 - ERROR, end_us=2_000_000 + ERROR)


def test_shared_fixture_correction():
    events = [e for e in load() if isinstance(e, c.SpeechUpdate)]
    i = FastCommandParser().parse(events[-1])  # "no mark the blue button"
    want = next(e for e in load() if isinstance(e, c.Intent))
    assert i == replace(want, id=i.id, refers_to=i.refers_to)


def test_readings_keep_the_longest_label_first():
    assert readings("No thanks please") == ["No thanks please", "No thanks"]
    assert readings("No thank you") == ["No thank you"] and readings("No please") == ["No please", "No"]
    assert readings("Save thanks") == ["Save thanks", "Save"]
    assert readings("Save") == ["Save"] and readings("Thanks") == ["Thanks"]


def test_normalize_ignores_style_but_not_signs():
    assert normalize("  Don’t SAVE… ") == normalize("dont save")
    assert normalize("Sign-In") == normalize("sign in") and normalize("Name:") == "name"
    assert len({normalize(s) for s in ("C", "C++", "Volume +", "Volume -")}) == 4

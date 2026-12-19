"""Fast commands through the real session, agent, backend and speech stream (checkpoint I1).

The app is a stand-in that speaks the wire protocol. Speech is a tone, and the
recognizer returns the scripted words. No model, microphone, screen or input.
"""
import asyncio
import json
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from freefall.config import Config
from freefall.decide.base import Answer
from freefall.live import contracts as c
from freefall.live.base import LiveEvent
from freefall.live.local import LocalLiveBackend, corrects
from freefall.live.trace import read_trace
from freefall.server.session import HEADER, Session
from live_fixtures import run_idle
from test_live import silence, tone

APP_CAPS = ["ax.query", "live", "live.bindFrame", "live.settings.v1", "live.dispatchFence.v1"]
SAVE = dict(role="AXButton", title="Save", x=100, y=100, w=80, h=20)
DELETE = [dict(role="AXButton", title="Delete", x=x, y=200, w=80, h=20) for x in (100, 400)]


def button_at(x, title="Save"):
    return dict(SAVE, title=title, x=x)


class App:
    """The client side of one connection, and the planner and recognizer behind the brain."""

    remote_address = ("127.0.0.1", 5000)
    is_local = True  # the recognizer, so it also decodes while the user speaks

    def __init__(self, tmp_path, *, mode="background", caps=APP_CAPS, elements=(SAVE, *DELETE), filtered=0.95, **cfg):
        self.sent, self.elements, self.reply = [], list(elements), lambda cmd: {"ok": True}
        self.approve, self.reacts, self.seq, self.mic_seq, self.said = True, True, 0, 0, ""
        self.asked, self.answers, self.gate = [], [], None
        self.mode, self.caps, self.p = mode, caps, filtered
        self.cfg = Config(provider="custom:qwen4", decider="local", grounder="", runs_dir=str(tmp_path),
                          log_sessions=True, **cfg)
        self.s = Session(self.cfg, self)

    # -- what the brain calls
    async def send(self, msg):
        m = json.loads(msg)
        self.sent.append((m["type"], m["data"]))
        asyncio.get_running_loop().create_task(self.answer(m["type"], m["data"]))

    async def answer(self, kind, d):
        if kind == "computer.commands":
            for cmd in d["cmds"]:
                if (r := self.reply(cmd)) is not None:
                    await self.result(cmd, r)
        elif kind == "ax.query":
            await self.tell("ax.result", query_id=d["query_id"], elements=self.elements, frame=[640, 400],
                            windows=[[0, 0, 640, 400]])
        elif kind == "live.bindFrame":
            await self.tell("live.focusResult", query_id=d["query_id"], status="ready")
        elif kind == "confirm.request" and self.approve is not None:
            await self.tell("confirm.reply", confirm_id=d["confirm_id"], approved=self.approve)

    async def result(self, cmd, r):
        await self.tell("computer.command.results", results=[dict(cmd_id=cmd["cmd_id"], at=0.0, **r)])
        if r["ok"] and self.reacts:
            self.frame("white")

    async def transcribe(self, pcm, rate):
        return self.said

    async def decide(self, questions, text="", images=None):
        return [Answer(q.name, q.kind, probability=self.p) for q in questions]

    async def chat(self, messages, tools):
        self.asked.append(messages)
        if self.gate:
            await self.gate.wait()
        return {"choices": [{"message": self.answers.pop(0) if self.answers else {"content": "Planned."}}]}

    # -- what the app does
    async def tell(self, kind, **d):
        await self.s.receive(json.dumps({"type": kind, "data": d}))

    def frame(self, color="black", size=(640, 400)):
        self.seq += 1
        b = BytesIO()
        Image.new("RGB", size, color).save(b, "JPEG")
        self.s.media(HEADER.pack(1, time.monotonic(), self.seq) + b.getvalue())

    async def start(self, monkeypatch, fast=True):
        self.backend = LocalLiveBackend("custom:qwen4", self.cfg, chat=self.chat, stt=self)
        if self.p is not None:
            self.backend.speech_filter = self
        monkeypatch.setattr("freefall.live.make_backend", lambda *a, **k: self.backend)
        await self.s.create(dict(displays=[dict(id=1)], modes=[self.mode], mode=self.mode, drive_consent=True,
                                 capabilities=self.caps))
        if fast is not None:
            await self.tell("live.settings", rev=1, settings={"live_fast_commands": fast})
        self.frame()
        self.screen = asyncio.create_task(self.heartbeat())
        await self.tell("live.start")
        return self

    async def heartbeat(self):
        while True:
            await asyncio.sleep(0.2)
            self.frame()

    def hear(self, pcm):
        for i in range(0, len(pcm), 1920):
            self.mic_seq += 1
            self.s.media(HEADER.pack(2, time.monotonic(), self.mic_seq) + pcm[i : i + 1920])

    async def say(self, text, wait=True):
        self.said = text
        for pcm in (tone(0.4), tone(0.4), silence(1.0)):
            self.hear(pcm)
            await asyncio.sleep(0.05)  # the start of speech is known before its end, as in life
        if wait:
            await self.idle()

    async def idle(self):
        agent = self.s.live
        for _ in range(400):
            await asyncio.sleep(0.01)
            if not (agent.tasks or self.backend.working() or self.backend.stream and self.backend.stream._live):
                await asyncio.sleep(0.03)
                if not (agent.tasks or self.backend.working()):
                    return
        raise AssertionError("Live did not settle")

    async def until(self, test):
        for _ in range(300):
            if test():
                return
            await asyncio.sleep(0.01)
        raise AssertionError("it did not happen")

    def commands(self):
        return [cmd for kind, d in self.sent if kind == "computer.commands" for cmd in d["cmds"]]

    def lines(self):
        return [cmd["line"] for cmd in self.commands()]

    def notices(self):
        return [d["text"] for kind, d in self.sent if kind == "live.transcript" and d["role"] == "agent"]

    def of(self, kind):
        return [d for k, d in self.sent if k == kind]

    async def end(self):
        self.screen.cancel()
        await self.s.close()

    def trace(self):
        path, = Path(self.cfg.runs_dir).glob("live-trace/*.jsonl")
        return path.read_text()


def call(name="act", **args):
    return {"tool_calls": [{"id": f"call-{name}", "function": {"name": name, "arguments": json.dumps(args)}}]}


@pytest.fixture
def live(tmp_path, monkeypatch):
    """live(scenario, **app options): run one scenario against a started app."""
    def run(scenario, fast=True, **options):
        async def main():
            app = await App(tmp_path, **options).start(monkeypatch, fast)
            try:
                await scenario(app)
            finally:
                await app.end()
            return app
        return run_idle(monkeypatch, main())
    return run


# ------------------------------------------------------------------ fast path
@pytest.mark.parametrize("mode", ["dry-run", "background", "drive"])
def test_simple_commands_run_without_the_planner_in_every_mode(live, mode):
    async def scenario(app):
        await app.say("click the Save button")
        await app.say("scroll down")

    app = live(scenario, mode=mode)
    assert app.lines() == ["click 140 110", "scroll 320 200 0 400"]
    assert not app.asked  # no planner call
    first, second = app.commands()
    assert first["mode"] == second["mode"] == mode
    assert first["live_generation"] < second["live_generation"]
    assert bool(app.of("live.bindFrame")) == (mode == "drive")
    # The app knew each generation before its first command.
    told = [i for i, (k, d) in enumerate(app.sent) if k == "live.dispatch" and d["generation"] == second["live_generation"]]
    assert told[0] < [i for i, (k, d) in enumerate(app.sent) if k == "computer.commands"][1]


def test_the_trace_follows_one_command_and_holds_no_private_text(live):
    app = live(lambda app: app.say("click the Save button"))
    text = app.trace()
    records = list(read_trace(text.splitlines()))
    kinds = [r.kind.value for r in records]
    order = ["speech_start", "partial", "speech_end", "intent", "bind", "dispatch", "ack", "verify"]
    assert [k for k in dict.fromkeys(kinds) if k in order] == order
    dispatch = next(r for r in records if r.kind == "dispatch")
    ack = next(r for r in records if r.kind == "ack")
    assert dispatch.action_id == ack.action_id and dispatch.target_id and dispatch.generation == ack.generation
    assert "save" not in text.lower() and "button" not in text.lower()


def test_marks_are_drawn_and_never_send_input(live):
    app = live(lambda app: app.say("highlight Save"))
    ink, = app.of("ink.draw")
    assert ink["params"] == dict(x=100.0, y=100.0, w=80.0, h=20.0) and not app.commands()


def test_two_matches_ask_and_no_match_goes_to_the_planner(live):
    async def scenario(app):
        await app.say("click Delete")
        assert "2 matches" in app.notices()[-1] and not app.asked
        await app.say("click Export")

    app = live(scenario)
    assert len(app.asked) == 1 and not app.commands()


def test_borderline_speech_and_requests_that_do_not_fit_go_to_the_planner(live):
    async def scenario(app):
        await app.say("open my calendar and find the next meeting")
        app.backend.cues_enabled = True  # the router reviews what the filter is not sure about
        app.p = 0.6
        app.backend._route = lambda *a: routed.append(a[0]) or asyncio.sleep(0)
        await app.say("click Save")

    routed = []
    app = live(scenario)
    assert len(app.asked) == 1 and routed == ["click Save"] and not app.commands()


def test_a_command_that_changes_nothing_says_so_and_is_not_repeated(live):
    async def scenario(app):
        app.reacts = False
        app.screen.cancel()
        app.frame()
        await app.say("scroll down")

    app = live(scenario)
    assert len(app.commands()) == 1 and "did not change" in app.notices()[-1]


# ------------------------------------------------- interruption and the last check
def test_a_spoken_stop_during_confirmation_beats_a_late_yes(live):
    async def scenario(app):
        app.approve = None
        app.elements = [button_at(100, "Delete")]
        await app.say("click Delete", wait=False)
        await app.until(lambda: app.of("confirm.request"))
        ask, = app.of("confirm.request")
        await app.say("stop", wait=False)
        await app.until(lambda: ("computer.label.updated", {"label": "Paused"}) in app.sent)
        await app.tell("confirm.reply", confirm_id=ask["confirm_id"], approved=True)
        await app.idle()

    app = live(risky(scenario))
    assert not app.commands() and not app.asked


def risky(scenario):
    """Every click needs the user's yes."""
    async def run(app):
        from freefall.safety.gate import SafetyGate, Verdict

        async def assess(self, cmd, frame=None, context=""):
            return Verdict("confirm", "test")
        old, SafetyGate.assess = SafetyGate.assess, assess
        try:
            await scenario(app)
        finally:
            SafetyGate.assess = old
    return run


def test_a_target_that_moves_during_confirmation_is_not_clicked_at_its_old_place(live):
    async def scenario(app):
        app.approve = None
        await app.say("click Save", wait=False)
        await app.until(lambda: app.of("confirm.request"))
        app.elements = [button_at(300)]
        app.frame("gray")
        app.approve = True  # for the second attempt
        await app.tell("confirm.reply", confirm_id=app.of("confirm.request")[0]["confirm_id"], approved=True)
        await app.idle()

    app = live(risky(scenario))
    assert app.lines() == ["click 340 110"]  # asked again for the new place, and only that was sent
    assert len(app.of("confirm.request")) == 2


def test_input_waits_while_the_user_may_be_interrupting_and_resumes_after_noise(live):
    async def scenario(app):
        app.approve = None
        await app.say("click Save", wait=False)
        await app.until(lambda: app.of("confirm.request"))
        app.said = "[noise]"
        app.hear(tone(0.3))
        await app.until(lambda: app.backend.stream.paused)
        app.approve = True
        await app.tell("confirm.reply", confirm_id=app.of("confirm.request")[0]["confirm_id"], approved=True)
        await asyncio.sleep(0.3)
        assert app.backend.stream.paused and not app.commands()
        assert app.of("live.dispatch")[-1]["paused"] is True
        app.hear(silence(1.0))
        await app.idle()

    app = live(risky(scenario))
    assert app.lines() == ["click 140 110"] and app.of("live.dispatch")[-1]["paused"] is False


def test_speech_that_starts_during_the_last_window_check_still_holds_input_back(live):
    async def scenario(app):
        answer, interrupted = app.answer, []

        async def slow_bind(kind, d):
            if kind == "live.bindFrame" and not interrupted:
                interrupted.append(len(app.commands()))
                app.said = "[noise]"
                app.hear(tone(0.3))
                await app.until(lambda: app.backend.stream.paused)
                await answer(kind, d)
                await asyncio.sleep(0.2)
                interrupted.append(len(app.commands()))
                app.hear(silence(1.0))
            else:
                await answer(kind, d)
        app.answer = slow_bind
        await app.say("click Save")
        assert interrupted == [0, 0]

    app = live(scenario, mode="drive")
    assert app.lines() == ["click 140 110"] and len(app.of("live.bindFrame")) == 2


def test_input_is_refused_when_the_screen_stopped_arriving(live):
    async def scenario(app):
        app.approve = None
        await app.say("click Save", wait=False)
        await app.until(lambda: app.of("confirm.request"))
        app.screen.cancel()
        await asyncio.sleep(1.8)  # longer than a frame may be old
        app.approve = True
        await app.tell("confirm.reply", confirm_id=app.of("confirm.request")[0]["confirm_id"], approved=True)
        await app.idle()

    app = live(risky(scenario))
    assert not app.commands() and "Nothing was sent" in app.notices()[-1]


@pytest.mark.parametrize("scope", ["user-input", "escape"])
def test_takeover_kills_a_delayed_planner_reply(live, scope):
    async def scenario(app):
        app.gate, app.answers = asyncio.Event(), [call(lines=['click @"Save"'])]
        await app.say("save this and close the window", wait=False)
        await app.until(lambda: app.asked)
        generation = app.backend.stream.generation
        agent = app.s.live
        await app.tell("computer.input.nack", scope=scope, cmd_ids=[], released=[])
        app.gate.set()
        if scope == "user-input":
            # The reply had already been queued as a tool call when the user took over.
            app.backend.q.put_nowait(LiveEvent("tool_call", call_id="late", name="act",
                                               args={"lines": ['click @"Save"']}, generation=generation))
            await asyncio.sleep(0.2)
            assert app.backend.stream.generation > generation
        else:
            assert app.s.live is None and not agent.fast

    app = live(scenario)
    assert not app.commands()
    reasons = [r.reason for r in read_trace(app.trace().splitlines()) if r.kind == "cancel"]
    assert ("takeover" if scope == "user-input" else "stop") in reasons
    assert ("stale_generation" in reasons) == (scope == "user-input")


def test_a_correction_replaces_the_planner_turn_and_tells_it_what_is_unknown(live):
    async def scenario(app):
        app.reply = lambda cmd: None  # posted, but the app has not answered yet
        app.answers = [call(lines=['click @"Save"']), {"content": "Looked first."}]
        await app.say("save this and close the window", wait=False)
        await app.until(app.commands)
        sent, = app.commands()
        await app.say("open my calendar and find the next meeting", wait=False)
        await app.until(lambda: len(app.asked) == 2)
        await app.idle()
        answer = next(m for m in app.asked[1] if m["role"] == "tool")
        assert "may already have happened" in answer["content"]
        assert app.s.unsettled == {sent["cmd_id"]: sent["line"]}
        await app.tell("computer.command.results", results=[dict(cmd_id=sent["cmd_id"], ok=True, at=0.0)])
        assert not app.s.unsettled

    app = live(scenario, mode="background")
    assert len(app.commands()) == 1


@pytest.mark.parametrize("reports", [True, False])
def test_an_interrupted_action_is_settled_before_the_next_one(live, reports):
    async def scenario(app):
        app.reply = lambda cmd: None
        await app.say("click Save", wait=False)
        await app.until(app.commands)
        first, = app.commands()
        app.reply = lambda cmd: {"ok": True}
        await app.say("scroll down", wait=False)
        await app.until(lambda: len(app.of("live.dispatch")) > 2)
        if reports:  # what ClientSession.settle sends for a command that was cut off
            await app.tell("computer.command.results", results=[dict(cmd_id=first["cmd_id"], ok=False, error="superseded", at=0.0)])
        await app.idle()
        if not reports:
            assert len(app.commands()) == 1 and "can't tell" in app.notices()[-1]
            await app.say("scroll down")  # the user looked and asked again

    app = live(scenario)
    assert app.lines() == ["click 140 110", "scroll 320 200 0 400"]


def test_the_apps_own_refusal_is_retried_only_when_nothing_was_sent(live):
    refusals = [{"ok": False, "error": "paused"}]

    async def scenario(app):
        app.reply = lambda cmd: refusals.pop() if refusals else {"ok": True}
        await app.say("click Save")
        app.reply = lambda cmd: {"ok": False, "error": "focus_changed"}
        await app.say("click Save")

    app = live(scenario)
    assert len(app.commands()) == 3 and "did not work" in app.notices()[-1]


def test_dead_speech_recognition_stops_work_and_says_why(live):
    async def scenario(app):
        async def fail(pcm, rate):
            raise ConnectionError
        app.transcribe = fail
        await app.say("click Save", wait=False)
        await app.until(app.notices)

    app = live(scenario)
    assert "speech-to-text" in app.notices()[0] and not app.commands()


def test_lost_microphone_audio_is_a_gap_and_not_a_command(live):
    async def scenario(app):
        app.said = "delete it"
        app.hear(tone(0.5))
        await asyncio.sleep(0.05)
        app.s.live.mic_samples += 24_000  # a full queue drops chunks after counting them
        app.hear(tone(0.3) + silence(1.0))
        await app.idle()

    app = live(scenario)
    assert not app.commands() and not app.asked
    assert "discontinuity" in app.trace()


async def delegate(app):
    """Let the planner hand over a task that then runs until somebody ends it."""
    async def plan(brain, task):
        await asyncio.sleep(60)
    app.s.plan = plan
    app.answers = [call("task", op="delegate", text="sort the files"), {"content": "Started."}]
    await app.say("sort my files and then tell me about it")
    assert not app.s.job.done()


@pytest.mark.parametrize("how", ["takeover", "spoken stop"])
def test_a_stop_during_a_delegated_task_does_not_wake_the_planner(live, how):
    async def scenario(app):
        await delegate(app)
        app.answers, before = [call(lines=["click 140 110"])], len(app.asked)
        if how == "takeover":
            await app.tell("computer.input.nack", scope="user-input", cmd_ids=[], released=[])
        else:
            await app.say("stop", wait=False)
        await app.until(app.s.job.done)
        await asyncio.sleep(0.3)
        assert len(app.asked) == before and not app.s.live.watchers

    assert not live(scenario).commands()


@pytest.mark.parametrize("first", [True, False])
def test_a_settings_switch_leaves_a_delegated_task_and_its_note_alone(live, first):
    async def scenario(app):
        done = asyncio.Event()

        async def plan(brain, task):
            await done.wait()
        app.s.plan = plan
        app.answers = [call("task", op="delegate", text="sort the files"), {"content": "Started."}]
        await app.say("sort my files and then tell me about it", wait=False)
        await app.until(lambda: len(app.asked) == 2)
        for rev, on in ((2, not first), (3, first)):
            await app.tell("live.settings", rev=rev, settings={"live_fast_commands": on})
            await asyncio.sleep(0.05)
            assert app.s.live.fast is on and not app.s.job.done()
        done.set()
        await app.until(lambda: len(app.asked) == 3)  # the planner hears that the task ended
        assert "Delegated task" in json.dumps(app.asked[2])

    live(scenario, fast=first)


def test_switching_off_releases_a_delegated_command_that_waits_for_silence(live):
    async def scenario(app):
        await delegate(app)
        app.said = "[noise]"
        app.hear(tone(0.3))
        await app.until(lambda: app.backend.stream.paused)
        waiting = asyncio.create_task(app.s.brain().raw(["click 140 110"]))
        await app.until(lambda: app.of("computer.safety.started"))
        await asyncio.sleep(0.2)
        assert app.backend.stream.paused and not waiting.done() and not app.commands()
        await app.tell("live.settings", rev=2, settings={"live_fast_commands": False})
        assert await waiting == ["click 140 110 (ok)"] and not app.s.job.done()

    command, = live(scenario).commands()
    assert "live_generation" not in command  # as with the feature off


def test_a_failed_command_stops_the_run_of_a_delegated_task(live):
    """Why a delegated command waits longer for silence than a spoken one."""
    async def scenario(app):
        app.reply = lambda cmd: {"ok": False, "error": "paused"}
        brain = app.s.brain()
        await brain.raw(["click 140 110"])
        assert brain.killswitch.stopped

    live(scenario)


def test_a_command_during_a_delegated_task_says_why_it_was_not_done(live):
    async def scenario(app):
        await delegate(app)
        await app.say("click Save")
        assert not app.s.job.done()  # a correction does not end the task

    app = live(scenario)
    assert not app.commands() and "delegated task is running" in app.notices()[-1]


def test_a_declined_command_says_so(live):
    async def scenario(app):
        app.approve = False
        await app.say("click Save")

    app = live(risky(scenario))
    assert not app.commands() and "not approved" in app.notices()[-1]


@pytest.mark.parametrize("words", ["click Save", "scroll down"])
def test_an_app_switch_blocks_input_before_a_new_frame_arrives(live, words):
    async def scenario(app):
        await app.tell("client.state", frontmost_app="Notes")
        await asyncio.sleep(0.5)
        app.approve = None
        await app.say(words, wait=False)
        await app.until(lambda: app.of("confirm.request"))
        app.screen.cancel()
        app.elements = []
        await app.tell("client.state", frontmost_app="Mail")
        app.approve = True
        await app.tell("confirm.reply", confirm_id=app.of("confirm.request")[0]["confirm_id"], approved=True)
        await app.idle()

    app = live(risky(scenario))
    assert not app.commands() and "Nothing was sent" in app.notices()[-1]


@pytest.mark.parametrize("words", ["scroll down", "click Save"])
@pytest.mark.parametrize("when", ["speaking", "reconcile", "fresh"])
def test_a_request_never_follows_the_user_into_another_app(live, when, words):
    async def scenario(app):
        await app.tell("client.state", frontmost_app="Notes")
        await asyncio.sleep(0.5)
        switched = []

        async def switch():
            if not switched:
                switched.append(True)
                await app.tell("client.state", frontmost_app="Mail")
                app.frame("gray")  # the new app is on screen before the check

        if when == "speaking":
            app.said = words
            app.hear(tone(0.5))
            await asyncio.sleep(0.05)
            await switch()
            app.hear(tone(0.3) + silence(1.0))
            await app.idle()
        else:
            real = getattr(app.s, when)

            async def during(*args):
                await switch()
                return await real(*args)
            setattr(app.s, when, during)
            await app.say(words)
        assert switched
        await asyncio.sleep(2)  # what was on screen before the switch is no longer "just now"
        n = len(app.notices())
        await app.say(words)  # asked again, now for the new app
        assert len(app.commands()) == 1 and len(app.notices()) == n

    app = live(scenario)
    assert "app in front changed" in app.notices()[0] and not app.asked


def test_a_switch_just_before_speaking_needs_a_picture_of_the_new_app(live):
    async def scenario(app):
        await app.tell("client.state", frontmost_app="Notes")
        app.screen.cancel()
        app.frame()
        await app.tell("client.state", frontmost_app="Mail")
        await asyncio.sleep(0.5)
        await app.say("scroll down")
        assert not app.commands() and "Nothing was sent" in app.notices()[-1]
        app.frame("gray")
        await app.say("scroll down")

    assert len(live(scenario).commands()) == 1


@pytest.mark.parametrize("sent", [False, True])
def test_an_unexpected_error_is_told_and_counted(live, sent):
    async def scenario(app):
        async def fail(*args):
            raise ValueError("waiting for a fresh frame")
        if sent:
            app.s.live._reacted = fail
        else:
            app.s.fresh = fail
        await app.say("scroll down")
        assert app.s.live.metrics.errors == ["ValueError"]

    app = live(scenario)
    assert len(app.commands()) == sent
    assert ("after I sent that" if sent else "Nothing was sent") in app.notices()[-1]


@pytest.mark.parametrize("request_, answer", [("click the", "Save"), ("click Delete", "the left one")])
def test_an_answer_reaches_the_planner_with_its_request(live, request_, answer):
    async def scenario(app):
        await app.say(request_)
        assert not app.asked
        await app.say(answer)

    said = json.dumps(live(scenario).asked[0])
    assert f"answers it): {request_}" in said and f"New message: {answer}" in said


def test_a_new_request_is_not_called_an_answer_to_the_old_one(live):
    async def scenario(app):
        await app.say("click Delete")
        await app.say("open my calendar and find the next meeting")

    said = json.dumps(live(scenario).asked[0])
    assert "only if the new message answers it" in said and "Clarification:" not in said


@pytest.mark.parametrize("next_", ["never mind", "click Save", "don't click Save"])
def test_a_question_ends_with_a_stop_or_a_whole_request(live, next_):
    async def scenario(app):
        await app.say("click the")
        assert app.backend.pending_question() == "click the"
        await app.say(next_)
        assert app.backend.pending_question() == ""

    assert not live(scenario).asked


def test_switching_off_drops_an_open_question(live):
    async def scenario(app):
        await app.say("click the")
        await app.tell("live.settings", rev=2, settings={})
        assert app.backend.pending_question() == ""

    live(scenario)


# ------------------------------------------------------------------ which window
def in_windows(app, *rects, **extra):
    """From now on the app reports these windows, front to back."""
    answer = app.answer

    async def windows(kind, d):
        if kind == "ax.query":
            await app.tell("ax.result", query_id=d["query_id"], elements=app.elements, frame=[640, 400],
                           windows=[list(r) for r in rects], **extra)
        else:
            await answer(kind, d)
    app.answer = windows


FULL, SMALL = (0, 0, 640, 400), (200, 50, 400, 300)


@pytest.mark.parametrize("before, after, sent", [
    (([FULL], 4), ([FULL], 5), 0),  # two tabs in one place: only the number tells them apart
    (([FULL], 4), ([FULL], 0), 0),  # the app could not say
    (([FULL], 4), ([SMALL, FULL], 4), 1),  # the number counts, not the rectangles
    (([FULL], None), ([SMALL, FULL], None), 0),  # an older app sends no number
    (([FULL], None), ([FULL, FULL], None), 0),
    (([FULL, SMALL], None), ([FULL], None), 1),
])
def test_a_waiting_click_stays_in_its_window(live, before, after, sent):
    def show(app, rects, number):
        in_windows(app, *rects, **({} if number is None else {"window_id": number}))

    async def scenario(app):
        show(app, *before)
        app.approve = None
        await app.say("click Save", wait=False)
        await app.until(lambda: app.of("confirm.request"))
        show(app, *after)
        app.frame("gray")
        app.approve = True
        await app.tell("confirm.reply", confirm_id=app.of("confirm.request")[0]["confirm_id"], approved=True)
        await app.idle()

    app = live(risky(scenario))
    assert len(app.commands()) == sent
    assert sent or "Nothing was sent" in app.notices()[-1]


@pytest.mark.parametrize("rects, extra", [([FULL, FULL], {}), ([], {}), ([FULL], {"window_id": 0}), ([FULL], {"window_id": "4"})])
def test_a_click_in_an_unknown_window_is_asked_about_and_a_mark_is_not(live, rects, extra):
    async def scenario(app):
        in_windows(app, *rects, **extra)
        await app.say("click Save")
        assert not app.commands() and not app.asked and "can't tell which window" in app.notices()[-1]
        await app.say("highlight Save")
        assert app.of("ink.draw")

    live(scenario)


@pytest.mark.parametrize("numbered", [True, False])
@pytest.mark.parametrize("switch", [True, False])
def test_a_client_with_one_target_app_names_the_window_too(live, numbered, switch):
    """Its element tables hold the number. An older one is asked for its windows."""
    async def scenario(app):
        window, show = [4], app.frame

        def frame(*args, **kwargs):
            show(*args, **kwargs)
            named = {"window_id": window[0]} if numbered else {}
            els = [dict(e, n=n) for n, e in enumerate(app.elements, 1)]
            tables.append(asyncio.get_running_loop().create_task(app.tell(
                "ax.elements", table=f"e{window[0]}", frame_seq=app.seq, frame=[640, 400], elements=els, **named)))
        app.frame, app.s.target_app, tables = frame, "FixtureApp", []
        in_windows(app, FULL, **({"window_id": 4} if numbered else {}))
        app.frame()
        app.approve = None
        await app.say("click Save", wait=False)
        await app.until(lambda: app.of("confirm.request"))
        if switch:
            window[0] = 5
            in_windows(app, SMALL, FULL, **({"window_id": 5} if numbered else {}))
        app.frame("gray")
        app.approve = True
        await app.tell("confirm.reply", confirm_id=app.of("confirm.request")[0]["confirm_id"], approved=True)
        await app.idle()
        assert any(q.get("elements") is None for q in app.of("ax.query")) is not numbered

    app = live(risky(scenario), caps=[*APP_CAPS, "ax.elements"])
    assert len(app.commands()) == (not switch)


@pytest.mark.parametrize("target_app", [None, "FixtureApp"])
@pytest.mark.parametrize("mode, moment", [("background", "computer.safety.started"), ("drive", "live.bindFrame")])
@pytest.mark.parametrize("after, new_frame", [(5, False), (5, True), (0, False), (None, False)])
def test_the_window_is_asked_for_again_right_before_the_send(live, mode, moment, after, new_frame, target_app):
    """It changes after the target was found, with no new picture or one that is not read yet."""
    async def scenario(app):
        in_windows(app, FULL, window_id=4)
        answer, changed = app.answer, []
        if target_app:
            app.s.target_app = target_app
            show = app.frame

            def frame(*args, **kwargs):
                show(*args, **kwargs)
                tables.append(asyncio.get_running_loop().create_task(app.tell(
                    "ax.elements", table="e1", frame_seq=app.seq, frame=[640, 400], window_id=4,
                    elements=[dict(e, n=n) for n, e in enumerate(app.elements, 1)])))
            app.frame, tables = frame, []
            app.frame()

        async def switch(kind, d):
            if kind == moment and not changed:
                changed.append(True)
                app.screen.cancel()
                in_windows(app, FULL, window_id=after)
                switched = app.answer
                if after is None:  # the app does not answer at all
                    async def silent(kind, d):
                        if kind != "ax.query":
                            await switched(kind, d)
                    app.answer = silent
                if new_frame:
                    app.frame("gray")
            await answer(kind, d)
        app.answer = switch
        await app.say("click Save", wait=False)
        await app.until(lambda: changed)
        await app.idle()

    app = live(scenario, mode=mode, caps=[*APP_CAPS, "ax.elements"])
    assert not app.commands() and "Nothing was sent" in app.notices()[-1]


# ----------------------------------------------------- corrections that are rejected
@pytest.mark.parametrize("text", [
    "No, click Delete.", "Don't click Save.", "No.", "No, no, wait.", "Please don't.", "Not that one.", "No, not that.",
    "Actually, scroll down.", "Wait, the other button.", "No, I meant Delete.", "I said click Delete.", "No, that's wrong.",
    "Click Delete instead.", "Oh no, don’t do that.", "Never mind.", "No thanks.",
    "No, Export.", "Click Delete, not Save.", "Not the Save button.", "That's the wrong one.", "I don't want to save.",
    "Wrong button.", "Delete, not Save.", "Export, not Save.", "No, I want Delete.", "No, leave it.", "Don't touch that.",
    "No, that's not right.", "Not that button.", "No, I wanted Export.", "No, please click the Export button instead.",
    "That's not it.", "That is not the one.", "No, it's Export.", "I didn't say Save.", "The other one.", "Export instead.",
    "No, you clicked the wrong one.", "Sorry, I meant Export.", "Actually, Export.", "Scratch that.", "I said Export.",
    # Other speech with a cue word. It stops a waiting action too, and that costs one repeat.
    "I don't want pizza.", "Don't doubt me.", "The weather is nice, actually.", "Stop signs are red.", "I never said a word.",
    "No, it rained.", "Wait for me outside.", "No one came.", "Not the best day.", "I'm tired, not hungry.",
    "Don't forget the milk.", "Nothing is wrong.", "No problem, click Delete instead."])
def test_corrections_are_recognized(text):
    assert corrects(text)


@pytest.mark.parametrize("text", [
    "Nice weather.", "No way!", "No problem at all.", "No problem.", "No worries.", "I don't know.", "Don't worry about it.",
    "Not bad.", "", "Actually, go ahead.", "Click Delete.", "Nobody clicks Save.", "No idea.", "No, go ahead.",
    "No, that's fine.", "I want to go home.", "I know another brother.", "We paint different things."])
def test_other_speech_is_no_correction(text):
    assert not corrects(text)


@pytest.mark.parametrize("words, sent", [("No, click Delete.", 0), ("No, that's not right.", 0), ("Export instead.", 0),
                                         ("Nice weather.", 1), ("No problem.", 1)])
@pytest.mark.parametrize("by", ["grammar", "planner"])
def test_rejected_speech_ends_only_the_waiting_action(live, words, sent, by):
    async def scenario(app):
        app.approve = None
        app.answers = [call(lines=['click @"Save"']), {"content": "Saved."}]
        await app.say("click Save" if by == "grammar" else "save this and close the window", wait=False)
        await app.until(lambda: app.of("confirm.request"))
        planned = len(app.asked)
        app.p = 0.4
        await app.say(words, wait=False)
        await app.until(lambda: app.backend.stream.outcomes["undirected"] or app.backend.stream.outcomes["stale"])
        await app.tell("confirm.reply", confirm_id=app.of("confirm.request")[0]["confirm_id"], approved=True)
        await app.idle()
        assert len(app.commands()) == sent
        if not sent:
            assert len(app.asked) == planned and "I stopped" in app.notices()[-1]  # nothing new began
            app.p, app.approve = 0.95, True
            await app.say("click Save")
            assert len(app.commands()) == 1

    live(risky(scenario))


@pytest.mark.parametrize("words", ["Wait.", "Hold on.", "Free fall stop.", "Click Harbor Stop.", "Click Harbor No Wait Stop.",
                                   "Scroll down no stop."])
def test_a_stop_works_when_the_addressee_check_says_no(live, words):
    async def scenario(app):
        await delegate(app)
        app.p = 0.01
        await app.say(words, wait=False)
        await app.until(app.s.job.done)
        assert not app.commands()

    live(scenario)


def test_the_addressee_question_names_commands_and_playback(live):
    """The fake cannot judge the wording. tests/live_acceptance_speech.py measures it."""
    async def scenario(app):
        asked, decide = [], app.decide

        async def spy(questions, **kw):
            asked.extend(q.instructions for q in questions if q.name == "addressed_to_agent")
            return await decide(questions, **kw)
        app.decide, app.p = spy, 0.69
        await app.say("Click Save.")
        assert asked and all(w in asked[0] for w in ("click", "question", "tutorial", "conversation", "video audience"))
        assert not app.commands()  # under the limit, so a voice in a video clicks nothing
        app.p = 0.7
        await app.say("Click Save.")
        assert len(app.commands()) == 1

    live(scenario)


@pytest.mark.parametrize("heard, judged", [("No click Save.", "No, click Save."), ("No go back.", "No, go back."),
                                           *[(t, t) for t in ("No open tabs.", "No show tonight.", "No search results.",
                                                              "No play, no pay.", "Actually open Mail.",
                                                              "No mark on it.", "No mark against him.")],
                                           ("No, click Save.",) * 2, ("No one came.",) * 2, ("No problem.",) * 2])
def test_the_addressee_check_gets_the_pause_back_before_a_command(live, heard, judged):
    async def scenario(app):
        texts, decide = [], app.decide

        async def spy(questions, text="", **kw):
            texts.append(text)
            return await decide(questions, text, **kw)
        app.decide, app.p = spy, 0.1
        assert not await app.backend._directed(heard) and texts == [judged]

    live(scenario)


def test_a_rejected_correction_with_nothing_waiting_does_nothing(live):
    async def scenario(app):
        await delegate(app)
        generation, app.p = app.backend.stream.generation, 0.4
        await app.say("No, click Delete.", wait=False)
        await app.until(lambda: app.backend.stream.outcomes["undirected"])
        assert app.backend.stream.generation == generation and not app.s.job.done() and not app.commands()
        assert not [n for n in app.notices() if "I stopped" in n]

    live(scenario)


# -------------------------------------------------- lost answers and the pinned app
@pytest.mark.parametrize("late", [True, False])
def test_a_lost_acknowledgement_ends_the_planner_turn(live, late):
    async def scenario(app):
        real = app.s.request

        async def quick(key, kind, timeout, **d):
            return await real(key, kind, 0.3 if kind == "computer.commands" else timeout, **d)
        app.s.request, app.reply = quick, lambda cmd: None
        app.answers = [call(lines=['click @"Save"'])] * 3
        await app.say("save this and close the window")
        first, = app.commands()
        assert len(app.asked) == 1 and "did not confirm" in app.notices()[-1]
        app.reply = lambda cmd: {"ok": True}
        if late:
            await app.tell("computer.command.results", results=[dict(cmd_id=first["cmd_id"], ok=True, at=0.0)])
        app.answers = [call(lines=['click @"Save"']), {"content": "Saved."}]
        await app.say("save this and close the window")  # the user looked and asked again
        assert len(app.commands()) == (2 if late else 1)  # unknown: the planner has to look first

    live(scenario)


def test_an_action_that_outlasts_the_planner_is_not_tried_again(live, monkeypatch):
    async def scenario(app):
        app.approve = None
        app.answers = [call(lines=['click @"Save"'])] * 3
        wait_for = asyncio.wait_for
        monkeypatch.setattr("freefall.live.local.asyncio.wait_for", lambda f, timeout: wait_for(f, 0.3 if timeout == 90 else timeout))
        await app.say("save this and close the window", wait=False)
        await app.until(lambda: any("took too long" in n for n in app.notices()))
        await asyncio.sleep(0.2)
        assert len(app.asked) == 1 and len(app.of("confirm.request")) == 1

    live(risky(scenario))


@pytest.mark.parametrize("how", ["refused", "changed", "failed", "cancelled"])
def test_drive_releases_the_app_however_the_click_ends(live, how):
    async def scenario(app):
        answer = app.answer

        async def bind(kind, d):
            if kind != "live.bindFrame" or how == "failed":
                await answer(kind, d)
            elif how == "changed":
                await app.tell("live.focusResult", query_id=d["query_id"], status="foreground_changed")
            elif how == "refused":
                app.screen.cancel()
                await app.tell("client.state", frontmost_app="Mail")
                await answer(kind, d)
        app.answer = bind
        if how == "failed":
            app.reply = lambda cmd: {"ok": False, "error": "focus_changed"}
        await app.say("click Save", wait=False)
        await app.until(lambda: app.of("live.bindFrame"))
        if how == "cancelled":
            await app.tell("computer.input.nack", scope="user-input", cmd_ids=[], released=[])
        await app.idle()

    app = live(scenario, mode="drive")
    order = [k for k, _ in app.sent if k in ("live.bindFrame", "live.restoreFocus")]
    assert order and order == ["live.bindFrame", "live.restoreFocus"] * (len(order) // 2)
    assert all(d == {"restore": "no"} for d in app.of("live.restoreFocus"))  # never back to an earlier app


@pytest.mark.parametrize("working", [True, False])
def test_a_pin_that_a_planner_turn_needs_is_kept(live, working):
    async def scenario(app):
        app.s.live.expected_app = "Notes"
        app.backend.working = lambda: working
        await app.say("click Save", wait=False)
        await app.until(app.commands)
        await asyncio.sleep(0.3)
        assert bool(app.of("live.restoreFocus")) is not working

    live(scenario, mode="drive")


def test_outside_drive_nothing_is_pinned_or_released(live):
    app = live(lambda app: app.say("click Save"))
    assert app.commands() and not app.of("live.bindFrame") and not app.of("live.restoreFocus")


# ------------------------------------------------------------ switch and rollback
def test_switched_off_the_old_path_runs_and_nothing_new_is_sent(live):
    async def scenario(app):
        app.answers = [call(lines=['click @"Save"'])]
        await app.say("click the Save button", wait=False)
        await app.until(lambda: len(app.asked) >= 2)
        await app.idle()

    app = live(scenario, fast=None, caps=["ax.query", "live", "live.bindFrame"])
    assert app.lines() == ["click 140 110"] and "live_generation" not in app.commands()[0]
    assert not {"live.settings", "live.dispatch"} & {k for k, _ in app.sent}
    assert app.backend.stream is None and not app.s.frame_refs and not app.s.unsettled
    kinds = {r.kind.value for r in read_trace(app.trace().splitlines())}
    assert {"speech_start", "speech_end", "planner", "dispatch", "ack"} <= kinds  # the baseline can be compared


def test_the_report_says_what_runs_and_off_means_gone(live):
    def state(app):
        r = app.of("live.settings")[-1]
        f = r["features"]["live_fast_commands"]
        return r["rev"], f["state"], f["reason"]

    async def scenario(app):
        seen = [(r["rev"], r["features"]["live_fast_commands"]["state"]) for r in app.of("live.settings")]
        assert seen == [(0, "off"), (1, "ready"), (1, "on")]
        app.gate = asyncio.Event()
        await app.say("save this and close the window", wait=False)
        await app.until(lambda: app.asked)
        await app.tell("live.settings", rev=-1, settings={})  # malformed: answered, nothing changes
        assert state(app) == (1, "on", "")
        await app.tell("live.settings", rev=2, settings={"live_fast_commands": False})
        assert state(app) == (2, "off", "")
        agent = app.s.live
        assert app.backend.stream is None and not agent.tasks and not app.backend.working() and agent.hearing.done()
        assert not (agent.targets._seen or agent.watchers or app.s.frame_refs)
        assert app.of("live.dispatch")[-1] == {"generation": None, "paused": False}
        await app.tell("live.settings", rev=1, settings={"live_fast_commands": True})  # late and older
        assert state(app) == (2, "off", "")
        app.gate = None
        await app.say("click the Save button", wait=False)  # Live goes on, as before
        await app.until(lambda: len(app.asked) == 2)
        await app.tell("live.settings", rev=3, settings={"live_fast_commands": True, "live_timeline": True})
        assert state(app) == (3, "on", "")
        timeline = app.of("live.settings")[-1]["features"]["live_timeline"]
        assert timeline == {"state": "on", "reason": ""} and app.s.history is not None
        app.sent.clear()
        await app.say("click the Save button")
        assert app.lines() == ["click 140 110"]
        await app.tell("live.stop")
        assert state(app) == (3, "ready", "")

    live(scenario)


def test_without_an_addressee_check_fast_commands_stay_off(live):
    async def scenario(app):
        assert app.of("live.settings")[-1]["features"]["live_fast_commands"] == {"state": "unavailable", "reason": "missing"}
        await app.say("click Save", wait=False)
        await app.until(lambda: app.asked)

    assert not live(scenario, filtered=None).commands()


def test_the_observer_has_no_server_and_no_model_by_default(tmp_path):
    from freefall.config import load_config
    path = tmp_path / "freefall.toml"
    path.write_text("")
    cfg = load_config(path)
    assert (cfg.live_observer, cfg.live_observer_url, cfg.live_observer_model) == (False, "", "")
    path.write_text('live_observer_url = "http://127.0.0.1:9000/v1"\nlive_observer_model = "some-model"')
    cfg = load_config(path)
    assert (cfg.live_observer_url, cfg.live_observer_model) == ("http://127.0.0.1:9000/v1", "some-model")


def test_frame_identity_changes_only_with_the_captured_area():
    s = Session(Config(provider="fake:scripted", decider="local"))
    s.live = SimpleNamespace(fast=True)
    app = SimpleNamespace(s=s, seq=0)

    def show(size=(640, 400), **meta):
        App.frame(app, size=size)
        if meta:
            asyncio.run(s.receive(json.dumps({"type": "media.frame.meta", "data": {"seq": app.seq, **meta}})))
        ref = s.newest_ref()
        assert s.newest_ref() is ref
        return ref.geometry_rev, ref.target_rev

    area = dict(display=1, scale=2.0, region=[0, 0, 640, 400])
    first = show(**area)
    assert show(**area) == first
    moved = show(**area | {"region": [50, 0, 640, 400]})
    assert moved[0] > first[0] and moved[1] == first[1]
    assert show(size=(800, 400))[0] > moved[0]
    asyncio.run(s.receive(json.dumps({"type": "client.state", "data": {"frontmost_app": "Mail"}})))
    assert show()[1] > first[1]
    assert isinstance(s.newest_ref(), c.FrameRef)

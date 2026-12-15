"""Live mode: offline tests (fake backend, local session, no network)."""
import array
import asyncio
import json
import math
from io import BytesIO

from PIL import Image

from freefall.config import Config
from freefall.live import make_backend, match_ax
from freefall.live.agent import voiced
from freefall.live.base import Usage, resample_pcm16
from freefall.live.fake import FakeLiveBackend
from freefall.live.gemini import GeminiLiveBackend, usage_from
from freefall.live.openai import OpenAIRealtimeBackend
from freefall.live.openai import usage_from as oa_usage
from freefall.server.session import Session
from freefall.types import Frame

FIXTURE = [
    dict(role="AXStaticText", value="Fixture", x=907, y=526, w=54, h=20),
    dict(role="AXTextField", placeholder="Search", id="search-field", x=907, y=558, w=259, h=20),
    dict(role="AXButton", label="Search", id="search-button", x=1172, y=558, w=57, h=20),
    dict(role="AXStaticText", id="result-label", value="Results for Jev", x=907, y=590, w=120, h=15),
    dict(role="AXButton", title="Jev result 1", id="result-1", x=907, y=612, w=90, h=16),
    dict(role="AXButton", title="Jev result 2", id="result-2", x=907, y=632, w=90, h=16),
    dict(role="AXButton", title="Jev result 3", id="result-3", x=907, y=652, w=90, h=16),
]


def tone(seconds, amp=0.3, rate=24000):
    a = array.array("h", (int(amp * 32767 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(int(seconds * rate))))
    return a.tobytes()


def silence(seconds, rate=24000):
    return b"\0" * (int(seconds * rate) * 2)


def jpeg(w=1280, h=831):
    b = BytesIO()
    Image.new("RGB", (w, h), "black").save(b, "JPEG")
    return b.getvalue()


def test_match_ax_targets_and_ordinals():
    get = lambda t: (match_ax(t, FIXTURE) or ({},))[0].get("id")  # noqa: E731
    assert get("search field") == "search-field"
    assert get("the Search button") == "search-button"
    assert get("second result") == "result-2"
    assert get("the second result in the list") == "result-2"
    assert get("last result") == "result-3"
    assert get("send button") is None


def test_voiced_and_resample():
    assert voiced(tone(0.04)) and not voiced(silence(0.04))
    out = resample_pcm16(tone(0.1), 24000, 16000)
    assert abs(len(out) // 2 - 1600) <= 1


def test_usage_cost():
    u = usage_from({"promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 1000}, {"modality": "IMAGE", "tokenCount": 2000},
                                            {"modality": "TEXT", "tokenCount": 500}], "responseTokenCount": 30, "thoughtsTokenCount": 20})
    assert (u.in_audio, u.in_image, u.in_text, u.out_text) == (1000, 2000, 500, 50)
    assert abs(u.cost("gemini-4-live") - (1000 * 3 + 2000 * 1 + 500 * 0.75 + 50 * 4.5) / 1e6) < 1e-12
    o = oa_usage({"input_token_details": {"audio_tokens": 10, "image_tokens": 5}, "output_token_details": {"text_tokens": 3}})
    assert (o.in_audio, o.in_image, o.out_text) == (10, 5, 3)
    assert Usage().cost("unknown-model") == 0.0


class StubGeminiSession:
    def __init__(self, msgs):
        self.msgs = list(msgs)

    async def recv_message(self):
        if not self.msgs:
            from freefall.providers.base import ProviderError

            raise ProviderError("closed")
        return self.msgs.pop(0)


def test_gemini_events_parsing():
    b = GeminiLiveBackend(api_key="k")
    b.session = StubGeminiSession([
        {"voiceActivity": {"type": "ACTIVITY_START"}},
        {"serverContent": {"inputTranscription": {"text": "search for Jev"}}},
        {"toolCall": {"functionCalls": [{"id": "c1", "name": "act", "args": {"lines": ["press enter"]}}]}},
        {"serverContent": {"interrupted": True}},
        {"serverContent": {"outputTranscription": {"text": "Done."}, "turnComplete": True},
         "usageMetadata": {"promptTokenCount": 10, "responseTokenCount": 2}},
    ])

    async def run():
        return [e async for e in b.events()]

    kinds = [(e.kind, e.name or e.text) for e in asyncio.run(run())]
    assert ("activity", "") in kinds
    assert ("transcript_in", "search for Jev") in kinds
    assert ("tool_call", "act") in kinds
    assert ("interrupted", "") in kinds
    assert ("transcript_out", "Done.") in kinds and ("turn_complete", "") in kinds
    assert kinds[-1][0] == "closed"


def test_openai_session_update_has_tools_and_vad():
    b = OpenAIRealtimeBackend(api_key="k")
    from freefall.live import TOOLS

    s = b.session_update("sys", TOOLS)["session"]
    assert {t["name"] for t in s["tools"]} == {"act", "find", "check", "draw", "say", "task"}
    assert s["audio"]["input"]["turn_detection"]["interrupt_response"] is True
    assert b.prefers_crops and b.max_fps <= 1


def local_session():
    cfg = Config(provider="fake:scripted", decider="local", grounder="", live_provider="fake:fixture")
    s = Session(cfg)
    s.capabilities = {"ax.query"}
    s.ring.push(Frame(jpeg(), 1280, 831, s.clock.now()))
    seen = []

    async def ax_query():
        seen.append(1)
        return FIXTURE

    s.ax_query = ax_query
    return s, seen


def test_live_agent_end_to_end_with_fake_backend():
    async def run():
        s, seen = local_session()
        await s.live_start()
        assert isinstance(s.live.backend, FakeLiveBackend)
        # utterance 1, pause, utterance 2, pause: sent like a client mic
        for chunk in (tone(0.6), silence(0.5), tone(0.6), silence(0.5)):
            for i in range(0, len(chunk), 1920):
                s.media(bytes([2]) + b"\0" * 12 + chunk[i : i + 1920])
            await asyncio.sleep(0.05)
        for _ in range(100):
            if len(s.live.backend.results) >= 3:
                break
            await asyncio.sleep(0.05)
        results = s.live.backend.results
        trace = s.live.trace
        await s.live_stop()
        return results, trace, seen

    results, trace, seen = asyncio.run(run())
    acts = [r for n, r in results if n == "act"]
    assert len(acts) == 2 and all(a["ok"] for a in acts), results
    assert acts[0]["done"][0].startswith("click 1036 568")  # search field center
    assert acts[1]["done"][0].startswith("click 952 640")  # second result center
    assert seen and any(t.get("vad") == "end" for t in trace)


def test_act_rejects_raw_coordinates_and_unknown_refs():
    async def run():
        s, _ = local_session()
        await s.live_start()
        a = s.live
        raw = await a.tool_act(["click 100 100"])
        ref = await a.tool_act(["click @t9"])
        found = await a.tool_find("Search button")
        by_ref = await a.tool_act([f"click @{found['ref']}"])
        near = await a.tool_act(["click 1200 567"])  # within 16 px of a find result
        await s.live_stop()
        return raw, ref, found, by_ref, near

    raw, ref, found, by_ref, near = asyncio.run(run())
    assert not raw["ok"] and "raw coordinates" in raw["error"]
    assert not ref["ok"] and "unknown ref" in ref["error"]
    assert found["found"] and found["via"] == "ax"
    assert by_ref["ok"] and near["ok"]


def test_frame_pacing_fast_when_speaking_slow_when_idle():
    async def run():
        s, _ = local_session()
        await s.live_start()
        a = s.live
        idle = a.frame_gap()
        a.last_voice_t = s.clock.now()
        talking = a.frame_gap()
        await s.live_stop()
        return idle, talking

    idle, talking = asyncio.run(run())
    assert idle == 3.0 and talking == 1.0


def test_live_protocol_events_route_audio_and_stop():
    class WS:
        def __init__(self):
            self.sent = []

        async def send(self, m):
            self.sent.append(m)

    async def run():
        s, _ = local_session()
        s.ws, s.local = WS(), False
        await s.receive(json.dumps({"type": "live.start", "data": {}}))
        s.media(bytes([2]) + b"\0" * 12 + tone(0.04))
        await asyncio.sleep(0.05)
        heard = s.live.metrics.audio_s
        await s.receive(json.dumps({"type": "computer.input.nack", "data": {"scope": "escape", "cmd_ids": [], "released": []}}))
        types = [json.loads(m)["type"] for m in s.ws.sent if isinstance(m, str)]
        return heard, s.live, types, len(s.audio)

    heard, live, types, buffered = asyncio.run(run())
    assert heard > 0 and buffered == 0  # live audio is not buffered for push-to-talk
    assert live is None  # Esc twice ends the live session
    assert types.count("live.state") == 2


def test_live_start_without_a_key_says_why_and_keeps_the_session(monkeypatch):
    """Through the real Hub loop: an escaped error would drop the app's connection."""
    import types

    from freefall.server import Hub

    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    class WS:
        request = types.SimpleNamespace(path="/v1/session")

        def __init__(self, *msgs):
            self.msgs, self.sent, self.closed = list(msgs), [], None

        async def recv(self):
            return self.msgs.pop(0)

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self.msgs:
                raise StopAsyncIteration
            return self.msgs.pop(0)

        async def send(self, m):
            self.sent.append(m)

        async def close(self, *a):
            self.closed = a

    def event(kind, **data):
        return json.dumps({"type": kind, "data": data})

    async def run():
        ws = WS(
            event("session.create", client={"displays": []}, capabilities=["live"], mode="dry-run"),
            event("live.start", provider="gemini-live:gemini-4-live"),
            event("live.start", provider="openai-realtime:gpt-realtime-2.1"),
        )
        await Hub(Config(provider="fake:scripted", decider="local", grounder="")).websocket(ws)
        return ws

    ws = asyncio.run(run())
    sent = [json.loads(m) for m in ws.sent if isinstance(m, str)]
    states = [m["data"] for m in sent if m["type"] == "live.state"]
    assert [s["on"] for s in states] == [False, False], sent
    assert states[0]["error"] == "Live needs a Gemini API key"
    assert states[1]["error"] == "Live needs an OpenAI API key"
    assert all(len(s["error"]) <= 40 for s in states)  # the buddy label cuts at 40
    assert not [m for m in sent if m["type"] == "error"]  # no second, vaguer message on top
    assert ws.closed is None


def test_scripted_models_need_dry_run_or_a_declared_target_app():
    async def run():
        s, _ = local_session()
        s.local = False
        s.modes = {"dry-run", "background", "drive"}
        s.mode = "background"
        out = {"dry": s.scripted_ok("dry-run"), "bg_no_target": s.scripted_ok("background")}
        await s.live_start()
        out["live_act_no_target"] = await s.live_act(["press enter"])
        s.target_app = "FixtureApp"
        out["bg_target"] = s.scripted_ok("background")
        s.consent = True
        out["drive_target"] = s.scripted_ok("drive")
        await s.live_stop()
        return out

    out = asyncio.run(run())
    assert out["dry"] and not out["bg_no_target"] and out["bg_target"] and not out["drive_target"]
    assert out["live_act_no_target"][0].startswith("denied")


def test_grounder_follows_the_provider_coordinate_space():
    from freefall.live.resolve import ProviderGrounder

    class Stub:
        def __init__(self, space, reply):
            self.coordinate_space, self.reply, self.prompt = space, reply, ""

        async def stream(self, msgs, images=None, max_tokens=0):
            self.prompt = msgs[-1].content
            yield self.reply

    def grounder(provider):
        g = ProviderGrounder.__new__(ProviderGrounder)
        g.provider, g.calls, g.input_tokens, g.output_tokens = provider, 0, 0, 0
        return g

    frame = Frame(jpeg(1000, 800), 1000, 800, 0.0)
    grid = Stub("norm1000", "click 500 500")
    assert asyncio.run(grounder(grid).locate("Search", frame)) == (500, 400)
    assert "0-1000 grid" in grid.prompt
    px = Stub("pixels", "click 500 500")
    assert asyncio.run(grounder(px).locate("Search", frame)) == (500, 500)
    assert "1000x800" in px.prompt


def test_make_backend_specs():
    cfg = Config()
    assert make_backend("fake:fixture", cfg).name == "fake:fixture"
    try:
        make_backend("nope:x", cfg)
    except ValueError as exc:
        assert "unknown live provider" in str(exc)
    else:
        raise AssertionError


def test_local_live_hears_acts_and_answers_without_any_cloud():
    """Mic -> VAD -> local STT -> local chat model tool call -> LiveAgent -> reply."""
    from freefall.audio.stt import FakeSTT
    from freefall.live.local import LocalLiveBackend

    asked = []

    async def chat(messages, tools):
        asked.append(messages)
        if len(asked) == 1:
            return {"choices": [{"message": {"tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "act", "arguments": json.dumps({"lines": ['click @"search field"']})}}]}}]}
        return {"choices": [{"message": {"content": "Clicked the search field."}}], "usage": {"prompt_tokens": 9, "completion_tokens": 4}}

    async def run():
        cfg = Config(provider="custom:qwen4", decider="local", grounder="")
        s, _ = local_session()
        backend = LocalLiveBackend("custom:qwen4", cfg, chat=chat, stt=FakeSTT("click the search field"))
        s.cfg.live_provider = "local"
        import freefall.live as live

        real = live.make_backend
        live.make_backend = lambda *a, **k: backend
        try:
            await s.live_start()
        finally:
            live.make_backend = real
        for chunk in (tone(0.8), silence(0.9)):
            for i in range(0, len(chunk), 1920):
                s.media(bytes([2]) + b"\0" * 12 + chunk[i : i + 1920])
            await asyncio.sleep(0.03)
        for _ in range(100):
            if len(asked) >= 2 and s.live.backend.history[-1]["role"] == "assistant":
                break
            await asyncio.sleep(0.05)
        trace, results = s.live.trace, list(backend.history)
        await s.live_stop()
        return trace, results

    trace, history = asyncio.run(run())
    tool = next(t for t in trace if t.get("tool") == "act")
    assert tool["result"]["ok"] and tool["result"]["done"][0].startswith("click 1036 568"), tool
    assert any(t.get("user") == "click the search field" for t in trace)
    assert history[-1] == {"role": "assistant", "content": "Clicked the search field."}
    assert asked[0][-1]["content"][0]["type"] == "image_url"  # the model sees the newest frame
    assert asked[1][-2]["role"] == "tool" and json.loads(asked[1][-2]["content"])["ok"]


def test_local_live_uses_the_planner_and_skips_noise():
    from freefall.audio.stt import FakeSTT
    from freefall.live.local import LocalLiveBackend

    b = make_backend("local", Config(provider="custom:qwen4"))
    assert isinstance(b, LocalLiveBackend) and b.name == "local:custom:qwen4" and b.url == "http://127.0.0.1:8080/v1"
    assert make_backend("local:atomic:qwen4-vl", Config()).name == "local:atomic:qwen4-vl"

    async def run():
        heard = []
        nb = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT("[BLANK_AUDIO]"), chat=lambda *a: heard.append(a))
        await nb._heard(b"\0" * 4800)
        return heard, nb.q.qsize()

    assert asyncio.run(run()) == ([], 0)


def test_draw_marks_elements_and_boxes_and_never_acts():
    async def run():
        s, _ = local_session()
        sent = []

        async def emit(kind, **d):
            sent.append((kind, d))

        await s.live_start()
        s.emit = emit
        out = await s.live.tool_draw([
            {"shape": "circle", "target": "search field", "text": "Type here"},
            {"shape": "arrow", "box": [100, 100, 200, 150]},
            {"shape": "clear"},
        ])
        bad = await s.live.tool_draw([{"shape": "box", "target": "rocket launcher"}, {"shape": "box", "box": [5000, 5000, 6000, 6000]}])
        kinds = [k for k, _ in sent]
        ink = [d for k, d in sent if k == "ink.draw"]
        await s.live_stop()
        return out, bad, kinds, ink

    out, bad, kinds, ink = asyncio.run(run())
    assert out["ok"] and out["drawn"] == 3 and "Do not draw them again" in out["note"]
    assert ink[0]["params"] == {"x": 906.5, "y": 558.0, "w": 259, "h": 20, "text": "Type here"}
    assert ink[1]["params"] == {"x": 100, "y": 100, "w": 100, "h": 50} and ink[2]["shape"] == "clear"
    assert not bad["ok"] and bad["drawn"] == 0
    assert set(kinds) == {"ink.draw"}  # drawing never sends a command


def test_local_live_grounds_on_the_local_model_even_with_a_cloud_grounder_configured(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")

    async def run():
        s, _ = local_session()
        s.cfg.provider, s.cfg.live_provider, s.cfg.stt = "custom:qwen4", "local", "fake:hi"
        s.cfg.grounder = "gemini-computer-use:gemini-3.5-flash-lite"
        await s.live_start()
        name = s.live.resolver.grounder.name
        await s.live_stop()
        return name

    assert asyncio.run(run()) == "custom:qwen4"


def test_local_live_does_not_redraw_marks_it_cannot_see():
    from freefall.audio.stt import FakeSTT
    from freefall.live.local import LocalLiveBackend

    asked = []

    async def chat(messages, tools):
        asked.append(1)
        return {"choices": [{"message": {"tool_calls": [{"id": f"c{len(asked)}", "function": {"name": "draw", "arguments": '{"marks": []}'}}]}}]}

    async def run():
        b = LocalLiveBackend("custom:qwen4", Config(), chat=chat, stt=FakeSTT("x"))
        b._start_turn("circle the button")
        kinds = []
        async for ev in b.events():
            kinds.append(ev.kind)
            if ev.kind == "tool_call":
                await b.send_tool_result(ev.call_id, ev.name, {"ok": True})
            if ev.kind == "turn_complete":
                return kinds

    assert asyncio.run(asyncio.wait_for(run(), 5)).count("tool_call") == 1
    assert len(asked) == 2


def test_local_targeted_live_refreshes_screen_and_stops_on_missing_ack():
    from freefall.audio.stt import FakeSTT
    from freefall.live.agent import LiveAgent
    from freefall.live.local import LocalLiveBackend

    async def run():
        s, _ = local_session()
        s.mode, s.target_app = "background", "company.thebrowser.dia"
        backend = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT(""))
        agent = LiveAgent(s, backend, None, None)
        calls = []

        async def dispatch(lines):
            calls.extend(lines)
            if len(calls) == 1:
                s.ring.push(Frame(jpeg(), 1280, 831, s.clock.now() + 1))
                return ['press cmd+t (ok)']
            return []

        s.live_act = dispatch
        await agent.start()
        try:
            assert s.target_app in backend.system
            assert (await agent.tool_act(["press cmd+t"]))["ok"]
            assert backend.frame is s.ring.newest()
            result = await agent.tool_act(["press cmd+l", 'type "music"'])
            assert not result["ok"] and calls == ["press cmd+t", "press cmd+l"]
        finally:
            await agent.close()

    asyncio.run(run())


def test_local_dia_playback_owns_focus_for_one_turn():
    from freefall.audio.stt import FakeSTT
    from freefall.live.agent import LiveAgent
    from freefall.live.base import LiveEvent
    from freefall.live.local import LocalLiveBackend

    async def run():
        s, _ = local_session()
        backend = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT(""))
        agent = LiveAgent(s, backend, None, None)
        events = []

        async def emit(kind, **data):
            if kind in ("live.openApp", "live.restoreFocus"):
                events.append(kind)

        async def request(key, kind, timeout, **data):
            assert kind == "live.openApp" and data["name"] == "Dia"
            events.append(kind)
            return {"status": "already_front"}

        s.request = request
        s.emit = emit
        playback = LiveEvent("transcript_in", text="Play Raspberry Beret in Dia", final=True,
                             args={"playback": True})
        s.mode, s.target_app = "drive", None
        backend.cues_enabled = True
        turns = []
        backend._start_turn = turns.append
        await agent._on_event(playback)
        assert not events and turns == [playback.text]
        assert (await agent.tool_open_app("Dia"))["ok"]
        assert events == ["live.openApp"]
        assert (await agent.tool_act(["press cmd+tab"]))["done"] == []
        await agent._on_event(LiveEvent("turn_complete"))
        await agent._on_event(LiveEvent("turn_complete"))
        assert events == ["live.openApp", "live.restoreFocus"]

    asyncio.run(run())


def test_live_ambient_audio_cannot_interrupt_or_open_apps():
    from freefall.audio.stt import FakeSTT
    from freefall.decide.base import Answer
    from freefall.live.local import LocalLiveBackend

    class Filter:
        async def decide(self, questions, *, text):
            assert questions[0].name == "addressed_to_agent"
            if text == "timeout":
                raise TimeoutError
            return [Answer("addressed_to_agent", "predicate", probability=0.94 if text == "Pause the music" else 0.01)]

    async def run():
        cfg = Config(decider="jev:clef-flash")
        b = LocalLiveBackend("custom:qwen4", cfg, stt=FakeSTT("Click subscribe on YouTube"))
        assert b.speech_filter is None
        cfg.base_urls["typesafe"] = "http://127.0.0.1:8642/v1"
        b = LocalLiveBackend("custom:qwen4", cfg, stt=FakeSTT("Click subscribe on YouTube"))
        assert b.speech_filter is not None
        b.speech_filter = Filter()
        b.turn = asyncio.create_task(asyncio.sleep(60))
        turns = []
        b._start_turn = turns.append
        await b._heard(bytes(96000))
        assert b.q.empty() and not turns and not b.turn.cancelling()
        b.stt = FakeSTT("timeout")
        await b._heard(bytes(96000))
        assert b.q.get_nowait().kind == "error" and not turns
        b.stt = FakeSTT("Pause the music")
        await b._heard(bytes(96000))
        assert b.q.get_nowait().kind == "transcript_in" and turns == ["Pause the music"]
        await b.close()

    asyncio.run(run())


def test_sound_cues_are_one_shot_and_reject_stale_or_overlapping_windows():
    from freefall.audio.stt import FakeSTT
    from freefall.live.cues import SoundCue
    from freefall.live.local import LocalLiveBackend

    async def run():
        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT(""))
        cue = b.cue = SoundCue("clapping", 2, "Open Calculator", ready=True)

        def sound(label, t, confidence=0.94, token=cue.token):
            b.sound_event(dict(token=token, label=label, confidence=confidence, time=t))

        sound("clapping", 0, token="expired")
        sound("clapping", 0, confidence=0.3)
        sound("finger_snapping", 0)
        sound("music", 0.2)
        assert cue.hits == 0
        sound("clapping", 1)
        sound("clapping", 1.1)
        sound("clapping", 1.2)
        assert cue.hits == 1 and b.q.empty()
        sound("clapping", 2)
        sound("clapping", 3)
        assert b.cue is None
        assert b.q.get_nowait().kind == "watch_sound"
        assert b.q.get_nowait().text == "Open Calculator"
        assert b.q.empty()
        b.cue = SoundCue("whistling", 1, "Pause", ready=True)
        b.stop_input()
        assert b.cue is None
        await b.close()

    asyncio.run(run())


def test_live_verification_blocks_wrong_field_low_confidence_and_submit():
    from freefall.live.agent import LiveAgent
    from freefall.live.local import LocalLiveBackend
    from freefall.audio.stt import FakeSTT
    from freefall.decide.base import Answer

    async def run(status, scores, proof=None):
        s, _ = local_session()
        s.mode = "drive"
        s.capabilities.add("live.focus")
        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT(""))
        calls = []

        class Visual:
            async def decide(self, questions, **kwargs):
                assert kwargs["images"]
                return [Answer("focus", "predicate", probability=scores.pop(0))]

        async def request(key, kind, timeout, **data):
            if kind == "live.verifyWindow":
                assert data["submit"] == "yes"
                return {"status": proof}
            assert kind == "live.prepareInput" and data["navigation"] == "yes"
            return {"status": status}

        async def act(lines):
            calls.extend(lines)
            return [lines[0] + " (ok)"]

        s.request, s.live_act = request, act
        agent = LiveAgent(s, b, None, Visual())
        if proof:
            agent.expected_app = "Dia"
            s.capabilities.add("live.window")
        async def capture():
            for _ in range(2):
                await asyncio.sleep(0.16)
                s.ring.push(Frame(jpeg(), 1280, 831, s.clock.now()))

        output, _ = await asyncio.gather(
            agent.tool_act(['type "youtube.com/results?search_query=example"', "press enter"]), capture()
        )
        assert not scores
        assert output["ok"] == (proof == "url_matched")
        assert output["ok"] or output["terminal"]
        return calls

    assert len(asyncio.run(run("ready", [0.8187, 0.696], "url_matched"))) == 2
    assert len(asyncio.run(run("ready", [0.8187, 0.696], "unverified"))) == 1
    assert asyncio.run(run("address_bar_required", [])) == []
    assert asyncio.run(run("ready", [0.1])) == []
    assert asyncio.run(run("ready", [0.95, 0.2])) == ['type "youtube.com/results?search_query=example"']


def test_live_disconnect_closes_without_sending_to_closed_socket():
    async def run():
        s, _ = local_session()
        await s.live_start()

        async def closed_socket(*args, **kwargs):
            raise AssertionError("sent during teardown")

        s.emit = closed_socket
        await s.close()
        assert s.live is None

    asyncio.run(run())


def test_borderline_speech_requires_local_intent_review(monkeypatch):
    from freefall.audio.stt import FakeSTT
    from freefall.decide.base import Answer
    from freefall.live import cues
    from freefall.live.local import LocalLiveBackend

    class Filter:
        async def decide(self, questions, *, text):
            return [Answer("addressed_to_agent", "predicate", probability=0.5622)]

    async def run():
        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT("Show my calendar"))
        b.speech_filter = Filter()
        assert not await b._directed("Show my calendar")
        b.cues_enabled = True
        decisions = iter(["ignore", "now"])

        async def route(*args):
            return {"kind": next(decisions)}

        monkeypatch.setattr(cues, "route", route)
        await b._heard(bytes(96000))
        assert b.q.empty() and b.turn is None
        await b._heard(bytes(96000))
        assert b.q.get_nowait().kind == "transcript_in"
        await b.close()

    asyncio.run(run())


def test_foreground_retry_requires_new_frame_and_verified_label():
    from freefall.live.agent import LiveAgent
    from freefall.decide.base import Answer

    async def run(score, proof=None):
        s, _ = local_session()
        if proof:
            s.capabilities.add("live.window")
        s.capabilities.add("live.focus")
        s.mode = "drive"
        views = []

        class Visual:
            async def decide(self, questions, *, images):
                views.append(images[0])
                return [Answer("foreground", "predicate", probability=0.1 if len(views) == 1 else score)]

        async def request(key, kind, timeout, **kwargs):
            if kind == "live.verifyWindow":
                return {"status": proof}
            return {"status": "dock"}

        async def capture():
            for seq in (1, 2):
                await asyncio.sleep(0.4)
                s.ring.push(Frame(jpeg(), 1280, 831, s.clock.now(), seq=seq))

        s.request = request
        agent = LiveAgent(s, FakeLiveBackend(), None, Visual())
        result, _ = await asyncio.gather(agent._open_app("Dia", restore=True), capture())
        assert len(views) == 2 and views[1].seq > views[0].seq
        assert views[1].width < views[0].width
        return result["ok"]

    assert asyncio.run(run(0.95))
    assert not asyncio.run(run(0.3))
    assert asyncio.run(run(0.7058, "visible_focused"))
    assert not asyncio.run(run(0.7058, "focus_changed"))
    assert not asyncio.run(run(0.1, "visible_focused"))


def test_terminal_focus_failure_stops_remaining_tools_and_inference():
    from freefall.live.local import LocalLiveBackend
    from freefall.audio.stt import FakeSTT

    async def run():
        calls = []

        async def chat(*args):
            calls.append("chat")
            return {"choices": [{"message": {"tool_calls": [{"id": "1"}, {"id": "2"}]}}]}

        async def blocked(call):
            calls.append(call["id"])
            return {"ok": False, "terminal": True, "error": "focus lost"}

        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT(""), chat=chat)
        b._call = blocked
        await b._run_turn()
        assert calls == ["chat", "1"]
        assert [b.q.get_nowait().kind for _ in range(3)] == ["usage", "notice", "turn_complete"]
        assert [m["tool_call_id"] for m in b.history if m["role"] == "tool"] == ["1", "2"]

    asyncio.run(run())


def test_push_to_talk_handoff_and_duplicate_end_do_not_submit_stale_audio():
    async def run():
        s, _ = local_session()
        events = []

        async def record(kind, **data):
            events.append(kind)

        s.emit = record
        end = json.dumps({"type": "input.audio.end", "data": {}})
        await s.receive(end)
        assert events == ["computer.label.updated"]
        s.audio.extend(b"recording")
        await s.receive(json.dumps({"type": "input.audio.end", "data": {"cancel": True}}))
        assert not s.audio and s.transcription is None
        s.transcription = asyncio.create_task(asyncio.sleep(60))
        await s.receive(end)
        assert "error" not in events
        s.audio.extend(b"overlap")
        await s.receive(end)
        assert events[-1] == "error" and not s.audio
        await s.close()

    asyncio.run(run())


def test_stalled_capture_restarts_once_and_never_uses_old_frame():
    from freefall.live.agent import LiveAgent
    from freefall.decide.base import Answer

    async def run(recovered):
        s, _ = local_session()
        s.capabilities.update({"live.refreshCapture", "live.focus"})
        requests, inspected = [], []

        async def request(key, kind, timeout, **kwargs):
            requests.append(kind)
            return {"status": "dock" if kind == "live.openApp" else "restarting"}

        async def wait(predicate, timeout):
            if recovered and requests[-1] == "live.refreshCapture":
                f = s.ring.push(Frame(jpeg(), 1280, 831, s.clock.now() + 0.5))
                assert predicate(f)
                return f
            return None

        class Visual:
            async def decide(self, questions, *, images):
                inspected.append(images[0].seq)
                return [Answer("foreground", "predicate", probability=0.96)]

        s.request, s.ring.wait_for = request, wait
        agent = LiveAgent(s, FakeLiveBackend(), None, Visual())
        result = await agent._open_app("Dia", restore=True)
        assert requests == ["live.openApp", "live.refreshCapture"]
        assert inspected == ([2] if recovered else [])
        assert result["ok"] == recovered

    asyncio.run(run(True))
    asyncio.run(run(False))


def test_live_clarification_is_scoped_and_expires():
    from freefall.live.local import LocalLiveBackend
    from freefall.audio.stt import FakeSTT

    async def run():
        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT("Show me the"))
        b.cues_enabled = True
        contexts = []
        replies = iter([{"kind": "clarify"}, {"kind": "ignore"}, {"kind": "now", "followup": True}])

        async def completion(messages, **options):
            contexts.append(json.loads(messages[-1]["content"]))
            return {"choices": [{"message": {"content": json.dumps(next(replies))}}]}

        b._completion = completion
        await b._heard(bytes(96000))
        assert b.q.get_nowait().kind == "notice" and b.turn is None
        b.stt = FakeSTT("background audio")
        await b._heard(bytes(96000))
        assert b.q.empty()
        b.stt = FakeSTT("calendar")
        await b._heard(bytes(96000))
        event = b.q.get_nowait()
        assert event.kind == "transcript_in" and "Show me the" in event.text and "calendar" in event.text
        assert contexts[-1]["incomplete_request"] == "Show me the"
        assert not b.pending_question()
        b.clarification = ("expired", asyncio.get_running_loop().time() - 1)
        assert not b.pending_question()
        b.clarification = ("cancelled", asyncio.get_running_loop().time() + 15)
        b.stop_input()
        assert not b.pending_question()
        await b.close()

    asyncio.run(run())


def test_local_multistep_request_survives_pause_and_router_timeout(monkeypatch):
    from freefall.audio.stt import FakeSTT
    from freefall.live import cues
    from freefall.live.local import LocalLiveBackend

    request = "Pull up Linear and show the latest issues in wine-n-gear"

    async def run():
        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT(request))
        b.cues_enabled = True
        attempts = []

        async def route(backend, text, cue):
            attempts.append(text)
            if len(attempts) == 1:
                raise TimeoutError
            return {"kind": "now", "app": "Linear", "playback": False}

        monkeypatch.setattr(cues, "route", route)
        for chunk in (tone(1.2), silence(0.68), tone(2.0), silence(0.92)):
            for i in range(0, len(chunk), 1920):
                await b.send_audio(chunk[i:i+1920], 24000)
        await asyncio.gather(*b.jobs)
        assert attempts == [request, request]
        events = [b.q.get_nowait() for _ in range(b.q.qsize())]
        assert [e.text for e in events if e.kind == "transcript_in"] == [request]
        assert events[-1].args["app"] == "Linear"
        attempts.clear()
        await b._heard(bytes(200000), utterance_id=0)
        assert attempts == [request] and b.pending_question() == request
        assert b.q.get_nowait().kind == "notice" and b.q.empty()
        await b.close()

    asyncio.run(run())


def test_live_planner_uses_newest_filtered_frame_during_pacing_gap():
    from freefall.audio.stt import FakeSTT
    from freefall.live.agent import LiveAgent
    from freefall.live.local import LocalLiveBackend

    async def run():
        s, _ = local_session()
        received = []

        async def chat(messages, tools):
            received.append(messages[-1]["content"][0]["image_url"]["url"])
            return {"choices": [{"message": {"content": "Done"}}]}

        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT(""), chat=chat)
        LiveAgent(s, b, None, None)
        await b.send_frame(s.ring.newest())
        newest = s.ring.push(Frame(b"updated", 1280, 831, s.clock.now()))
        await b._run_turn()
        assert received == [newest.data_url()]
        await b.close()

    asyncio.run(run())


def test_offline_router_names_failed_service_and_never_replays_command(monkeypatch):
    import httpx
    from freefall.audio.stt import FakeSTT
    from freefall.live import cues
    from freefall.live.local import LocalLiveBackend

    async def run():
        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT("Open Calendar"))
        b.cues_enabled = True
        calls = []

        async def route(*args):
            calls.append(1)
            if len(calls) == 1:
                raise httpx.ConnectError("unreachable")
            return {"kind": "now", "app": "Calendar"}

        monkeypatch.setattr(cues, "route", route)
        await b._heard(bytes(96000))
        notice = b.q.get_nowait()
        assert notice.kind == "notice" and "Cannot reach qwen4" in notice.text
        assert len(calls) == 1 and b.q.empty() and b.turn is None
        await b._heard(bytes(96000))
        assert b.q.get_nowait().kind == "transcript_in" and b.q.empty()
        await b.close()

    asyncio.run(run())


def test_visual_loop_observes_before_opening_and_recovers_without_blind_typing():
    from freefall.audio.stt import FakeSTT
    from freefall.live.agent import LiveAgent
    from freefall.live.base import LiveEvent
    from freefall.live.local import LocalLiveBackend

    async def run():
        s, _ = local_session()
        s.mode = "drive"
        s.capabilities.update({"live.focus", "live.bindFrame"})
        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT(""))
        b.cues_enabled = True
        a = LiveAgent(s, b, None, None)
        dispatched, turns, requests = [], [], []
        b._start_turn = turns.append

        async def request(key, kind, timeout, **kwargs):
            requests.append(kind)
            if kind == "live.bindFrame":
                assert int(kwargs["seq"]) == b.planned_frame.seq
                return {"status": "ready"}
            assert kind == "live.prepareInput"
            return {"status": "no_focused_control"}

        async def dispatch(lines):
            dispatched.extend(lines)
            return [lines[0] + " (ok)"]

        async def fresh(predicate, timeout):
            f = s.ring.push(Frame(jpeg(), 1280, 831, s.clock.now() + 0.5))
            assert predicate(f)
            return f

        s.request, s.live_act = request, dispatch
        await a._on_event(LiveEvent("transcript_in", text="Show my project", final=True,
                                    args={"app": "Some old hint"}))
        assert not requests and turns == ["Show my project"] and b.frame is s.ring.newest()
        s.ring.wait_for = fresh
        b.planned_frame = b.frame
        blocked = await a.tool_act(['type "query"', "press enter"])
        assert blocked["replan"] and not dispatched and b.frame.seq > b.planned_frame.seq
        b.planned_frame = b.frame
        result = await a.tool_act(["press cmd+f", 'type "query"', "press enter"])
        assert result["ok"] and dispatched == ["press cmd+f"]
        assert b.frame.seq > b.planned_frame.seq
        await b.close()

    asyncio.run(run())


def test_visual_loop_rejects_premature_completion_and_skips_batched_actions():
    from freefall.audio.stt import FakeSTT
    from freefall.live.local import LocalLiveBackend

    async def run():
        executed, prompts = [], []
        action = {"id": "first", "function": {"name": "act", "arguments": "{}"}}
        replies = iter([{"tool_calls": [action, dict(action, id="obsolete")]},
                        {"content": "Finished"}, {"tool_calls": [dict(action, id="next")]},
                        {"content": "Verified"}])

        async def chat(messages, tools):
            prompts.append(messages)
            return {"choices": [{"message": next(replies)}]}

        async def call(c):
            executed.append(c["function"]["name"])
            if executed[-1] == "check":
                return {"ok": True, "probability": 0.1 if len(executed) == 2 else 0.96}
            return {"ok": True}

        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT(""), chat=chat)
        b.visual_loop = True
        b.history.append({"role": "user", "content": "Show the newest issues"})
        b._call = call
        await b._run_turn()
        assert executed == ["act", "check", "act", "check"]
        assert "unverified" in str(prompts[2])
        events = [b.q.get_nowait() for _ in range(b.q.qsize())]
        assert [e.text for e in events if e.kind == "transcript_out"] == ["Verified"]
        await b.close()

    asyncio.run(run())


def test_visual_loop_abandons_action_if_screen_changed_during_inference():
    from freefall.audio.stt import FakeSTT
    from freefall.live.agent import LiveAgent
    from freefall.live.local import LocalLiveBackend

    async def run():
        s, _ = local_session()
        s.mode = "drive"
        s.capabilities.add("live.bindFrame")
        b = LocalLiveBackend("custom:qwen4", Config(), stt=FakeSTT(""))
        a = LiveAgent(s, b, None, None)
        b.planned_frame = s.ring.newest()
        changed = BytesIO()
        Image.new("RGB", (100, 100), "black").save(changed, "JPEG")
        s.ring.push(Frame(changed.getvalue(), 100, 100, s.clock.now()))

        async def refresh(predicate, timeout):
            return s.ring.push(Frame(changed.getvalue(), 100, 100, s.clock.now() + 0.5))

        async def forbidden(*args, **kwargs):
            raise AssertionError("stale action reached the executor")

        s.ring.wait_for = refresh
        s.request = s.live_act = forbidden
        for _ in range(2):
            result = await a.tool_act(["press return"])
            assert result["replan"] and result["error"] == "screen_changed"
        assert (await a.tool_act(["press return"]))["terminal"]
        await b.close()

    asyncio.run(run())

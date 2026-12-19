"""Live observer: offline tests with synthetic media, a replay and a local fake server."""
import asyncio
import base64
import io
import json
import itertools
import math
import runpy
import threading
import wave
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from live_fixtures import FakeClock

from freefall.live import contracts as c
from freefall.live import observer as ob
from freefall.live.observer import LoopbackTransport, Observer, ObserverError, ReplayTransport, Reply

JPEG = b"\xff\xd8synthetic"
RED, BLUE = Reply("red", 0.9), Reply("Blue.<|tts_eos|>", 0.9)


def head(source, seq, start, end=None, session="s_1"):
    return c.Header(session=session, source=source, seq=seq, span=c.Span(start_us=start, end_us=end or start),
                    uncertainty_us=1000, basis=c.Basis.SYNTHETIC, received_us=end or start)


def frame(seq, at, **kw):
    return c.FrameRef(header=head(c.Source.SCREEN, seq, at, **kw), width=64, height=64, display_id=1,
                      geometry_rev=0, target_rev=0)


def chunk(seq, at, first, samples=1600, rate=16_000, source=c.Source.MIC):
    ref = c.AudioRef(header=head(source, seq, at, at + samples * 1_000_000 // rate), rate=rate,
                     first_sample=first, samples=samples)
    return ref, bytes([seq % 250, 0]) * samples


def make(replies, clock=None, transport=None, **kw):
    kw.setdefault("memory_short", lambda: False)
    transport = transport or ReplayTransport(replies)
    return Observer(transport, clock or FakeClock(), "s_1", "What colour?", ["red", "blue"], **kw), transport


async def settle(obs):
    while obs._tasks:
        await asyncio.sleep(0)


def drain(obs):
    return [obs._out.get_nowait() for _ in range(obs._out.qsize())]


def speak(obs, count, start_seq=0, at=0, first=0, **kw):
    for i in range(count):
        ref, pcm = chunk(start_seq + i, at + i * 100_000, first + i * kw.get("samples", 1600), **kw)
        assert obs.offer_audio(ref, pcm)


def test_needs_both_settings_and_an_explicit_audio_source():
    args = ("http://127.0.0.1:1", "m", FakeClock(), "s_1", "?", ["red"])
    for settings in ({}, {c.OBSERVER: True}, {c.TIMELINE: True}, {c.OBSERVER: "true", c.TIMELINE: True}):
        assert ob.create(settings, *args) is None
    assert isinstance(ob.create({c.OBSERVER: True, c.TIMELINE: True}, *args), Observer)

    async def go():
        silent, _ = make([])
        assert not silent.offer_audio(*chunk(0, 0, 0))
        mic, _ = make([], audio=c.Source.MIC)
        assert not mic.offer_audio(*chunk(0, 0, 0, source=c.Source.PLAYBACK))
        assert mic.offer_audio(*chunk(0, 0, 0))

    asyncio.run(go())
    with pytest.raises(ValueError):
        make([], audio=c.Source.SPEECH)


@pytest.mark.parametrize("choices", [[], ["unknown"], ["Unknown."], ["yes", "Yes."], ["..."], ["a" * 61],
                                     ["two\nlines"], [""], list("abcdefghijklmnopq")])
def test_answers_are_a_short_closed_list(choices):
    with pytest.raises(ValueError):
        Observer(ReplayTransport([]), FakeClock(), "s_1", "?", choices)


def test_answers_may_end_in_a_period():
    async def go():
        obs = Observer(ReplayTransport([Reply("a.m.", 0.9), Reply("P.M", 0.9)]), FakeClock(), "s_1", "?",
                       ["a.m.", "p.m."], memory_short=lambda: False)
        for i in range(2):
            obs.offer_frame(frame(i, i * 1_000_000), JPEG)
            await settle(obs)
        assert [x.value for x in drain(obs)] == ["a.m.", "p.m."]

    asyncio.run(go())


def test_observers_in_one_session_can_share_a_counter():
    async def go():
        numbers = itertools.count(1)
        got = []
        for _ in range(2):
            obs, _ = make([RED], numbers=numbers)
            obs.offer_frame(frame(1, 0), JPEG)
            await settle(obs)
            got += drain(obs)
        assert [x.header.id for x in got] == ["observer:1", "observer:2"]

    asyncio.run(go())


def test_window_keeps_sources_timing_and_expires():
    async def go():
        clock = FakeClock(1_200_000)
        obs, replay = make([BLUE], clock, audio=c.Source.MIC, ttl_us=3_000_000)
        assert obs.offer_frame(frame(5, 300_000), JPEG)
        speak(obs, 10)
        await settle(obs)
        [got] = drain(obs)
        assert got.value == "blue" and got.confidence == 0.9
        assert got.header.source is c.Source.OBSERVER and got.header.id == "observer:1"
        assert (got.header.span.start_us, got.header.span.end_us) == (0, 1_000_000)
        assert got.header.basis is c.Basis.SYNTHETIC and got.header.received_us == 1_200_000
        assert got.source_ids == ("screen:5", *(f"mic:{i:x}" for i in range(10)))
        assert got.expires_us == 4_000_000
        assert len(replay.windows[0].pcm) == 32_000
        assert c.load_event(c.dump_event(got)) == got
        assert "synthetic" not in repr(replay.windows[0]).replace("basis=<Basis.SYNTHETIC: 'synthetic'>", "")

    asyncio.run(go())


def test_chunks_are_split_at_the_second_and_playback_is_resampled():
    async def go():
        obs, replay = make([RED, RED], audio=c.Source.PLAYBACK)
        obs.offer_frame(frame(1, 500_000), JPEG)
        # 24 kHz in 700 ms chunks: the second one straddles the boundary.
        for i in range(3):
            obs.offer_audio(*chunk(i, i * 700_000, i * 16_800, 16_800, 24_000, c.Source.PLAYBACK))
            obs.offer_frame(frame(2 + i, 900_000 + i * 700_000), JPEG)
            await settle(obs)
        assert [(w.span.start_us, w.span.end_us) for w in replay.windows] == [(0, 1_000_000), (1_000_000, 2_000_000)]
        assert all(len(w.pcm) == 32_000 for w in replay.windows)
        assert replay.windows[0].source_ids[1:] == ("playback:0", "playback:1")
        assert replay.windows[1].source_ids[1:] == ("playback:1", "playback:2")

    asyncio.run(go())


def test_many_small_chunks_stay_within_the_contract():
    async def go():
        obs, _ = make([RED], audio=c.Source.MIC)
        obs.offer_frame(frame(1, 0), JPEG)
        for i in range(100):
            obs.offer_audio(*chunk(i, i * 10_000, i * 160, 160))
        await settle(obs)
        [got] = drain(obs)
        assert len(got.source_ids) == 64 and got.source_ids[-1] == "mic:63"

    asyncio.run(go())


def test_lost_audio_is_reported_and_never_joined():
    async def go():
        obs, replay = make([RED], audio=c.Source.MIC)
        obs.offer_frame(frame(1, 0), JPEG)
        speak(obs, 5)
        speak(obs, 10, start_seq=7, at=700_000)  # 5 and 6 never arrived
        obs.offer_frame(frame(2, 1_650_000), JPEG)
        await settle(obs)
        loss = drain(obs)[0]
        assert isinstance(loss, c.Loss) and loss.reason is c.LossReason.SEQUENCE_GAP
        assert loss.source is c.Source.OBSERVER and (loss.span.start_us, loss.span.end_us) == (0, 700_000)
        assert all(w.pcm[0] >= 7 for w in replay.windows)
        assert not obs.offer_audio(*chunk(3, 300_000, 4800))  # late duplicate
        speak(obs, 2, start_seq=17, at=1_700_000)  # right number, but the sample count restarted
        obs.offer_audio(*chunk(19, 5_000_000, 3200))  # clock jump
        reasons = [x.reason for x in drain(obs) if isinstance(x, c.Loss)]
        assert reasons == [c.LossReason.DISCONTINUITY] * 2

    asyncio.run(go())


@pytest.mark.parametrize("seq, at, first, reason", [
    (11, 1_100_000, 17_600, c.LossReason.SEQUENCE_GAP),  # one chunk missing
    (11, 4_000_000, 17_600, c.LossReason.SEQUENCE_GAP),
    (10, 1_000_000, 0, c.LossReason.DISCONTINUITY),  # the sample count restarted
    (10, 4_000_000, 16_000, c.LossReason.DISCONTINUITY),  # clock jump
])
def test_audio_lost_between_two_windows_is_reported(seq, at, first, reason):
    async def go():
        obs, _ = make([RED, RED], audio=c.Source.MIC)
        obs.offer_frame(frame(1, 0), JPEG)
        speak(obs, 10)
        await settle(obs)
        obs.offer_frame(frame(2, at), JPEG)
        speak(obs, 10, start_seq=seq, at=at, first=first)
        await settle(obs)
        one, loss, two = drain(obs)
        assert loss == c.Loss(session="s_1", source=c.Source.OBSERVER, span=c.Span(start_us=1_000_000, end_us=at),
                              count=1, reason=reason)
        assert isinstance(one, c.Evidence) and two.header.span.start_us == at

    asyncio.run(go())


def test_audio_skipped_by_a_pause_is_not_a_loss():
    async def go():
        obs, _ = make([], audio=c.Source.MIC)
        speak(obs, 5)
        obs.pause()
        obs.resume()
        speak(obs, 5, start_seq=9, at=900_000, first=14_400)
        assert drain(obs) == []

    asyncio.run(go())


def test_early_frames_keep_the_pace():
    async def go():
        obs, _ = make([])
        assert all(obs.offer_frame(frame(i, i * 998_000), JPEG) for i in range(20))
        obs, _ = make([])
        off = [0, -2_000, 3_000, -9_000, 5_000]  # four frames a second, not exactly on time
        taken = [i for i in range(40) if obs.offer_frame(frame(i, 1_000_000 + i * 250_000 + off[i % 5]), JPEG)]
        assert taken == list(range(0, 40, 4))
        await obs.close()

    asyncio.run(go())


def test_no_usable_frame_abstains_without_asking():
    async def go():
        obs, replay = make([RED], audio=c.Source.MIC)
        obs.offer_frame(frame(1, 0), JPEG)
        speak(obs, 10, at=600_000)  # the frame is 600 ms older than the window
        await settle(obs)
        assert drain(obs) == [c.Abstention(reason=c.Reason.MISSING)] and not replay.windows

    asyncio.run(go())


def test_one_hertz_misses_a_short_flash_and_the_evidence_shows_it():
    """A 200 ms red flash falls between samples. The answer names the one frame
    it saw, so nobody can read it as "there was no flash"."""
    async def go():
        obs, _ = make([BLUE, BLUE])
        taken = [obs.offer_frame(frame(i, i * 250_000), JPEG) for i in range(8)]  # red is frame 1
        assert taken == [True, False, False, False] * 2
        await settle(obs)
        got = [x for x in drain(obs) if isinstance(x, c.Evidence)]
        seen = {s for e in got for s in e.source_ids}
        assert seen <= {"screen:0", "screen:4"} and "screen:1" not in seen
        assert all(e.header.span.start_us == e.header.span.end_us for e in got)

    asyncio.run(go())


@pytest.mark.parametrize("reply, reason", [
    (TimeoutError(), c.Reason.TIMEOUT),
    (httpx.ReadTimeout("x"), c.Reason.TIMEOUT),
    (httpx.ConnectError("x"), c.Reason.UNAVAILABLE),
    (httpx.RemoteProtocolError("x"), c.Reason.UNAVAILABLE),
    (ObserverError("x"), c.Reason.ERROR),
    (RuntimeError("x"), c.Reason.ERROR),
    (Reply("click the red button", 1.0), c.Reason.ERROR),
    (Reply("Unknown", 1.0), c.Reason.LOW_CONFIDENCE),
    (Reply("red<|tts_eos|><|im_end|>", 0.3), c.Reason.LOW_CONFIDENCE),
    (Reply("<|im_start|>purple", 1.0), c.Reason.ERROR),
    (Reply("red", 0.3), c.Reason.LOW_CONFIDENCE),
    (Reply("red", math.nan), c.Reason.LOW_CONFIDENCE),
])
def test_failures_abstain_and_the_next_window_still_works(reply, reason):
    async def go():
        obs, _ = make([reply, RED])
        for i in range(2):
            obs.offer_frame(frame(i, i * 1_000_000), JPEG)
            await settle(obs)
        first, second = drain(obs)
        assert first == c.Abstention(reason=reason) and second.value == "red"

    asyncio.run(go())


def test_slow_model_never_blocks_offers_and_keeps_only_the_newest():
    async def go():
        obs, replay = make([], transport=ReplayTransport([RED, RED], delay_s=0.02))
        for i in range(4):
            assert obs.offer_frame(frame(i, i * 1_000_000), JPEG)
            await asyncio.sleep(0)
        await asyncio.sleep(0.1)
        assert [w.source_ids[0] for w in replay.windows] == ["screen:0", "screen:3"]
        got = drain(obs)
        assert [x.span.start_us for x in got if isinstance(x, c.Loss)] == [1_000_000, 2_000_000]
        assert all(x.reason is c.LossReason.QUEUE_FULL for x in got if isinstance(x, c.Loss))

        obs, _ = make([], transport=ReplayTransport([RED], delay_s=5), timeout_s=0.01)
        obs.offer_frame(frame(0, 0), JPEG)
        await asyncio.sleep(0.05)
        assert drain(obs) == [c.Abstention(reason=c.Reason.TIMEOUT)]

    asyncio.run(go())


def test_late_answers_and_short_memory_abstain():
    async def go():
        clock = FakeClock()
        obs, _ = make([], clock, ReplayTransport([RED], delay_s=0.01), ttl_us=1000)
        obs.offer_frame(frame(0, 0), JPEG)
        await asyncio.sleep(0)
        clock.advance(1000)
        await settle(obs)
        assert drain(obs) == [c.Abstention(reason=c.Reason.EXPIRED)]
        obs, replay = make([RED], memory_short=lambda: True)
        obs.offer_frame(frame(0, 0), JPEG)
        await settle(obs)
        assert drain(obs) == [c.Abstention(reason=c.Reason.UNAVAILABLE)] and not replay.windows

    asyncio.run(go())
    assert ob.memory_is_short() in (True, False)


def test_foreign_stale_and_bad_media_are_refused():
    async def go():
        obs, _ = make([RED])
        assert not obs.offer_frame(frame(1, 0, session="s_2"), JPEG)
        assert not obs.offer_frame(frame(1, 0), b"GIF89a")
        assert not obs.offer_frame(frame(1, 0), b"\xff\xd8" + bytes(ob.MAX_JPEG))
        assert obs.offer_frame(frame(1, 0), JPEG)
        assert not obs.offer_frame(frame(1, 2_000_000), JPEG)
        mic, _ = make([], audio=c.Source.MIC)
        ref, pcm = chunk(0, 0, 0)
        assert not mic.offer_audio(ref, pcm[:-2])

    asyncio.run(go())


def test_pause_forgets_media_and_close_ends_the_stream():
    async def go():
        obs, replay = make([], transport=ReplayTransport([RED, BLUE], delay_s=0.01), audio=c.Source.MIC)
        obs.offer_frame(frame(0, 0), JPEG)
        speak(obs, 15)
        await asyncio.sleep(0)
        obs.pause()
        assert not obs._frames and obs._partial is None and obs._pending is None and obs._out.empty()
        assert not obs.offer_frame(frame(1, 1_900_000), JPEG)
        obs.resume()
        assert obs.offer_frame(frame(2, 2_000_000), JPEG)
        speak(obs, 10, start_seq=20, at=2_000_000, first=32_000)
        await asyncio.sleep(0.05)
        [got] = drain(obs)  # only the answer about media offered after the pause
        assert got.source_ids[0] == "screen:2"

        obs.offer_frame(frame(3, 3_000_000), JPEG)
        speak(obs, 10, start_seq=30, at=3_000_000, first=48_000)
        reader = asyncio.create_task(anext(obs.observations(), "ended"))
        await asyncio.sleep(0)
        await obs.close()
        await obs.close()
        assert await asyncio.wait_for(reader, 1) == "ended"
        assert replay.closed and not obs._tasks and not obs.offer_frame(frame(4, 4_000_000), JPEG)
        assert [x async for x in obs.observations()] == []

    asyncio.run(go())


def test_unread_answers_are_bounded():
    async def go():
        obs, _ = make([RED] * 50)
        for i in range(50):
            obs.offer_frame(frame(i, i * 1_000_000), JPEG)
            await settle(obs)
        got = drain(obs)
        assert len(got) == 32 and got[-1].source_ids == ("screen:31",)

    asyncio.run(go())


# ------------------------------------------------------------ loopback server
@contextmanager
def server(status=200, body=b"{}", headers=(), hang_up=False):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            if hang_up:
                self.connection.close()
                return
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST

        def log_message(self, *args):
            pass

        def handle_error(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.handle_error = lambda *args: None
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}", seen
    finally:
        srv.shutdown()
        srv.server_close()


def chat(text="red", logprobs=(-0.1, -0.1)):
    return json.dumps({"choices": [{"message": {"content": text}, "logprobs": {
        "content": [{"logprob": p} for p in logprobs]}}]}).encode()


def ask(url, pcm=b"\1\0" * 16_000):
    window = ob.Window(c.Span(start_us=0, end_us=1), 0, c.Basis.SYNTHETIC, ("screen:1",), JPEG, pcm)

    async def go():
        transport = LoopbackTransport(url, "m")
        try:
            return await transport.ask(window, "sys", "What colour?")
        finally:
            await transport.close()

    return asyncio.run(go())


def test_loopback_request_carries_media_inline_and_no_tools():
    with server(body=chat()) as (url, seen):
        reply = ask(url)
    assert reply.text == "red" and reply.confidence == pytest.approx(math.exp(-0.2))
    path, body = seen[0]
    assert path == "/v1/chat/completions" and body["model"] == "m" and "tools" not in body
    image, audio, text = body["messages"][1]["content"]
    assert base64.b64decode(image["image_url"]["url"].partition(",")[2]) == JPEG
    with wave.open(io.BytesIO(base64.b64decode(audio["input_audio"]["data"]))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (16_000, 1, 16_000)
    assert text["text"] == "What colour?"


def test_redirects_are_refused_and_not_followed():
    with server(body=chat()) as (other, reached):
        with server(307, headers=[("Location", other + "/v1/chat/completions")]) as (url, _):
            with pytest.raises(ObserverError):
                ask(url)
        assert not reached


@pytest.mark.parametrize("body", [
    b"", b"not json", b"[]", b"{}", b'{"choices": []}', chat(text=None), chat(logprobs=()),
    chat(logprobs=("x",)), chat().replace(b"-0.1", b"NaN"), b'{"choices":[{"message":{"content":"red"}}]}',
    b" " * (ob.MAX_REPLY + 1),
])
def test_malformed_replies_raise_without_quoting(body):
    with server(body=body) as (url, _):
        with pytest.raises(ObserverError) as err:
            ask(url)
    assert "red" not in str(err.value)


def test_disconnect_and_absent_server():
    with server(hang_up=True) as (url, _):
        with pytest.raises(httpx.TransportError):
            ask(url)
    with pytest.raises(httpx.ConnectError):
        ask(url)


@pytest.mark.parametrize("url", ["http://example.com", "https://127.0.0.1:1", "http://127.0.0.1.example.com",
                                 "http://127.0.0.1@example.com", "ftp://127.0.0.1", "127.0.0.1:80", ""])
def test_only_loopback_http_is_accepted(url):
    with pytest.raises(ValueError):
        LoopbackTransport(url, "m")


# -------------------------------------------------------------- trial script
def test_trial_scores_show_which_kind_of_window_was_dropped():
    score = runpy.run_path(str(Path(__file__).parents[1] / "scripts/live_observer/measure.py"))["score"]
    shown = ["tone", "silence", "tone", "silence"]
    got = [(0, c.Abstention(reason=c.Reason.LOW_CONFIDENCE))] * 2
    for i in (0, 2):
        end = (i + 1) * 1_000_000
        got.append((end + 200_000, c.Evidence(header=head(c.Source.OBSERVER, i, end - 1_000_000, end), value="tone",
                                              source_ids=("screen:1",), confidence=0.9, expires_us=end + 3_000_000)))
    result = score(got, shown, lambda e: shown[e.header.span.end_us // 1_000_000 - 1])
    assert result["by_class"] == {"silence": {"shown": 2, "answered": 0, "right": 0, "dropped": 2},
                                  "tone": {"shown": 2, "answered": 2, "right": 2, "dropped": 0}}

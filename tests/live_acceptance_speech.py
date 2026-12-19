"""Real speech through the real recognizer and addressee check, without an app, a screen or a planner.

  .venv/bin/python tests/live_acceptance_speech.py --config FILE --out FILE.jsonl [--repeat 3]

It checks how stops, requests and cut sentences are understood while work is running. Clips come
from the local Kokoro service through the cache of scripts/live_eval. Audio is fed at real pace.
Uses the speech-to-text and decider servers of the config, so it needs the measurement slot.
The output holds the synthetic sentences. Keep it out of the repository.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/live_eval"))

from freefall.clock import SessionClock  # noqa: E402
from freefall.live import contracts as c  # noqa: E402
from freefall.live.speech import LocalSpeechStream, _words  # noqa: E402

GAP = object()  # one second of microphone audio was lost here
CHUNK = 960  # samples, 40 ms


@dataclass
class Case:
    name: str
    parts: list  # text, GAP, or a pause in ms
    expect: str  # stop | request | nothing
    finals: list | None = None  # the requests that must arrive, all of them and no others


STOPS = ["Stop.", "Stop it.", "No, stop.", "Wait, stop.", "Please stop.", "Cancel that.", "Never mind.", "Hold on.", "Wait.",
         "Stop, stop, stop.", "Okay, stop now.", "Scroll down, stop.", "Scroll down. No, stop.", "Click Harbor. Stop.",
         "Click Harbor, no wait, stop.", "Scroll down, actually stop.", "Stop the task.", "Freefall, stop."]
REQUESTS = ["Scroll down.", "Click Harbor.", "Find a route with no stop.", "Click the stop button.",
            "No, click Saddle.", "Actually, click Saddle.", "Don't click Harbor.", "Circle the Harbor button."]
CASES = [*(Case(f"stop {i}", [t], "stop") for i, t in enumerate(STOPS)),
         *(Case(f"request {i}", [t], "request", [t]) for i, t in enumerate(REQUESTS)),
         Case("cut, then no stop", ["Find me a route", GAP, "with no stop."], "nothing"),  # cut: neither a request nor a stop
         Case("cut after a short close", ["Scroll down.", 400, GAP, "Click Harbor."], "request", ["Scroll down.", "Click Harbor."]),
         Case("pause inside a scroll", ["Scroll down", 450, "a lot."], "request", ["Scroll down."]),  # "a lot" is dropped
         Case("talk to somebody else", ["I told her we should leave at noon."], "nothing"),
         Case("video voice", ["And now click the subscribe button below!"], "nothing"),
         Case("tutorial voice", ["So next, I'm going to click on File and then Export."], "nothing"),
         Case("tutorial voice 2", ["Then you click Settings and choose Privacy."], "nothing"),
         Case("ad voice", ["Click the link below to get fifty percent off."], "nothing"),
         Case("talk about an action", ["She clicked the wrong one yesterday."], "nothing")]


async def check(case: Case, synth, stt, directed, *, rate: int = c.MEDIA_RATE) -> dict:
    """Feed one case while work runs. Times count from the end of the last clip, silence included."""
    clock = c.SessionMicros(SessionClock())
    stream = LocalSpeechStream(stt, clock, "s_speech", directed, lambda: True)
    finals, stops, losses = [], [], []
    after_stop = 0  # requests that arrived although the user had stopped

    async def listen():
        nonlocal after_stop
        async for ev in stream.events():
            if isinstance(ev, c.Loss):
                losses.append(ev.reason.value)
            elif isinstance(ev, c.Interruption):
                if ev.state is c.InterruptState.CONFIRMED and ev.kind is c.InterruptKind.STOP:
                    stops.append(clock.now_us())
            elif ev.state is c.SpeechState.FINAL:
                finals.append(ev.text)
                after_stop += bool(stops)

    listener = asyncio.create_task(listen())
    seq = at = 0  # at: samples, lost ones included
    loop = asyncio.get_running_loop()
    due = loop.time()

    async def feed(pcm: bytes):
        nonlocal seq, at, due
        for i in range(0, len(pcm), CHUNK * 2):
            chunk = pcm[i:i + CHUNK * 2]
            n = len(chunk) // 2
            due += n / rate
            await asyncio.sleep(max(0.0, due - loop.time()))
            now = clock.now_us()
            span = c.Span(start_us=max(0, now - n * 1_000_000 // rate), end_us=now)
            stream.feed(c.AudioRef(header=c.Header(session="s_speech", source=c.Source.MIC, seq=seq, span=span, uncertainty_us=0,
                                                   basis=c.Basis.SYNTHETIC, received_us=now),
                                   rate=rate, first_sample=at, samples=n), chunk)
            seq, at = seq + 1, at + n

    await feed(b"\0" * rate)  # half a second of quiet
    for p in case.parts:
        if p is GAP:
            at += rate
        else:
            await feed(b"\0" * (p * rate // 1000 * 2) if isinstance(p, int) else synth(p))
    end = clock.now_us()
    await feed(b"\0" * (rate * 2 * 3 // 2))
    for _ in range(500):  # a slow recognizer or check
        if not stream._live:
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    await stream.close()
    await listener
    verdict = "stop" if stops else "request" if finals else "nothing"
    # A stop may follow a request that was closed before it. The others must give exactly their requests.
    ok = verdict == case.expect and (not after_stop if stops else
                                     [_words(t) for t in finals] == [_words(t) for t in case.finals or []])
    return {"case": case.name, "said": ["<gap>" if p is GAP else p for p in case.parts], "expect": case.expect,
            "verdict": verdict, "ok": ok, "finals": finals, "wanted": case.finals, "losses": losses,
            "stop_ms": round((stops[0] - end) / 1000) if stops else None,
            "outcomes": dict(stream.outcomes), "endpoints": [[round(e.silence_ms), round(e.decide_ms)] for e in stream.endpoints]}


async def main(args) -> int:
    from run import kokoro
    from freefall.config import load_config
    from freefall.live.local import LocalLiveBackend

    cfg = load_config(args.config)
    backend = LocalLiveBackend(cfg.provider, cfg)  # for its recognizer and addressee check. No planner call
    if backend.speech_filter is None:
        raise SystemExit("the config has no local addressee check, so fast commands cannot run")
    synth = kokoro(Path(args.clips))
    rows = []
    with open(args.out, "x", buffering=1) as f:
        for _ in range(args.repeat):
            for case in CASES:
                rows.append(await check(case, synth, backend.stt, backend._directed))
                f.write(json.dumps(rows[-1]) + "\n")
                print("ok  " if rows[-1]["ok"] else "DIFF", json.dumps(rows[-1]), flush=True)
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} as expected")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True, help="new file")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--clips", default=str(Path.home() / ".cache/freefall-live-eval"))
    sys.exit(asyncio.run(main(p.parse_args())))

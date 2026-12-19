"""Read-only trials of the Live observer against a running model server.

All media is synthetic: colored panels and tones. Nothing is captured, no input
is sent, and only numbers are printed. Run it from Freefall's own environment:

    .venv/bin/python scripts/live_observer/measure.py --model MODEL --frames-only --pid PID

The key is read from ATOMIC_API_KEY, if the server needs one. It is not printed.
"""
from __future__ import annotations

import argparse
import array
import asyncio
import collections
import io
import json
import math
import os
import random
import re
import statistics
import subprocess
import time

import httpx
from PIL import Image, ImageDraw

from freefall.live import contracts as c
from freefall.live.observer import LoopbackTransport, Observer, ObserverError

KEY = os.environ.get("ATOMIC_API_KEY")
COLORS = {"red": "#d02020", "blue": "#2040d0", "green": "#20a040", "yellow": "#e8d020"}
PANEL = "What color is the large square?"


class Clock:
    def __init__(self):
        self.t0 = time.monotonic()

    def now_us(self):
        return int((time.monotonic() - self.t0) * 1e6)


def panel(color):
    image = Image.new("RGB", (1280, 800), "#f0f0f0")
    draw = ImageDraw.Draw(image)
    draw.rectangle((440, 200, 840, 600), fill=COLORS[color])
    draw.text((40, 40), "Synthetic test window", fill="black")
    out = io.BytesIO()
    image.save(out, "JPEG", quality=70)
    return out.getvalue()


def tone(on, samples=2400, rate=24_000):
    return array.array("h", (int(9000 * math.sin(2 * math.pi * 880 * i / rate)) if on else 0
                             for i in range(samples))).tobytes()


def header(source, seq, start, end=None):
    end = start if end is None else end
    return c.Header(session="s_measure", source=source, seq=seq, span=c.Span(start_us=start, end_us=end),
                    uncertainty_us=1000, basis=c.Basis.SYNTHETIC, received_us=end)


def p(values, q):
    return round(sorted(values)[min(len(values) - 1, int(len(values) * q))], 1) if values else None


async def trial(args, question, choices, seconds, frame_at, *, fps=1, sound_at=None):
    """Play `seconds` of media in real time. Returns [(frame number, span, observation)]."""
    clock = Clock()
    obs = Observer(LoopbackTransport(args.url, args.model, KEY), clock, "s_measure", question, choices,
                   audio=c.Source.PLAYBACK if sound_at else None, timeout_s=args.timeout)
    got = []

    async def read():
        async for item in obs.observations():
            got.append((clock.now_us(), item))

    reader = asyncio.create_task(read())
    jpegs = {name: panel(name) for name in COLORS}
    pcm = {on: tone(on) for on in (True, False)}
    events = [(int((n + 0.5) / fps * 1e6), "frame", n) for n in range(seconds * fps)]
    if sound_at:
        events += [((n + 1) * 100_000, "audio", n) for n in range(seconds * 10)]
    for at, kind, n in sorted(events):
        await asyncio.sleep(max(0, (at - clock.now_us()) / 1e6))
        if kind == "frame":
            ref = c.FrameRef(header=header(c.Source.SCREEN, n, at), width=1280, height=800, display_id=1,
                             geometry_rev=0, target_rev=0)
            obs.offer_frame(ref, jpegs[frame_at(at)])
        else:
            start = at - 100_000
            ref = c.AudioRef(header=header(c.Source.PLAYBACK, n, start, at), rate=24_000, first_sample=n * 2400,
                             samples=2400)
            obs.offer_audio(ref, pcm[sound_at(start)])
    await asyncio.sleep(args.timeout + 0.2)
    await obs.close()
    await reader
    return got


def score(got, seconds, truth):
    """truth(observation) is the right answer for what the observer was shown."""
    evidence = [(at, e) for at, e in got if isinstance(e, c.Evidence)]
    right = sum(e.value == truth(e) for _, e in evidence)
    latency = [(at - e.header.span.end_us) / 1000 for at, e in evidence]
    other = collections.Counter(f"{type(e).__name__}:{e.reason}" for _, e in got if not isinstance(e, c.Evidence))
    return {"windows": seconds, "answered": len(evidence), "right": right, "wrong": len(evidence) - right,
            "not_answered": dict(other), "first_observation_ms": p(latency[:1], 0),
            "latency_p50_ms": p(latency, 0.5), "latency_p95_ms": p(latency, 0.95),
            "confidence_min": round(min((e.confidence for _, e in evidence), default=0), 3)}


def frame_us(e, fps=1):
    return int((int(e.source_ids[0].split(":")[1], 16) + 0.5) / fps * 1e6)


async def planner_ms(args, count=10):
    times = []
    headers = {"Authorization": f"Bearer {KEY}"} if KEY else None
    async with httpx.AsyncClient(base_url=args.url, headers=headers, trust_env=False, timeout=60) as http:
        for n in range(count):
            t = time.monotonic()
            r = await http.post("/chat/completions", json={
                "model": args.planner_model, "temperature": 0, "max_tokens": 48,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": f"Trial {n}. List eight fruits."}]})
            r.raise_for_status()
            times.append((time.monotonic() - t) * 1000)
    return {"p50_ms": p(times, 0.5), "p95_ms": p(times, 0.95), "mean_ms": round(statistics.mean(times), 1)}


def footprint(pid):
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    return {key: m.group(1) for key in ("phys_footprint", "phys_footprint_peak")
            if (m := re.search(rf"{key}:\s*(.+)", out))}


async def main(args):
    rng = random.Random(7)
    n = args.seconds
    result = {"model": args.model.rsplit("/", 1)[-1]}
    started = time.monotonic()
    transport = LoopbackTransport(args.url, args.model, KEY)
    while True:
        try:
            await asyncio.wait_for(transport.check_local(), 5)
            break
        except (httpx.TransportError, TimeoutError, ObserverError) as err:
            if time.monotonic() - started > 300:
                raise SystemExit(f"the model was not ready after 300 s: {err}") from None
        await asyncio.sleep(0.25)
    if args.planner_model:  # a cloud planner would cost money and measure nothing
        planner = LoopbackTransport(args.url, args.planner_model, KEY)
        await planner.check_local()
        await planner.close()
    await transport.close()
    # Counts from when this script started: start it together with the server.
    result["wait_until_ready_s"] = round(time.monotonic() - started, 1)

    result["first_request"] = score(await trial(args, PANEL, list(COLORS), 1, lambda us: "red"), 1, lambda e: "red")

    colors = [rng.choice(list(COLORS)) for _ in range(n)]
    result["color"] = score(await trial(args, PANEL, list(COLORS), n, lambda us: colors[us // 1_000_000]), n,
                            lambda e: colors[frame_us(e) // 1_000_000])

    if not args.frames_only:
        sounds = [rng.random() < 0.5 for _ in range(n)]
        result["sound"] = score(
            await trial(args, "Does the audio contain a tone, or is it silence?", ["tone", "silence"], n,
                        lambda us: "blue", sound_at=lambda us: sounds[us // 1_000_000]), n,
            lambda e: "tone" if sounds[e.header.span.end_us // 1_000_000 - 1] else "silence")

    flashes = [s * 1_000_000 + rng.randrange(800_000) for s in range(n)]
    red = lambda us: any(f <= us < f + 200_000 for f in flashes)  # noqa: E731
    got = await trial(args, PANEL, list(COLORS), n, lambda us: "red" if red(us) else "blue", fps=4)
    result["flash_200ms"] = score(got, n, lambda e: "red" if red(frame_us(e, 4)) else "blue")
    result["flash_200ms"]["flashes_seen"] = sum(isinstance(e, c.Evidence) and e.value == "red" for _, e in got)

    if args.pid:
        result["server_memory"] = footprint(args.pid)
    print(json.dumps(result, indent=2), flush=True)  # before the planner, which may fail
    if args.planner_model:
        alone = await planner_ms(args)
        busy = asyncio.create_task(trial(args, PANEL, list(COLORS), 600, lambda us: "red"))
        await asyncio.sleep(2)
        try:
            shared = await planner_ms(args)
        finally:
            busy.cancel()
            await asyncio.gather(busy, return_exceptions=True)
        print(json.dumps({"planner": {"alone": alone, "with_observer": shared}}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:1339/v1")
    ap.add_argument("--model", required=True, help="its name in the server's /v1/models")
    ap.add_argument("--frames-only", action="store_true", help="skip the sound trial, for a model without audio")
    ap.add_argument("--pid", type=int, help="model server process, to read its peak memory")
    ap.add_argument("--seconds", type=int, default=30, help="length of each trial")
    ap.add_argument("--timeout", type=float, default=2.5)
    ap.add_argument("--planner-model", help="a planner on the same server, to measure how much the observer slows it")
    asyncio.run(main(ap.parse_args()))

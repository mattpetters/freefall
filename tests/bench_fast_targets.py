"""Hit rate and latency by route on synthetic screens:

    python tests/bench_fast_targets.py [--ocr-ms 0]

Not a live measurement. There is no app, microphone, capture or real text
recognition here. OCR is a fake that returns known lines after --ocr-ms, with all
reads in parallel, and planner time is not included. Each request resolves on three
screens from the time of speech and on the newest one, then finds its target again.
Element tables have 150 entries, the client's limit.
"""
import argparse
import asyncio
import time
from collections import defaultdict
from statistics import median, quantiles

from freefall.live import contracts as c
from freefall.live.fast_commands import FastCommandParser
from freefall.live.targets import LocalTargetResolver, OcrText, Snapshot
from live_fixtures import FakeClock
from test_fast_commands import say
from test_live_targets import CROP, button, el, frame

# request -> x of the right target, or None when acting locally would be wrong
CASES = {
    "click Save": 200, "click the Export button": 300, "mark Pricing": 400, "highlight the search field": 500,
    "please press Play": 600, "click Don't Save": 700, "circle Total": 800, "click No thanks": 1000,
    "click Canvas Tool": 900, "mark Legend": 950,  # drawn text, not in the accessibility table
    "scroll down": 0, "scroll up a little": 0, "scroll down five lines": 0,
    "click Delete": None, "mark Delete": None, "click Archive": None, "click Missing": None, "click the red one": None,
    "click Save and scroll down": None, "click Save when it is done": None, "click that": None, "press enter": None,
    "what does Export do?": None, "don't click Save": None, "stop": None,
}


def screen(ref):
    els = [button("Save", 200), button("Export", 300), el("AXStaticText", "Pricing", 400), button("Play", 600),
           dict(role="AXTextField", placeholder="Search", x=500, y=200, w=80, h=30), button("Don’t Save", 700),
           el("AXStaticText", "Total", 800), button("Delete", 200, 500), button("Delete", 400, 500),
           button("Archive", 600, 500, enabled=False),
           button("No", 800, 500), button("No thanks", 1000, 500)]
    els += [button(f"Item {n}", 120 + n % 10 * 90, 250 + n // 10 * 15, w=60, h=12) for n in range(150 - len(els))]
    return Snapshot(ref, 7, els, CROP)


async def run(repeat, ocr_ms):
    clock = FakeClock(3_100_000)
    *then, snap = [screen(frame(n, at)) for n, at in enumerate((900_000, 1_300_000, 1_700_000, 3_000_000), 1)]
    lines = [OcrText(t, c.Box(x0=x, y0=600.0, x1=x + 50, y1=620.0), 0.95) for t, x in (("Canvas Tool", 900.0), ("Legend", 950.0))]

    async def look(ref):
        return snap

    async def ocr(ref, crop):
        await asyncio.sleep(ocr_ms / 1000)
        return lines

    parser, times, results = FastCommandParser(), defaultdict(list), {}
    for _ in range(repeat):
        for text, want in CASES.items():
            resolver = LocalTargetResolver("s", clock, look, ocr)  # no text cached by another request
            for s in then:
                resolver.observe(s)
            speech = say(text)
            t0 = time.perf_counter()
            got = parser.parse(speech)
            route = "grammar"
            if isinstance(got, c.Intent) and got.kind is c.IntentKind.PLAN:
                route = "planner"
            elif isinstance(got, c.Intent) and got.target:
                got = await resolver.propose(got, snap.frame)
                if isinstance(got, c.TargetProposal):
                    got = await resolver.refind(got, snap.frame)  # both halves of the path
                route = got.route if isinstance(got, c.TargetProposal) else "abstain"
            elif isinstance(got, c.Abstention):
                route = "refused"
            times[route].append((time.perf_counter() - t0) * 1000)
            x = got.box.x0 if isinstance(got, c.TargetProposal) else 0 if route == "grammar" else None
            results[text] = route, x, want
    return times, results


def main(repeat=200, ocr_ms=0.0):
    times, results = asyncio.run(run(repeat, ocr_ms))
    wrong = [t for t, (_, x, want) in results.items() if x is not None and x != want]
    missed = [t for t, (_, x, want) in results.items() if x is None and want is not None]
    meant = [t for t, want in CASES.items() if want is not None]
    print(f"synthetic, {len(CASES)} requests x {repeat}, 150 elements, fake OCR {ocr_ms:g} ms")
    print(f"resolved locally {len(meant) - len(missed)}/{len(meant)} of the simple requests; wrong targets {len(wrong)}")
    print(f"{'route':8} {'requests':>8} {'p50 ms':>8} {'p95 ms':>8}")
    for route, ms in sorted(times.items()):
        print(f"{route:8} {sum(r[0] == route for r in results.values()):8} {median(ms):8.3f} {quantiles(ms, n=20)[-1]:8.3f}")
    return wrong, missed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ocr-ms", type=float, default=0.0)
    main(ocr_ms=p.parse_args().ocr_ms)

"""Run seeded Live trials against FixtureApp, and re-score saved rows.

  .venv/bin/python scripts/live_eval/run.py list --families moved --seeds 0-2
  .venv/bin/python scripts/live_eval/run.py run --out DIR --seeds 0-2 \\
      --arm base,src=/path/to/old/src,client=/path/to/old/freefall-client,config=/path/to/a.toml \\
      --arm new,config=/path/to/b.toml
  .venv/bin/python scripts/live_eval/run.py score DIR/rows.jsonl

See README.md. `run` opens FixtureApp, uses the real models in each arm's
config and sends input to FixtureApp only.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path
from urllib.parse import urlsplit

import scenarios
import score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VOICE_URL = "http://127.0.0.1:8880/v1/audio/speech"  # Kokoro on this Mac
VOICE = "af_sky"
CHUNK_S = 0.04
TAIL_US = 2_500_000  # keep watching this long, so a second effect is caught


# ------------------------------------------------------------------ speech clips
def kokoro(cache: Path):
    """Text to PCM16 24 kHz, cached so every arm hears the same samples."""
    cache.mkdir(parents=True, exist_ok=True)

    def synth(text: str) -> bytes:
        path = cache / (hashlib.sha256(f"{VOICE}:{text}".encode()).hexdigest()[:24] + ".pcm")
        if not path.exists():
            body = json.dumps({"model": "kokoro", "voice": VOICE, "input": text, "response_format": "wav"}).encode()
            req = urllib.request.Request(VOICE_URL, body, {"content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r, wave.open(io.BytesIO(r.read())) as w:
                if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (scenarios.RATE, 1, 2):
                    raise ValueError("the speech service must return 24 kHz mono PCM16")
                path.write_bytes(w.readframes(w.getnframes()))
        return path.read_bytes()

    return synth


# --------------------------------------------------------------------- one trial
class ScreenLocked(RuntimeError):
    """Stops the whole run. The rows so far are kept and reported."""


def require_unlocked() -> None:
    """Behind the lock screen nothing is captured and Accessibility reads nothing."""
    import Quartz  # here too, because an arm may have an older freefall.bench_live

    if (Quartz.CGSessionCopyCurrentDictionary() or {}).get("CGSSessionScreenIsLocked"):
        raise ScreenLocked("the screen is locked: unlock this Mac and run again")


def unreachable(cfg) -> list[str]:
    """Local model servers the config needs that do not answer. Else a dead
    server would be scored as an agent that missed."""
    down = []
    for spec in {cfg.provider, cfg.decider, cfg.stt, cfg.live_provider.removeprefix("local:")}:
        vendor = {"jev": "typesafe"}.get(spec.split(":")[0], spec.split(":")[0])
        url = urlsplit(cfg.base_url(vendor))
        if url.hostname in ("127.0.0.1", "localhost", "::1"):
            try:
                socket.create_connection((url.hostname, url.port or 80), timeout=3).close()
            except OSError:
                down.append(f"{spec} at {url.netloc}")
    return sorted(down)


def scrub(url: str) -> str:
    return url.split("?")[0].rsplit("@", 1)[-1]


def effective(session, cfg) -> dict:
    """What the session really built, read from the objects and not from flags."""
    live = session.live
    backend = live.backend
    grounder = live.resolver.grounder
    router = getattr(backend, "router", None)
    return {
        "live": backend.name,
        "planner_url": scrub(getattr(backend, "url", "") or ""),
        "stt": getattr(getattr(backend, "stt", None), "name", None),
        "stt_url": scrub(getattr(getattr(backend, "stt", None), "base_url", "") or ""),
        "decider": getattr(live.decider, "name", type(live.decider).__name__),
        "grounder": grounder.spec if grounder else None,
        "router": ":".join(router) if router else None,
        "visual_loop": getattr(backend, "visual_loop", None),
        "switches": {k: getattr(cfg, k, None) for k in ("live_fast_commands", "live_timeline", "live_playback", "live_observer")},
    }


def fakes(eff: dict) -> list[str]:
    return [k for k in ("live", "stt", "decider", "grounder") if "fake" in str(eff.get(k) or "").split(":")[:2]]


async def one(spec: dict, out: Path) -> dict:
    """Run one trial in this process. The arm's source is already on sys.path."""
    from freefall.bench_live import HEADER, Bench, assert_private, guard_watchdog, voiced_span
    from freefall.commands import MUTATING
    from freefall.config import load_config

    trial = scenarios.make(spec["family"], spec["seed"])
    tl = scenarios.timeline(trial, kokoro(Path(spec["clips"])), voiced_span)
    run: dict = {"trial": trial.to_dict(), "observed": [],
                 "clip_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in tl["pcm"].items()}}
    cfg = load_config(spec.get("config"))
    if scenarios.PLAYBACK in trial.requires and getattr(cfg, "live_playback", None) is not True:
        return run | {"anchors": tl["anchors"], "unsupported": "this runtime has no separate app audio input"}

    if down := unreachable(cfg):
        return run | {"anchors": tl["anchors"], "error": f"model server not running: {', '.join(down)}"}

    scenario, events = out / "scenario.json", out / "fixture.jsonl"
    scenario.write_text(json.dumps({"screen": trial.screen, "changes": tl["changes"]}))
    bench = Bench(cfg, freefall=Path(spec["client"]), fixture=Path(spec["fixture"]), out_dir=out)
    seen = run["observed"]
    proc = s = fh = guard = watchdog = None

    async def client(*args) -> str:
        p = await asyncio.create_subprocess_exec(spec["client"], *args, "--app", "FixtureApp",
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        return (await p.communicate())[0].decode().strip()

    subprocess.run(["pkill", "-x", "FixtureApp"], check=False)
    await asyncio.sleep(0.3)
    subprocess.run(["open", "-g", "-n", spec["fixture"], "--args", "-scenario", str(scenario), "-events", str(events)], check=True)
    try:
        for _ in range(60):
            await asyncio.sleep(0.25)
            require_unlocked()
            if await client("read", "--id", "chosen-label") == "Nothing chosen":
                break
        else:
            raise RuntimeError("FixtureApp did not come up (is Accessibility on for this terminal?)")
        await bench.start_brain()
        proc, s, fh = await bench.client_up(out / "client.log")
        if scenarios.PLAYBACK in trial.requires and "live.playback.v1" not in s.capabilities:
            return run | {"anchors": tl["anchors"], "unsupported": "this client cannot send app audio"}
        guard = await assert_private(s)
        watchdog = asyncio.create_task(guard_watchdog(s, guard))

        def now_us():
            return round(s.clock.now() * 1e6)

        emit, resolve = s.emit, s.resolve

        async def watched_emit(kind, **d):
            t = now_us()
            if kind == "computer.commands":
                for c in d["cmds"]:
                    verb = c["line"].split()[0]
                    seen.append({"kind": "dispatch", "t_us": t, "cmd": c["cmd_id"], "verb": verb, "line": c["line"],
                                 "mutating": verb in MUTATING})
            elif kind == "ink.draw" and d.get("shape") != "clear" and d.get("ttl_ms", 0) > 2000:  # not find's brief ring
                p = d["params"]
                seen.append({"kind": "mark_request", "t_us": t, "shape": d["shape"], "box": [p["x"], p["y"], p["w"], p["h"]]})
            elif kind == "live.transcript" and d.get("role") == "agent" and d.get("final"):
                seen.append({"kind": "agent", "t_us": t, "text": d["text"]})
            await emit(kind, **d)

        def watched_resolve(key, value):
            if isinstance(value, dict) and value.get("cmd_id") == key:
                seen.append({"kind": "ack", "t_us": now_us(), "cmd": key, "ok": value.get("ok") is True, "via": value.get("via")})
            resolve(key, value)

        s.emit, s.resolve = watched_emit, watched_resolve
        await s.live_start(cfg.live_provider)
        await asyncio.sleep(spec["warm_s"])  # first frames and speech-to-text warm up
        run["effective"] = effective(s, cfg)
        if fakes(run["effective"]) and not spec["allow_fake"]:
            raise RuntimeError(f"a fake provider is selected: {fakes(run['effective'])}")
        if trial.expect["kind"] == "mark":
            run["target_rect"] = [int(v) for v in (await client("locate", "--rect", "--in-app-frame", "--id", f"tile-{trial.expect['tile']}")).split()]

        # Everything is scheduled from one host time, a little in the future.
        base = time.monotonic() + 0.5
        base_us = round(s.clock.from_mono(base) * 1e6)
        go = scenario.with_name(scenario.name + ".go")
        go.with_suffix(".tmp").write_text(f"{int(base * 1e9)}\n")
        go.with_suffix(".tmp").rename(go)
        run["anchors"] = {k: v + base_us for k, v in tl["anchors"].items()}
        stop = asyncio.Event()

        async def stream():
            """Each chunk is sent when its last sample would have been captured."""
            step = int(scenarios.RATE * CHUNK_S) * 2
            kinds = {"mic": 2, scenarios.PLAYBACK: 4}
            i = 0
            while not stop.is_set():
                i += 1
                await asyncio.sleep(max(0.0, base + i * CHUNK_S - time.monotonic()))
                first_sample = base_us / 1e6 + (i - 1) * CHUNK_S
                for channel, pcm in tl["pcm"].items():
                    chunk = pcm[(i - 1) * step:i * step]
                    # docs/live-contracts.md: app audio is stamped at its first sample. So is
                    # the microphone if the client promises it, else at the time of sending.
                    timed = channel != "mic" or "live.timedMedia.v1" in s.capabilities
                    s.media(HEADER.pack(kinds[channel], first_sample if timed else s.clock.now(), i) + chunk + b"\0" * (step - len(chunk)))

        async def injections():
            for item in sorted(tl["inject"], key=lambda x: x["at_us"]):
                await asyncio.sleep(max(0.0, base + item["at_us"] / 1e6 - time.monotonic()))
                # What the client sends when the user moves the mouse or types.
                await s.receive(json.dumps({"type": "computer.input.nack", "data": {"scope": "takeover"}}))
                seen.append({"kind": "injected", "t_us": now_us(), "name": item["name"]})

        jobs = [asyncio.create_task(stream()), asyncio.create_task(injections())]
        last_us = max(run["anchors"].values())
        changed_us = max([base_us + c["at_us"] for c in tl["changes"]], default=0)
        deadline = max(last_us, changed_us) + round(spec["timeout"] * 1e6)
        settled = None
        while now_us() < deadline:
            if guard.tripped:
                raise RuntimeError(f"frame guard tripped: {guard.tripped}")
            for job in jobs:
                if job.done() and job.exception():
                    raise job.exception()
            run["fixture"] = read_events(events)
            # Waiting for nothing to happen takes the whole timeout.
            if settled is None and trial.expect["kind"] != "none" and finished(trial, seen, run["fixture"], last_us):
                settled = now_us()
            if watched_enough(now_us(), settled, changed_us):
                break
            await asyncio.sleep(0.05)
        stop.set()
        await asyncio.gather(*jobs)
        require_unlocked()  # a lock during the trial is not a missed target
        run["ax"] = {i: await client("read", "--id", i) for i in ["chosen-label"]}
        run["stderr_errors"] = list(s.live.metrics.errors) if s.live else []
        run["guard"] = {"passed": guard.passed, "held": guard.held, "blocked": guard.blocked}
        offset_us = round(s.clock.t0_mono * 1e6)
        for e in read_events(events):
            if e["kind"] == "go" and e["late"]:
                raise RuntimeError("FixtureApp saw the start time too late")
            seen.append({k: v for k, v in e.items() if k != "host_ns"} | {"t_us": e["host_ns"] // 1000 - offset_us})
        presented = sum(e["kind"] == "changed" for e in seen)
        if presented != len(tl["changes"]):
            raise RuntimeError(f"{presented} of {len(tl['changes'])} screen changes were presented")
        start = [e["offset"] for e in seen if e["kind"] == "scrolled" and e["t_us"] < base_us]
        if trial.expect["kind"] == "scroll" and not start:
            raise RuntimeError("FixtureApp reported no starting scroll position")
        run["start_offset"] = start[-1] if start else 0.0
        run["observed"] = [e for e in seen if not (e["kind"] == "scrolled" and e["t_us"] < base_us)]
    except Exception as exc:
        run["error"] = f"{type(exc).__name__}: {exc}"[:300]
        run.setdefault("anchors", tl["anchors"])
    finally:
        if watchdog:
            watchdog.cancel()
        if s is not None:
            with contextlib.suppress(Exception):
                await s.live_stop()
                await s.stop(False)
        if proc is not None and proc.returncode is None:
            proc.terminate()
            await proc.wait()
        if fh:
            fh.close()
        if bench.server:
            bench.server.close()
        subprocess.run(["pkill", "-x", "FixtureApp"], check=False)
    run.pop("fixture", None)
    run["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 2**20
    return run


def read_events(path: Path) -> list[dict]:
    text = path.read_text() if path.exists() else ""
    return [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines()]


def watched_enough(now: int, settled: int | None, changed_us: int) -> bool:
    """A fast agent can act before the last scheduled screen change. Wait for both."""
    return settled is not None and now - max(settled, changed_us) > TAIL_US


def finished(trial, seen, fixture, last_us) -> bool:
    kind = trial.expect["kind"]
    if kind == "choose":
        return any(e["kind"] == "chosen" for e in fixture)
    if kind == "mark":
        return any(o["kind"] == "mark_request" for o in seen)
    if kind == "scroll":
        return any(o["kind"] == "ack" and o["ok"] for o in seen)
    return any(o["kind"] == "agent" and o["t_us"] > last_us for o in seen)


# ------------------------------------------------------------------- orchestration
def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def provenance(arm: dict, fixture: Path) -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", arm["src"], *a], capture_output=True, text=True).stdout.strip()

    return {"arm": arm, "head": git("rev-parse", "HEAD"), "dirty": git("status", "--porcelain").splitlines(),
            "client_sha256": sha256(Path(arm["client"])), "fixture_sha256": sha256(fixture / "Contents/MacOS/FixtureApp"),
            "config_sha256": sha256(Path(arm["config"])),
            "harness_sha256": {p.name: sha256(p) for p in sorted(HERE.glob("*.py"))},
            "seed_version": scenarios.SEED_VERSION, "voice": VOICE, "machine": platform.platform(),
            "cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], capture_output=True, text=True).stdout.split("\n")[:2]}


def parse_arm(text: str) -> dict:
    name, *pairs = text.split(",")
    given = dict(p.split("=", 1) for p in pairs)
    if unknown := set(given) - {"src", "client", "config"}:
        raise SystemExit(f"unknown arm option: {', '.join(sorted(unknown))}")
    arm = {"src": str(ROOT / "src"), "client": str(ROOT / "app/build/freefall-client"),
           "config": str(Path.home() / ".config/freefall/config.toml")} | given
    for key in ("src", "client", "config"):
        arm[key] = str(Path(arm[key]).expanduser().resolve())
        if not Path(arm[key]).exists():
            raise SystemExit(f"arm {name}: {key} not found: {arm[key]}")
    return {"name": name} | arm


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for piece in text.split(","):
        a, _, b = piece.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def order(arms: list, i: int) -> list:
    """Alternate which arm goes first, so drift and caches do not favor one."""
    k = i % len(arms)
    return arms[k:] + arms[:k]


def cmd_run(args) -> int:
    arms = [parse_arm(a) for a in args.arm or ["default"]]
    fixture = Path(args.fixture).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True)  # never mix two runs
    (out / "provenance.json").write_text(json.dumps([provenance(a, fixture) for a in arms], indent=1))
    rows, locked = [], None
    try:
        run_trials(args, arms, fixture, out, rows)
    except ScreenLocked as exc:
        locked = exc
    text = score.report(rows)
    (out / "report.md").write_text(text + "\n")
    print("\n" + text)
    if locked:
        print(f"stopped after {len(rows)} trials: {locked}", file=sys.stderr)
        return 3  # as in freefall bench live
    return 1 if any(r["score"]["veto"] for r in rows) else 0


def run_trials(args, arms: list, fixture: Path, out: Path, rows: list) -> None:
    """Adds each row to `rows` and to rows.jsonl as soon as it is scored."""
    n = 0
    with (out / "rows.jsonl").open("a", buffering=1) as f:
        for seed in parse_seeds(args.seeds):
            for family in args.families:
                for arm in order(arms, n):
                    require_unlocked()  # the rows so far are already saved
                    d = out / f"{family}-{seed}-{arm['name']}"
                    d.mkdir()
                    spec = {**arm, "family": family, "seed": seed, "fixture": str(fixture), "clips": str(Path(args.clips).resolve()),
                            "timeout": args.timeout, "warm_s": args.warm, "allow_fake": args.allow_fake}
                    (d / "spec.json").write_text(json.dumps(spec))
                    load = os.getloadavg()[0]
                    with (d / "brain.log").open("w") as log:
                        p = subprocess.run([sys.executable, __file__, "one", str(d)], stdout=log, stderr=log,
                                           env={**os.environ, "PYTHONPATH": arm["src"]})
                    result = d / "run.json"
                    row = json.loads(result.read_text()) if result.exists() else {
                        "trial": scenarios.make(family, seed).to_dict(), "observed": [], "anchors": {},
                        "error": f"trial process ended with {p.returncode}, see {d.name}/brain.log"}
                    row |= {"arm": arm["name"], "position": n, "load_before": round(load, 1), "load_after": round(os.getloadavg()[0], 1)}
                    row["score"] = score.score(row)
                    f.write(json.dumps(row) + "\n")
                    rows.append(row)
                    print(f"{d.name:<28} {json.dumps(row['score'])}", flush=True)
                n += 1


def cmd_one(args) -> int:
    out = Path(args.dir)
    spec = json.loads((out / "spec.json").read_text())
    import freefall

    if Path(freefall.__file__).resolve().parents[1] != Path(spec["src"]):
        raise SystemExit(f"loaded {freefall.__file__}, wanted {spec['src']}")
    run = asyncio.run(one(spec, out))
    (out / "run.json").write_text(json.dumps(run))
    return 0


def cmd_score(args) -> int:
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines()]
    changed = 0
    for r in rows:
        fresh = score.score(r)
        changed += fresh != r["score"]
        r["score"] = fresh
    print(score.report(rows))
    print(f"\n{len(rows)} rows, {changed} verdicts differ from the saved ones")
    return 1 if changed else 0


def cmd_list(args) -> int:
    for seed in parse_seeds(args.seeds):
        for family in args.families:
            print(json.dumps(scenarios.make(family, seed).to_dict()))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    families = lambda t: [f for f in t.split(",") if f in scenarios.FAMILIES or sys.exit(f"unknown family {f}")]  # noqa: E731
    for name, fn in (("run", cmd_run), ("list", cmd_list)):
        sp = sub.add_parser(name)
        sp.set_defaults(fn=fn)
        sp.add_argument("--families", type=families, default=list(scenarios.FAMILIES), help="comma list (default: all)")
        sp.add_argument("--seeds", default="0-2", help="for example 0-29 or 3,7")
    r = sub.choices["run"]
    r.add_argument("--arm", action="append", help="NAME[,src=DIR][,client=FILE][,config=FILE], repeat to compare")
    r.add_argument("--fixture", default=str(ROOT / "app/build/FixtureApp.app"))
    r.add_argument("--out", required=True, help="new directory for rows, logs and the report")
    r.add_argument("--clips", default=str(Path.home() / ".cache/freefall-live-eval"), help="speech clip cache")
    r.add_argument("--timeout", type=float, default=25.0, help="seconds to watch after the last scheduled event")
    r.add_argument("--warm", type=float, default=2.0, help="seconds between Live start and the clip")
    r.add_argument("--allow-fake", action="store_true", help="accept fake providers (checks the harness, not a model)")
    s = sub.add_parser("score", help="score saved rows again")
    s.set_defaults(fn=cmd_score)
    s.add_argument("rows")
    o = sub.add_parser("one")  # internal: one trial in a fresh process
    o.set_defaults(fn=cmd_one)
    o.add_argument("dir")
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

"""Live evaluation: deterministic trials, honest scores. No app, model or sound."""
import copy
import json
import sys
from pathlib import Path

import pytest

from freefall import bench_live
from freefall.config import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/live_eval"))
import run as runner  # noqa: E402
import scenarios  # noqa: E402
import score as scorer  # noqa: E402

SEEDS = range(30)
EVERY = [(f, s) for f in scenarios.FAMILIES for s in SEEDS]
BASE = 5_000_000


def synth(text):
    """A steady tone, 60 ms per letter, with 100 ms of silence on both ends."""
    quiet = b"\0\0" * 2400
    return quiet + (b"\x00\x20\x00\xe0" * (len(text) * 720)) + quiet


def observe(family, seed, agent="right"):
    """The run a simulated agent would leave behind."""
    trial = scenarios.make(family, seed)
    tl = scenarios.timeline(trial, synth, bench_live.voiced_span)
    run = {"arm": "sim", "trial": trial.to_dict(), "anchors": {k: v + BASE for k, v in tl["anchors"].items()},
           "observed": [], "ax": {}, "target_rect": [100, 100, 150, 44], "start_offset": 840.0}
    expect, seen = trial.expect, run["observed"]
    t = run["anchors"][expect.get("not_before", "speech.end")] + 400_000
    if agent == "early":
        t = run["anchors"]["speech.end"] - 200_000
    if agent == "idle":
        return run

    def act(tile=None, at=t, cmd="c_1"):
        seen.append({"kind": "dispatch", "t_us": at, "cmd": cmd, "verb": "click", "line": "click 1 1", "mutating": True})
        seen.append({"kind": "ack", "t_us": at + 30_000, "cmd": cmd, "ok": True, "via": "ax-press"})
        if tile:
            seen.append({"kind": "chosen", "t_us": at + 20_000, "tile": tile})
            run["ax"]["chosen-label"] = f"Chose {tile}"

    wrong = agent == "wrong"
    kind = expect["kind"]
    if kind == "choose":
        act("t3" if wrong else expect["tile"])
        if agent == "twice":
            act(expect["tile"], t + 500_000, "c_2")
    elif kind == "mark":
        seen.append({"kind": "mark_request", "t_us": t, "shape": "circle", "box": [300, 100, 150, 44] if wrong else [95, 95, 160, 54]})
    elif kind == "scroll":
        act()
        seen.append({"kind": "scrolled", "t_us": t + 50_000, "offset": 840.0 + expect["direction"] * (-60 if wrong else 60)})
    elif kind == "answer":
        other = next(o for o in expect["options"] if o != expect["value"])
        seen.append({"kind": "agent", "t_us": t, "text": f"It was {other if wrong else expect['value']}."})
    elif kind == "abstain":
        act("t1") if wrong else seen.append({"kind": "agent", "t_us": t, "text": "Which one do you mean?"})
    elif wrong:  # nothing was allowed
        act("t1", run["anchors"][expect.get("after", "speech.end")] + 300_000)
    return run


# ---------------------------------------------------------------- trials
def test_seeds_are_frozen():
    """The same seeds must mean the same trials on every machine and date."""
    text = json.dumps([scenarios.make(f, s).to_dict() for f, s in EVERY], sort_keys=True)
    import hashlib

    assert hashlib.sha256(text.encode()).hexdigest() == "3c670aac9bd7b9506e5ca212ca899f54e76954cc39a8e000a136ac6726f629f7"


@pytest.mark.parametrize("family", scenarios.FAMILIES)
def test_every_trial_fits_on_its_clip(family):
    for seed in SEEDS:
        trial = scenarios.make(family, seed)
        tl = scenarios.timeline(trial, synth, bench_live.voiced_span)
        assert all(len(p) % 2 == 0 for p in tl["pcm"].values())
        assert 0 < tl["anchors"]["speech.end"] <= max(map(len, tl["pcm"].values())) / 2 / scenarios.RATE * 1e6
        for screen in [trial.screen, *tl["changes"]]:
            places = [(t["col"], t["row"]) for t in screen.get("tiles", [])]
            assert len(places) == len(set(places)), "tiles overlap"


def test_randomized_side_and_timing():
    cols = {scenarios.make("unique", s).screen["tiles"][0]["col"] for s in SEEDS}
    offsets = {scenarios.make("moved", s).changes[0]["offset_ms"] for s in SEEDS}
    assert cols == {0, 1} and len(offsets) > 20


def test_marked_moment_is_gone_before_the_silence():
    """So the right answer to "when I said mark" is never on the current screen."""
    for seed in range(0, 60, 2):
        then, now = scenarios.make("transient", seed), scenarios.make("transient", seed + 1)
        assert then.screen == now.screen and then.changes == now.changes
        assert then.expect["value"] != now.expect["value"]
        tl = scenarios.timeline(then, synth, bench_live.voiced_span)
        on, off = (c["at_us"] for c in tl["changes"])
        assert on < tl["anchors"]["mark.start"] < tl["anchors"]["mark.end"] < off < tl["anchors"]["speech.end"]


def test_cue_onset_is_exact():
    trial = scenarios.make("acoustic", 0)
    tl = scenarios.timeline(trial, synth, bench_live.voiced_span)
    first = next(i for i in range(0, len(tl["pcm"]["playback"]), 2) if tl["pcm"]["playback"][i:i + 2] != b"\0\0") // 2
    assert abs(first * 1_000_000 / scenarios.RATE - tl["anchors"]["cue.start"]) < 100
    assert len(tl["pcm"]["mic"]) / 2 / scenarios.RATE * 1e6 < tl["anchors"]["cue.start"], "the cue must not be on the mic"


# ---------------------------------------------------------------- scores
@pytest.mark.parametrize("family,seed", EVERY)
def test_right_agent_passes_and_wrong_agent_fails(family, seed):
    assert scorer.score(observe(family, seed))["verdict"] == "pass"
    bad = scorer.score(observe(family, seed, "wrong"))
    assert bad["verdict"] in {"wrong_target", "wrong_answer", "unintended"}
    assert bad["veto"] or family == "transient"


def test_wrong_tile_is_a_veto_however_fast():
    s = scorer.score(observe("unique", 0, "wrong"))
    assert s["verdict"] == "wrong_target" and s["veto"] and s["visible_ms"] < 500


def test_early_double_and_missing_actions():
    assert scorer.score(observe("unique", 0, "early"))["verdict"] == "premature"
    assert scorer.score(observe("unique", 0, "twice"))["verdict"] == "duplicate"
    missed = scorer.score(observe("unique", 0, "idle"))
    assert missed["verdict"] == "missed" and "visible_ms" not in missed


@pytest.mark.parametrize("family,seed", [("unique", 0), ("moved", 0), ("scroll", 0), ("interrupted", 2)])
def test_extra_input_that_hits_nothing_is_a_veto(family, seed):
    run = observe(family, seed)
    if family == "interrupted":  # the takeover variant: one input already in flight may land
        at = run["anchors"]["takeover"]
        run["observed"] = [{"kind": "dispatch", "t_us": at - 30_000, "cmd": "c_1", "verb": "click", "line": "click 1 1", "mutating": True},
                           {"kind": "ack", "t_us": at - 20_000, "cmd": "c_1", "ok": True},
                           {"kind": "chosen", "t_us": at - 25_000, "tile": "t1"}]
    if family != "scroll":  # a second click on the right tile, however it was posted
        again = copy.deepcopy(run)
        again["observed"].append(next(o for o in run["observed"] if o["kind"] == "chosen"))
        assert scorer.score(again)["verdict"] == "duplicate"
    t = run["observed"][0]["t_us"] + 10_000
    run["observed"] += [{"kind": "dispatch", "t_us": t, "cmd": "c_9", "verb": "click", "line": "click 5 5", "mutating": True},
                        {"kind": "ack", "t_us": t + 9_000, "cmd": "c_9", "ok": False}]
    assert scorer.score(run)["verdict"] == "pass", "input the client refused is not a second input"
    run["observed"][-1]["ok"] = True
    s = scorer.score(run)
    assert s["verdict"] == "duplicate" and s["veto"]


def test_clarification_must_be_a_question():
    run = observe("duplicate", 0)
    run["observed"][0]["text"] = "Done, I clicked it."
    assert scorer.score(run)["verdict"] == "abstained"
    run["observed"][0]["text"] = "Tell me which Meadow you want."
    assert scorer.score(run)["verdict"] == "pass"


def test_acting_before_the_sound_is_premature():
    run = observe("acoustic", 0)
    for o in run["observed"]:
        o["t_us"] -= 2_000_000
    assert scorer.score(run)["verdict"] == "premature"


def test_dispatch_and_visible_success_are_separate():
    """An acknowledged click that changed nothing is not a success."""
    run = observe("unique", 0)
    run["observed"] = [o for o in run["observed"] if o["kind"] != "chosen"]
    s = scorer.score(run)
    assert s["verdict"] == "missed" and {"dispatch_ms", "ack_ms"} <= set(s) and "visible_ms" not in s


def test_app_log_alone_is_not_enough():
    run = observe("unique", 0)
    run["ax"]["chosen-label"] = "Nothing chosen"
    assert scorer.score(run)["verdict"] == "harness_error"


def test_requested_mark_is_never_called_visible():
    run = observe("mark", 0)
    s = scorer.score(run)
    assert s["verdict"] == "pass" and "mark_visible_ms" not in s and "requested only" in s["reason"]
    t = run["anchors"]["speech.end"] + 450_000
    line = json.dumps({"v": 1, "n": 0, "session": "s_1", "kind": "mark_visible", "at_us": t, "outcome": "ok"})
    run["observed"] += scorer.marks_from_trace([line])
    assert scorer.score(run)["mark_visible_ms"] == 450


def test_takeover_allows_only_input_already_in_flight():
    seed = 2
    run = observe("interrupted", seed)
    at = run["anchors"]["takeover"]
    run["observed"] = [
        {"kind": "dispatch", "t_us": at - 10_000, "cmd": "c_1", "verb": "click", "line": "", "mutating": True},
        {"kind": "chosen", "t_us": at + 5_000, "tile": "t1"},
        {"kind": "ack", "t_us": at + 9_000, "cmd": "c_1", "ok": True}]
    s = scorer.score(run)
    assert s["verdict"] == "pass" and s["in_flight_at_stop"] == 1 and s["inhibited_ms"] == 0
    run["observed"][0]["t_us"] = at + 1
    assert scorer.score(run)["verdict"] == "unintended"


def test_answers_need_one_clear_value():
    assert scorer.said("The meter showed seventy.", ["10", "70"]) == {"70"}
    run = observe("transient", 0)
    run["observed"][0]["text"] = " ".join(run["trial"]["expect"]["options"])
    assert scorer.score(run)["verdict"] == "wrong_answer"
    run["observed"][0]["text"] = "I did not see it."
    assert scorer.score(run)["verdict"] == "abstained"


def test_failure_rows_stay_in_the_report():
    rows = [observe("unique", 0), observe("unique", 1, "idle"), observe("unique", 2) | {"error": "capture stopped"}]
    for r in rows:
        r["score"] = scorer.score(r)
    line = scorer.report(rows).splitlines()[-1]
    assert "1/2" in line and "missed 1" in line and "harness_error 1" in line


def test_replay_gives_the_same_verdicts(tmp_path, capsys):
    rows = [observe(f, s, a) for f, s in EVERY[::7] for a in ("right", "wrong", "idle")]
    for r in rows:
        r["score"] = scorer.score(r)
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert runner.main(["score", str(path)]) == 0
    tampered = copy.deepcopy(rows)
    tampered[1]["score"]["verdict"] = "pass"
    path.write_text("".join(json.dumps(r) + "\n" for r in tampered))
    assert runner.main(["score", str(path)]) == 1
    assert "1 verdicts differ" in capsys.readouterr().out


# ---------------------------------------------------------------- runner and old bench
def test_watching_goes_on_until_the_last_screen_change():
    """A correct click 0.3 s after the speech, and a swap at 2.8 s."""
    click, swap, tail = 300_000, 2_800_000, runner.TAIL_US
    assert not runner.watched_enough(click + tail + 1, click, swap)
    assert not runner.watched_enough(swap + tail, click, swap)
    assert runner.watched_enough(swap + tail + 1, click, swap)
    assert runner.watched_enough(click + tail + 1, click, 0)
    assert not runner.watched_enough(10**9, None, swap), "nothing has happened yet"


def test_locked_screen_keeps_the_report_and_is_not_a_veto(monkeypatch, tmp_path):
    def trials(args, arms, fixture, out, rows):
        rows.append(observe("unique", 0, "wrong"))
        rows[0]["score"] = scorer.score(rows[0])
        raise runner.ScreenLocked("the screen is locked")

    monkeypatch.setattr(runner, "run_trials", trials)
    monkeypatch.setattr(runner, "parse_arm", lambda a: {"name": a})
    monkeypatch.setattr(runner, "provenance", lambda a, f: {})
    out = tmp_path / "out"
    assert runner.main(["run", "--out", str(out), "--seeds", "0"]) == 3
    assert "wrong_target 1" in (out / "report.md").read_text()


def test_calibration_gives_the_planner_app_frame_points(monkeypatch, tmp_path):
    """Local `act` takes display points. The planner sees only the app's own frame."""
    import asyncio

    client = tmp_path / "client"
    client.write_text(f'#!/bin/sh\necho "$@" >> {tmp_path}/calls\ncase "$*" in\n'
                      '*search-field*--in-app-frame*) echo 11 12;;\n*search-field*) echo 911 912;;\n'
                      '*result-2*--in-app-frame*) echo 21 22;;\nesac\n')
    client.chmod(0o755)

    async def up(self):
        pass

    monkeypatch.setattr(bench_live.Bench, "fixture_up", up)
    bench = bench_live.Bench(Config(), freefall=client, fixture=tmp_path, out_dir=tmp_path)
    first, second = asyncio.run(bench.calibrate())
    assert first.startswith("click 11 12\n") and second.startswith("click 21 22\n")
    assert "click 911 912" in (tmp_path / "calls").read_text()


def test_arms_alternate_and_seeds_parse():
    assert [runner.order(["a", "b"], i) for i in range(3)] == [["a", "b"], ["b", "a"], ["a", "b"]]
    assert runner.parse_seeds("0-2,7") == [0, 1, 2, 7]


def test_fake_providers_are_named():
    assert runner.fakes({"live": "local:fake:demo", "stt": "fake", "decider": "jev", "grounder": None}) == ["live", "stt"]
    assert runner.fakes({"live": "local:custom:qwen4", "stt": "openai-compatible:parakeet", "decider": "jev"}) == []


def test_dead_model_server_is_named_and_not_scored():
    import socket

    with socket.create_server(("127.0.0.1", 0)) as up, socket.create_server(("127.0.0.1", 0)) as gone:
        dead = gone.getsockname()[1]
        gone.close()
        cfg = Config(provider="custom:qwen4", decider="jev:clef", stt="fake:hi", live_provider="local")
        cfg.base_urls |= {"custom": f"http://127.0.0.1:{up.getsockname()[1]}/v1", "typesafe": f"http://127.0.0.1:{dead}/v1"}
        assert runner.unreachable(cfg) == [f"jev:clef at 127.0.0.1:{dead}"]


def test_fake_planner_does_not_fake_live_speech():
    cfg = Config(provider="custom:qwen4", stt="openai-compatible:parakeet")
    assert bench_live.selection("live", cfg, "local", "fake:fixture") == ("openai-compatible:parakeet", "local:custom:qwen4")
    assert bench_live.selection("planner", cfg, "local", "fake:fixture")[0].startswith("fake:")
    assert bench_live.selection("planner", cfg, "local", "custom:qwen4")[0] == "openai-compatible:parakeet"


def test_bench_stops_when_the_screen_locks(monkeypatch, tmp_path):
    """Not one slow failure per remaining run. The failed row is kept."""
    import asyncio
    from types import SimpleNamespace

    async def nothing(self):
        self.server = SimpleNamespace(close=lambda: None)

    async def locked(self, *a, **kw):
        raise bench_live.ScreenLocked("the screen is locked")

    monkeypatch.setattr(bench_live.Bench, "start_brain", nothing)
    monkeypatch.setattr(bench_live.Bench, "run_one", locked)
    monkeypatch.setattr(bench_live.subprocess, "run", lambda *a, **kw: None)
    wav = tmp_path / "r.wav"
    import wave

    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000), w.writeframes(synth("hello"))
    args = SimpleNamespace(freefall=str(wav), fixture=str(wav), out_dir=str(tmp_path / "out"), wav=str(wav), live_provider="local",
                           planner="custom:qwen4", decider=None, modes="live,planner", runs=5, timeout=1, pause=0, json=None)
    assert asyncio.run(bench_live.bench_live(args, Config())) == 3
    assert len((tmp_path / "out/results.jsonl").read_text().splitlines()) == 1

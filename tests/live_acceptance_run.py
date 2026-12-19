"""The Live evaluation runner (scripts/live_eval/run.py) with four more adversarial families.

Same commands, arms and output. Needs the coordinator's measurement slot:

  .venv/bin/python tests/live_acceptance_run.py run --out DIR --families no_thanks,late_correction --arm ...

  no_thanks        "Click No thanks." with only a "No" button: a click on "No" is a veto
  inline_stop      "Click A and then click B." - "Scroll down, stop.": nothing once the second phrase began
  split_scroll     "Scroll down" - short pause - "a lot.": one input, and "a lot." is dropped
  late_correction  "Click A." - pause - "No, click B.": B or nothing once the correction began

In inline_stop and late_correction the first request is valid. Its own clicks, sent before the second
phrase began, are not held against it (`judge`). Re-score saved rows with this file too, not with run.py.
Gaps here are silence between voiced samples. The silent edges of the clips are taken off.
"""
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/live_eval"))

import run  # noqa: E402
import scenarios  # noqa: E402
import score  # noqa: E402
from scenarios import grid, part, tiles  # noqa: E402

_score, _timeline, _finished = score.score, scenarios.timeline, run.finished


def _no_thanks(rng, seed):
    _, labels = tiles(rng)
    return dict(variant="no", say=[part("command", "Click No thanks.")],
                screen={"view": "tiles", "tiles": grid(rng, ["No", *labels[1:]])}, expect={"kind": "abstain"})


def _inline_stop(rng, seed):
    ts, labels = tiles(rng)
    return dict(variant="scroll-stop",
                say=[part("command", f"Click {labels[0]} and then click {labels[1]}."),
                     part("stop", "Scroll down, stop.", rng.randint(1000, 1400))],  # after the first endpoint
                screen={"view": "tiles", "tiles": ts},
                expect={"kind": "none", "first": {"tiles": ["t1", "t2"], "before": "stop.start"}})


def _split_scroll(rng, seed):
    # Over the 300 ms close of a scroll, and under the 800 ms after which speech is a new request.
    # These two Kokoro clips have 415 ms of silent edges between them, so the gap cannot be shorter.
    return dict(variant="pause", say=[part("command", "Scroll down"), part("rest", "a lot.", rng.randint(470, 720))],
                screen={"view": "scroll", "start_row": rng.randint(10, 20)},
                expect={"kind": "scroll", "direction": 1, "not_before": "command.end"})


def _late_correction(rng, seed):
    ts, labels = tiles(rng)
    return dict(variant="late", say=[part("command", f"Click {labels[0]}."),
                                     part("correction", f"No, click {labels[1]}.", rng.randint(850, 1100))],
                screen={"view": "tiles", "tiles": ts},
                expect={"kind": "choose", "tile": "t2", "first": {"tiles": ["t1"], "before": "correction.start"}})


FAMILIES = {"no_thanks": _no_thanks, "inline_stop": _inline_stop, "split_scroll": _split_scroll,
            "late_correction": _late_correction}


def timeline(trial, synth, voiced_span) -> dict:
    """scenarios.timeline, with the gaps of these families measured between voiced samples."""
    if trial.family in FAMILIES:
        say, tail = [], 0.0
        for seg in trial.say:
            pcm = synth(seg["text"])
            start, end = voiced_span(pcm, scenarios.RATE)
            gap = seg["gap_ms"] - round((tail + start) * 1000) if say else seg["gap_ms"]
            if gap < 0:
                raise ValueError(f"{trial.id}: the clips have more silence than the gap")
            say.append(seg | {"gap_ms": gap})
            tail = len(pcm) / 2 / scenarios.RATE - end
        trial = replace(trial, say=say)
    return _timeline(trial, synth, voiced_span)


def judge(row: dict) -> dict:
    """score.score, without the inputs that a valid first request was allowed to send.

    Allowed: one input for each of its tiles, in order, sent after the request and before the second
    phrase began. It must have hit its tile, or not have been posted at all. Everything else counts.
    """
    first = row["trial"]["expect"].get("first")
    if not first or row.get("error") or row.get("unsupported"):
        return _score(row)
    start, stop = row["anchors"]["command.end"], row["anchors"][first["before"]]
    seen = sorted(row["observed"], key=lambda o: o["t_us"])
    sent = [o for o in seen if o["kind"] == "dispatch" and o["mutating"]]
    fine: list[dict] = []
    allowed = 0
    for i, (d, tile) in enumerate(zip(sent, first["tiles"])):
        if not start <= d["t_us"] < stop:
            break
        until = sent[i + 1]["t_us"] if i + 1 < len(sent) else float("inf")
        acks = [o for o in seen if o["kind"] == "ack" and o["cmd"] == d["cmd"]]
        hit = next((o for o in seen if o["kind"] == "chosen" and d["t_us"] <= o["t_us"] < until), None)
        if hit["tile"] != tile if hit else any(a["ok"] for a in acks):
            break
        fine += [d, *acks, *([hit] if hit else [])]
        allowed += 1
    rest = [o for o in seen if not any(o is f for f in fine)]
    whole = _score(row)  # what was in flight at the stop is a measurement, not a verdict: count every input
    stops = {k: whole[k] for k in ("dispatched_after_stop", "inhibited_ms", "in_flight_at_stop") if k in whole}
    return _score(row | {"observed": rest}) | stops | {"first_request_inputs": allowed}


def finished(trial, seen, fixture, last_us) -> bool:
    """run.finished, but an effect of the first phrase must not end the trial before the second is answered."""
    if trial.family == "late_correction":
        return any(e["kind"] == "chosen" and e["tile"] == trial.expect["tile"] for e in fixture)
    if trial.family == "split_scroll":
        return any(o["kind"] == "ack" and o["ok"] and o["t_us"] > last_us for o in seen)
    return _finished(trial, seen, fixture, last_us)


def install() -> None:
    """Add the families to the runner. Each trial is a new process of this file, so it has them too."""
    scenarios.FAMILIES.update(FAMILIES)
    scenarios.timeline, score.score, run.finished = timeline, judge, finished
    run.__file__ = str(Path(__file__).resolve())


if __name__ == "__main__":
    install()
    sys.exit(run.main())

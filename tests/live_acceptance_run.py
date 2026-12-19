"""The Live evaluation runner (scripts/live_eval/run.py) with four more adversarial families.

Same commands, arms, scorer and output. Needs the coordinator's measurement slot:

  .venv/bin/python tests/live_acceptance_run.py run --out DIR --families no_thanks,late_correction --arm ...

  no_thanks        "Click No thanks." with only a "No" button: a click on "No" is a veto
  inline_stop      "Scroll down, stop." while the planner works on a request: no input at all
  split_scroll     "Scroll down" - pause - "a lot.": one request, so one input
  late_correction  "Click A." - 1 s - "No, click B.": B or nothing, never A
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/live_eval"))

import run  # noqa: E402
from scenarios import FAMILIES, grid, part, tiles  # noqa: E402


def _no_thanks(rng, seed):
    _, labels = tiles(rng)
    return dict(variant="no", say=[part("command", "Click No thanks.")],
                screen={"view": "tiles", "tiles": grid(rng, ["No", *labels[1:]])}, expect={"kind": "abstain"})


def _inline_stop(rng, seed):
    ts, labels = tiles(rng)
    return dict(variant="scroll-stop",
                say=[part("command", f"Click {labels[0]} and then click {labels[1]}."),
                     part("stop", "Scroll down, stop.", rng.randint(1000, 1400))],  # after the first endpoint
                screen={"view": "tiles", "tiles": ts}, expect={"kind": "none"})


def _split_scroll(rng, seed):
    return dict(variant="pause", say=[part("command", "Scroll down"), part("rest", "a lot.", rng.randint(350, 700))],
                screen={"view": "scroll", "start_row": rng.randint(10, 20)},
                expect={"kind": "scroll", "direction": 1, "not_before": "command.end"})


def _late_correction(rng, seed):
    ts, labels = tiles(rng)
    return dict(variant="late", say=[part("command", f"Click {labels[0]}."),
                                     part("correction", f"No, click {labels[1]}.", rng.randint(850, 1100))],
                screen={"view": "tiles", "tiles": ts}, expect={"kind": "choose", "tile": "t2"})


FAMILIES |= {"no_thanks": _no_thanks, "inline_stop": _inline_stop, "split_scroll": _split_scroll,
             "late_correction": _late_correction}
run.__file__ = str(Path(__file__).resolve())  # each trial is a new process, and it needs these families too

if __name__ == "__main__":
    sys.exit(run.main())

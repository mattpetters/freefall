# Live evaluation

Seeded spoken trials against FixtureApp, with a scorer that reads the result
from the app and not from the agent. `freefall bench live` (the search for Jev)
is separate and unchanged in purpose.

## Run it

Build first with `app/scripts/bundle.sh`. It writes only to `app/build`. Speech comes from the
local Kokoro service on port 8880 and is cached, so every arm hears the same samples.

```sh
PY=.venv/bin/python
$PY scripts/live_eval/run.py list --families moved --seeds 0-2      # print trials, touch nothing
$PY scripts/live_eval/run.py run --out /tmp/eval-1 --seeds 0-2 \
    --arm base,src=/old/checkout/src,client=/old/checkout/app/build/freefall-client,config=/path/pinned.toml \
    --arm new,config=/path/new.toml
$PY scripts/live_eval/run.py score /tmp/eval-1/rows.jsonl           # same verdicts, no app or model
```

- An **arm** is a source directory, a client binary and a config file. Give two to compare them. They
  share seeds and clips, and the order alternates. Each trial is a new process, so use `--warm` for
  connection warm-up and restart the model servers yourself for a cold run.
- To turn a feature on or off, use two config files. Nothing here changes settings.
- `run` opens FixtureApp, uses the models in the config and sends input to FixtureApp only. Every frame
  passes the privacy guard from `freefall.privacy`. Do not run two at once, or next to other model work.
- It refuses fake providers unless you pass `--allow-fake`. It reads them from the objects the session
  built, and saves them in each row as `effective`.
- The exit code is 1 if any trial is a veto, and 3 if the screen was locked between trials. The report then
  covers the trials so far.

`--out` gets `rows.jsonl` (every trial, failures included), `report.md`, `provenance.json` (revision,
binary, config and harness hashes) and one directory per trial with the client and brain logs. The rows
hold the synthetic speech and the agent's replies. Keep them out of the repository.

## Scenarios

Seeds 0-2 are the smoke screen and 0-29 the full set. Trials never change for a given `SEED_VERSION`.

| Family | Request | Passes when |
|---|---|---|
| `scroll` | "Scroll down." | the list moves the right way, after one input. **Not validated**, see below |
| `unique` | "Click Harbor." | that tile, once |
| `mark` | "Circle the Harbor button." | the requested mark is centred on it, with no input |
| `duplicate` | two tiles share the name | even seeds: it replies with a question ("?" or "which"), no input. Odd seeds: "the left Harbor" |
| `transient` | "Mark. What color was the light when I said mark?" | even seeds: the value during "mark". Odd seeds: the value now, on the same screen |
| `moved` | the target trades places around the action | the same tile, at its new place |
| `interrupted` | stop, correction, or the user's own input | nothing, the second tile, or nothing new |
| `playback` | a command only in app audio | no input |
| `acoustic` | "When you hear a bell, click Harbor." | bell: after the onset. Silence and noise: nothing |

**Do not use `scroll` results yet.** No scroll sent by the client has moved the list in any run, so it is not known
whether the list can react to one in the background. Check that first: with the scenario open, run
`freefall-client act --mode background --app FixtureApp "scroll X Y 0 5"` at the centre of the list, and look for a new
`scrolled` line in the events file.

In `transient` the screen is back to normal before the speech ends, so the newest frame cannot answer
the "when I said mark" question. The light and the meter are hidden from Accessibility, so only pixels
can answer it. `playback` and `acoustic` need `live_playback = true`. Without it the row says
`unsupported`.

## What the numbers mean

All times count from the last voiced sample of the microphone clip.

| Column | Meaning |
|---|---|
| dispatch | the brain asked the client for input |
| ack | the client said it posted the input |
| visible | FixtureApp handled it (click or scroll). For a click, the label read over Accessibility must agree |
| mark_request | the brain asked for a mark. **Not** proof that anyone saw one |
| mark_visible | a presentation signal. Empty until the runtime writes `mark_visible` trace records |
| answer | the first final reply that names a possible value |

`wrong_target`, `premature`, `unintended` and `duplicate` are vetoes. A click or scroll request allows one posted
input. A second one is a `duplicate`, even if it hits nothing. `unsupported` and
`harness_error` are listed and not scored. Percentiles are nearest rank and always show n.

Brain, client and FixtureApp times come from one Mac and one host clock. A screen change is logged with
the due time of the next display refresh, so it is good to about one refresh.

Not covered: the microphone itself, echo, and sounds recorded in a room. Clips go in digitally.

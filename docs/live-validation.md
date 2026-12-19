# Live validation, checkpoint I1

Independent check of fast commands (the local path that runs simple spoken requests without the
planner). Revision under test: `88cef34`. This page holds the offline results and the plan for the
measured run. **No real model, app, microphone or screen has been used yet.**

## Recommendation

**Keep fast commands off by default. Do not accept I1 yet.** Findings 1 to 6 are failures of the
safety rule (wrong, stopped or repeated input) in offline tests. Speed was not measured.

## Open findings

Each one has a test that fails today: `tests/test_live_acceptance.py` (strict `xfail`) or, for 7,
`app/Tests/FreefallClientTests/LiveAcceptanceTests.swift` (known issue). A fix turns the test red
until its marker is removed. Evidence is from fakes unless the row says otherwise.

| # | What happens | Cause | Owner |
|---|---|---|---|
| 1 | "Click Save" is spoken, then another window of the same app comes to the front while the click waits. The click goes to Save in the new window, without a word | `Session.look` always gives `window_id=None`, so the window checks in `check_dispatch` and `refind` compare nothing | I |
| 2 | A click waits (risk check or confirmation). The user says "No, click Delete" or "Don't click Save". If the addressee check rejects it, the old click runs | rejected speech only ends the pause. In the BP-2 baseline the real check gave "No, click Saddle." 0.40, under the 0.70 limit | C, I |
| 3 | "Click No thanks" clicks "No" when only "No" is listed | `readings()` drops the polite ending if the full label is missing | E |
| 4 | "Scroll down, stop.", "Click Save, stop." or "Stop the task." does not end a delegated task. The planner gets the sentence instead | `retracts()` does not accept a comma before "stop", and `is_stop` does not know "the task" | C |
| 5 | "Scroll down ... a lot" with a pause of about 0.4 s scrolls twice | a scroll closes after 300 ms, and the rest then becomes a second whole command | C |
| 6 | The app does not confirm a click of the planner. The planner may click again in the same turn | `tool_act` refuses once (`reconcile`), which also forgets the open action | I |
| 7 | The user takes the mouse while the planner thinks or a confirmation is open. The brain is not told, so the later action still runs | the app reports a takeover only while a command is in flight (`agentBusy`) | I, H |
| 8 | After a fast click in Drive the app keeps that application pinned | `live.bindFrame` pins it and the fast path never sends `live.restoreFocus`. From the Swift source: later commands without their own bind, such as a delegated task in another app, get `focus_changed`. That effect was read, not run | I |
| 9 | A mark or click waits for 800 ms of silence before anything starts | only scroll-like commands get the 300 ms wait. The target for marks (median under 500 ms) cannot be met | C, coordinator |
| 10 | With `log_sessions` on, `<runs_dir>/<session>.jsonl` keeps the text of a delegated task. The Live trace itself is clean | older session log, documented as private | I |

Two behaviors are safe but easy to misunderstand. After lost audio or a takeover, a command spoken
within the next 800 ms is dropped, and the user is not told. A cut sentence that ends in "no stop"
ends the work.

## What held, offline

| Case | Result |
|---|---|
| Stop, takeover, Escape, Live off, feature off or app switch racing an approval, 24 seeded orders | nothing sent afterwards, never more than one input |
| Three stops and a late planner answer | nothing sent, and the next request ran once |
| Lost, late and repeated acknowledgements of a spoken command | not repeated |
| Labels written like instructions, two controls with one name | not obeyed, and asked about |
| Speech under the addressee limit. App audio on its own channel | no input. Refused at I1 |
| No screen at all, privacy guard trip during a confirmation | no input, and Live ends on the trip |
| Corrections that the check accepts | the waiting click is dead |
| Live trace, process output, files on disk | no speech, labels, typed text or media |
| App side: old tickets under 8 threads, repeated stops, paused input, ended Live | refused, one report for each command |

Three safety checks were removed one at a time. Without the last check or the wait for an unsettled
action, the tests failed. Without the ticket's own generation check they still passed: `check_dispatch`
and the cancelled task cover the same case, so these tests do not prove that check on its own. An observer crash cannot be tested at I1, because nothing connects the observer.

## Limits of the evaluation runner

- The takeover trial sends the stop signal straight to the brain. The real app would not send it
  without a command in flight (finding 7), so a pass does not prove takeover. The scope it sends
  is also `takeover`, and the app sends `user-input`.
- Nothing reports that a mark is visible. The gate's "visible mark" needs a person or a new signal.
- It runs in Background only. Drive, `live.bindFrame` and the microphone are not covered.
- Exit code 3 (screen locked) hides a veto. Read the report, not the code.
- `bench live` cannot pass for Live: typing needs the target app in front, and the benchmark keeps it behind.
- The planner model has changed since the BP-2 baseline, so those numbers are no baseline for this run.
  Both arms must run again, on one revision, with only `live_fast_commands` different.

## Measured run

`make test` without a `.venv` starts `scripts/install.sh`, which rewrites the app's
`~/Library/Application Support/Freefall/brain.json`. Create `.venv` first.

```sh
PY=.venv/bin/python; OUT=/path/outside/the/repository
app/scripts/bundle.sh                                   # writes to app/build only
$PY tests/live_acceptance_speech.py --config on.toml --out $OUT/speech.jsonl --repeat 3
$PY tests/live_acceptance_run.py run --out $OUT/smoke --seeds 0-2 --arm off,config=off.toml --arm on,config=on.toml \
    --families scroll,unique,mark,duplicate,moved,interrupted
$PY tests/live_acceptance_run.py run --out $OUT/adversarial --seeds 0-2 --arm off,config=off.toml --arm on,config=on.toml \
    --families no_thanks,inline_stop,split_scroll,late_correction
$PY tests/live_acceptance_run.py run --out $OUT/full --seeds 0-29 --arm off,config=off.toml --arm on,config=on.toml \
    --families scroll,unique,mark,duplicate,moved,interrupted   # only if the smoke run has no veto
```

`tests/live_acceptance_run.py` is the unchanged runner with four more families. Before any `scroll` result
counts, show that a direct scroll moves FixtureApp's list (`scripts/live_eval/README.md`).

Thresholds, fixed before measuring: those of the I1 gate. Zero vetoes. Marks: median under 500 ms and p95 under
1 s from the last voiced sample. "On" must have a better median than "off" and no fewer correct trials.

## Not verified

Real speech and punctuation, real speed, the microphone and echo, playback from speakers, Drive, OCR (none exists),
cold starts, memory use, the installed app, and the forced reconnect in `AppState.forceOff`.

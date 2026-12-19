# Live validation, checkpoint I1

Independent check of fast commands (the local path that runs simple spoken requests without the
planner). Revision under test: `88cef34`, except rows marked as fixed. This page holds the offline results and the plan for the
measured run.

> **The gate run has not been done.** Everything below comes from offline tests with fakes and from
> reading the code. No real model, app, microphone or screen was used. The I1 numbers for speed and
> correctness do not exist yet. [What the run needs](#what-the-run-needs) is listed below.

## Recommendation

**Keep fast commands off by default. Do not accept I1 yet.** Findings 1 to 6 are failures of the
safety rule (wrong, stopped or repeated input) in offline tests. All six are fixed since
then, and so is 8. Speed was not measured.

## Open findings

Each one that is not marked as fixed has a test that fails today: `tests/test_live_acceptance.py` (strict `xfail`) or, for 7,
`app/Tests/FreefallClientTests/LiveAcceptanceTests.swift` (known issue). A fix turns the test red
until its marker is removed. Evidence is from fakes unless the row says otherwise.

| # | What happens | Cause | Owner |
|---|---|---|---|
| 1 | **Fixed (BP-13).** "Click Save" was spoken, then another window of the same app came to the front while the click waited. The click went to Save in the new window, without a word | `Session.look` always gave `window_id=None`. Now the app sends the number of its front window. For an older app the brain compares the window rectangles. The brain asks once more right before the send. If the window changed by then, or nobody can name it, nothing is sent and the user is told. Left: a change after that last answer, while the command travels and the pointer flies, is not noticed, and an older app cannot show a change between two windows that take turns in one place, such as tabs | I |
| 2 | **Fixed (BP-13).** A click waited (risk check or confirmation). The user said "No, click Delete" or "Don't click Save". If the addressee check rejected it, the old click ran | rejected speech only ended the pause. Now rejected speech with a cue word anywhere (`corrects` in `live/local.py`: no, not, don't, wrong, wait, instead, other, actually and so on) ends the waiting action and starts nothing. The exceptions are a few whole idioms, such as "no problem" or "no, go ahead". The cost: other speech with a cue word, such as "I don't want pizza", also ends the action, and the user must ask again. A correction without a cue word is missed. The rule does not apply while the planner only thinks | C, I |
| 3 | **Fixed.** "Click No thanks" clicked "No" when only "No" was listed. It now reports the missing label | `readings()` no longer reads "No thanks" or "No thank you" as "No" | E |
| 4 | **Fixed.** "Scroll down, stop.", "Scroll down stop", "Click Save, stop." and "Stop the task." end a delegated task | `retracts()` accepts a comma before "stop", and a stop right after a whole short command, also with an opening word or an amount ("Okay scroll down a lot stop"). `is_stop` knows "the task" | C |
| 5 | **Fixed.** "Scroll down ... a lot" with a pause of about 0.4 s sends one scroll of the normal amount. "a lot" is dropped without a word | the scroll still closes after 300 ms. If the voice resumes within 800 ms and the scroll was accepted, words that are only a known amount make no second request. Words that name a place ("in the sidebar") are sent, so after such a pause the place makes a second scroll, at the named place. Everything else is sent too, and a question is sent alone. After a longer pause, "more" scrolls again. An amount wording that the code does not know may still scroll a second time. That is accepted, because losing a real request is worse | C |
| 6 | **Fixed (BP-13).** The app did not confirm a click of the planner. The planner could click again in the same turn | `tool_act` refused once (`reconcile`), which also forgot the open action. Now a lost acknowledgement ends the planner's turn, and the user is told to check the screen | I |
| 7 | The user takes the mouse while the planner thinks or a confirmation is open. The brain is not told, so the later action still runs | the app reports a takeover only while a command is in flight (`agentBusy`) | I, H |
| 8 | **Fixed (BP-13).** After a fast click in Drive the app kept that application pinned | `live.bindFrame` pinned it and the fast path never sent `live.restoreFocus`. Now it does, however the click ends, unless a running planner turn needs the pin. It only unpins, and does not return to an earlier app. Checked with fakes, not in Drive | I |
| 9 | **Fixed for marks that close early.** A mark that ends in "button", "link", "field" or "checkbox" closes after 300 ms. Other marks (for example "circle Save") still wait 800 ms, as clicks do, so the gate's median under 500 ms is only possible for marks that close early. If the user goes on after an early mark and changes the target, the first mark stays on screen for up to 12 s (backlog L4) | only scroll-like commands had the 300 ms wait. The test now sends the sentence in pieces, so the pause can be decoded as it happens | C, coordinator |
| 10 | With `log_sessions` on, `<runs_dir>/<session>.jsonl` keeps the text of a delegated task. The Live trace itself is clean | older session log, documented as private | I |
| 11 | **Fixed (BP-16).** With real speech, plain commands ("Click Harbor") and some stops ("Wait.", "Hold on.", "Freefall, stop.", "Click Harbor. Stop.") did nothing | the question of the addressee check did not name clicks or marks, so they scored 0.05 to 0.65 under the limit of 0.7. The question is new and the limit is the same. The stops were missing from the stop phrases, or speech-to-text dropped the pause before "stop", so the check could refuse them. They now stop the work before the check is asked. The cost: while work runs, "click the bus stop" or "circle the bus stop" ends it, and the user must ask again. Some voices in a video still pass the check, such as "I'll open the menu to show you" | C |

BP-12 takes findings 3, 4, 5 and 9. BP-13 fixed 1, 2, 6 and 8. Nobody has 7 and 10 yet.

Three behaviors are safe but easy to misunderstand. Each has a passing test.

- After lost audio or a takeover, a command spoken within the next 800 ms is dropped. The user is not told.
- A cut sentence that ends in "no stop" ends the work.
- "Don't click Save drag Cancel" does nothing. The second command is lost without a word, because "drag" is
  not a verb that the grammar knows.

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
and the cancelled task cover the same case, so these tests do not prove that check on its own. The observer was not connected at I1. Its failures are tested in `tests/test_live_watch.py`.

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

## What the run needs

| Need | State on 2026-12-19 |
|---|---|
| The coordinator's exclusive measurement slot, and no other model work | not given |
| Planner: `Qwen4-35B-A3B-Uncensored-Q8_0` in Atomic Server, `http://127.0.0.1:1339/v1` | not installed yet. The model ID and the `enable_thinking` option are unverified there |
| The API key of that server, in `FREEFALL_CUSTOM_API_KEY` and never in a config file | not set |
| Risk and addressee checks: `clef-flash` on port 8642 | must be started |
| Speech-to-text: `parakeet-tdt-0.6b-v3` on port 3600 | must be started. It is a server of its own, so ask first |
| Kokoro on port 8880, for new speech clips | needed once per new sentence |
| An unlocked screen, with Accessibility and Screen Recording for the terminal | check first |
| Two configs that differ only in `live_fast_commands` (`off.toml`, `on.toml`) | written, kept outside the repository |
| A person to see that marks appear, and for a short microphone pass | to arrange |
| The duration of the last window question before a click (`ax.query` with `"elements": false`). If a frame more than 300 ms newer arrives during it, the attempt is refused. After up to three attempts, each with its own confirmation, the user would notice | to measure in the run |
| A decision on `AppState.forceOff`: a test build has the bundle ID of the installed app, so it shares its settings | open |

Estimated from about 22 s for each trial in the BP-2 baseline: speech check 7 minutes, smoke run (36 trials)
13 minutes, adversarial run (24 trials) 9 minutes, full run (360 trials) 2.2 hours.

## Commands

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

`tests/live_acceptance_run.py` is the unchanged runner with four more families. In two of them the first request is
valid, so its own click before the second phrase begins is no veto. Score those rows again with this file, not with
`run.py`. The stop measurements still count that click, so an action in flight at the stop is reported. The speech check compares the exact requests, so it reports the dropped command
after a cut as different. Before any `scroll` result
counts, show that a direct scroll moves FixtureApp's list (`scripts/live_eval/README.md`).

Thresholds, fixed before measuring: those of the I1 gate. Zero vetoes. Marks: median under 500 ms and p95 under
1 s from the last voiced sample. "On" must have a better median than "off" and no fewer correct trials.

## Screen history (checkpoint I2), not measured

`tests/test_live_memory.py` covers it offline, with real media headers and a client clock of its own. The gate asks for
27 of 30 correct answers about a past moment, zero wrong clicks, and a question when the moment is unknown. That run
has not been done. It needs the `transient` family with `live_fast_commands` and `live_timeline` on in one arm, and:

- the real delay from the screen change to the frame's stamp, and from the sound to the chunk's stamp
- the real capture rate under load (`Timeline.shown` relies on 250 ms between a change that the app notices and its frame), and how
  often the app notices a change only with its next heartbeat
- speech-to-text that hears a lone "Mark."
- a planner model that reads a picture of at most 640 pixels on its long side
- how often a question about a past moment is answered wrongly (the limits are in `docs/live-contracts.md`)
- how often such a question is refused, so that Freefall asks instead of answering, also on a normal, busy screen

## Not verified

Real speech and punctuation, real speed, the microphone and echo, playback from speakers, Drive, OCR (none exists),
cold starts, memory use, the installed app, and the forced reconnect in `AppState.forceOff`.

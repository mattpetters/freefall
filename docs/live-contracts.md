# Live event contracts, version 1

The experimental Live paths (fast commands, screen history, app audio, the
audiovisual observer) share the types in `src/freefall/live/contracts.py` and
the redacted trace in `src/freefall/live/trace.py`. Fast commands run in local
Live (see [Fast commands at run time](#fast-commands-at-run-time)), and so does the screen
history (see [Screen history at run time](#screen-history-at-run-time)). App audio and the
observer run with it (see [live-observer.md](live-observer.md#in-live)). All four are off by default.

## Example

```python
import io
from dataclasses import replace

from freefall.clock import SessionClock
from freefall.live import contracts as c
from freefall.live.trace import TraceKind, TraceWriter, stopwatch

clock = c.SessionMicros(SessionClock())
out = io.StringIO()  # a file opened for append in real use
trace = TraceWriter(out, "s_1", clock)
now = clock.now_us()


def header(source, seq):
    return c.Header(session="s_1", source=source, seq=seq, span=c.Span(start_us=now, end_us=now),
                    uncertainty_us=40_000, basis=c.Basis.CLIENT, received_us=now)


speech = c.SpeechUpdate(header=header(c.Source.SPEECH, 1), utterance_id="utt:1", generation=0,
                        state=c.SpeechState.FINAL, text="mark Save", directed=True, complete=True)
assert c.load_event(c.dump_event(speech)) == speech  # JSON, for fixtures and replay only

intent = c.Intent(id="intent:1", utterance_id="utt:1", generation=0, kind=c.IntentKind.MARK, target="Save")
frame = c.FrameRef(header=header(c.Source.SCREEN, 1), width=1280, height=800,
                   display_id=1, geometry_rev=0, target_rev=0)
with stopwatch() as took:
    proposal = c.TargetProposal(
        id="target:1", intent_id=intent.id, generation=0, frame=frame, window_id=7, identity="AXButton/Save",
        box=c.Box(x0=10.0, y0=10.0, x1=90.0, y1=30.0), confidence=0.98, route="ax",
        expires_us=now + 2_000_000)
trace.emit(TraceKind.BIND, proposal, duration_us=took.us)

# The last check before input. Read every field of the state now, not earlier.
state = c.DispatchState(session="s_1", generation=0, now_us=clock.now_us(), paused=False,
                        newest=frame, window_id=7)
assert c.check_dispatch(speech, intent, proposal, state) is None
trace.emit(TraceKind.DISPATCH, proposal, action_id="action:1")

# The user said stop: the generation moved on, so the same action is refused.
refused = c.check_dispatch(speech, intent, proposal, replace(state, generation=1))
assert refused.reason is c.Reason.STALE_GENERATION
trace.emit(TraceKind.CANCEL, refused, generation=0, action_id="action:1")
assert "Save" not in out.getvalue()
```

## Time

| Value | Meaning |
|---|---|
| `span` | When the thing happened, in integer microseconds on the brain's session timeline (zero is the start of `SessionClock`). |
| `uncertainty_us` | Each end of `span` may be wrong by this much. Always set. |
| `basis` | How `span` is known: `capture`, `samples`, `client`, `receipt` or `synthetic`. |
| `received_us` | When the brain received it. It is not the capture time. |
| `RawStamp` | A reading of any other clock. Subtracting stamps from two clocks raises an error. |
| `duration_us` | How long a step took, from `stopwatch`. It is not a point in time. |

The app and the brain each have a session clock that starts at zero, at
different moments. Never use the app's numbers as session time. Convert them to
`RawStamp(clock="client", us=to_us(ts))` and place them with a `ClockMapper`.
If no mapping exists, the mapper returns `Abstention(UNMAPPED_CLOCK)`. A producer
may then use the arrival time with `basis=receipt` and a wide uncertainty.

What the app stamps today (from the Swift source, pinned by `mediaIsStampedWithTheSessionClock`. The
delays before the stamp are not measured):

- Microphone chunks (media kind 2) carry the time of sending, after capture.
  With `live_timeline` the brain places each chunk by that stamp and its sequence number, before the
  audio queue. Without it, the stamp is ignored and the arrival time counts.
- Frames (kind 1) carry the time after JPEG encoding, not the display time.
  `Session.media` keeps it as `meta["client_ts"]`. `Frame.t` is the arrival time. With `live_timeline`
  the stamp sets the time in the `FrameRef`.

Both are `basis=client`.

## Rules

1. **Who may authorize input.** Only a `SpeechUpdate` that is final, directed,
   complete and of the current generation. Its source is `speech`, which means
   recognized from the microphone and from nothing else. `Evidence.value`
   (screen text, sounds, observer answers) is untrusted data. Never place it
   where a model reads instructions.
2. **Speech states.** Each update replaces the whole text of its utterance.
   `stable` means all of `text` is settled, so read-only preparation may start.
   `cancelled` carries no text.
3. **Generation.** The runtime (task I) owns one counter per session. It adds one
   on every stop, takeover and correction. Call `require_current` after every
   await, and drop the result if it raises. Pass it the speech, intent or proposal
   that you awaited on. An `Abstention` or `Evidence` result has no generation, so
   passing the result itself always raises.
4. **Interruption.** `suspected` pauses dispatch and keeps the generation.
   `confirmed` carries the new generation and needs a kind. `dismissed` resumes.
   Stop and takeover never wait for a planner.
5. **Frames.** `header.seq` is the sequence number from the media header, so it
   also works with `live.bindFrame`. Create a `FrameRef` only after the privacy
   guard admits the frame. Media bytes travel beside the reference.
6. **Revisions.** `geometry_rev` changes on any move, resize, crop or scale change.
   `target_rev` changes when the captured app, window or privacy scope changes.
7. **Dispatch.** `check_dispatch` adds to the safety gate, confirmations and
   `live.bindFrame`. It replaces none of them. It requires a proposal re-found on
   the newest frame. `max_frame_lag_us` can relax that, at the cost of acting on
   an older frame. The newest frame must be at most `max_frame_age_us` old. The
   default is 1.5 seconds, because the app resends an unchanged screen every second.
   This refuses input when capture stalls or the privacy guard drops frames. The
   planner's own actions keep their existing checks.
8. **Not knowing.** Return `Abstention` with a reason. Never return a guess with low
   confidence in place of one. A lookup that touches a `Loss` returns `GAP`.
9. **Armed sounds.** A sound only fires an action the user already asked for. Keep
   the arming `SpeechUpdate` and `Intent`, and pass those to `check_dispatch`.
10. **IDs.** A fixed prefix and a number or hex token, such as `utt:3` or
    `screen:1f`. `Header.id` writes the sequence number in hex.
11. **Sequence numbers.** Each source has exactly one counter per session, so
    `Header.id` names one observation. `mic` counts microphone chunks only.
    `speech` is one counter shared by `SpeechUpdate` and spoken `Interruption`
    events. Two producers must never number the same source separately. The one
    permitted repeat is lookup `Evidence` about a frame: it carries that frame's
    number, and its ID names the frame.

`dump_event` writes speech and labels in clear text. Use it for synthetic fixtures,
never for logs. `repr` and validation errors leave private text out.

## Interfaces

| Protocol | Built by | Purpose |
|---|---|---|
| `SpeechStream` | C | Microphone audio in, speech updates and interruptions out |
| `ClockMapper`, `TimelineIndex` | D | Clock mapping and bounded screen history |
| `IntentParser`, `TargetResolver` | E | Local grammar, target proposals and re-finding |
| `SoundCueDetector` | F | Armed sound cues |
| `AVObserver` | G | Optional observer answers as `Evidence` |
| `Clock`, `TraceWriter` | A | Session time and the trace |

`TimelineIndex.clear()` is synchronous. The buffers must be gone when it returns.

## Settings and media extension

The four settings are `live_fast_commands`, `live_timeline`, `live_playback` and
`live_observer`. All are off by default. `effective_settings` applies the rule
that playback and the observer need the timeline. Only a literal `True` enables
a setting. The config fields `live_observer_url` and `live_observer_model` name the
observer's model server. Both are empty by default, and the observer then reports `unavailable`.

Tasks F, H and I have confirmed the media extension: both capabilities, kind 4 for
app audio, and the unchanged 13-byte media header. The app lists `live.playback.v1` in
`session.create`. Nothing advertises `live.timedMedia.v1` yet.

| Capability | Promise |
|---|---|
| `live.timedMedia.v1` | Kind 1 stamps are the display time. Kind 2 stamps are the time of the first sample. All use the app's session clock. |
| `live.playback.v1` | The app can send media kind 4: app audio, PCM16LE, 24 kHz, mono, with its own sequence numbers. |

The brain accepts kind 4 only if the app advertised it, the effective setting is
on, the brain asked for it, and the connection is loopback. The brain asks with
`live.playback` `{id, on, app}`. The app answers with `live.playback` `{id, state, reason}`, where the state is
`on` or `ended`. It refuses any app other than the session's target that the user allowed in Settings, and a brain on
another machine. The capture ends on `on: false`, Stop, Live off, a changed setting or a closed connection. Kind 4 never
reaches speech-to-text. An app without these capabilities keeps today's behavior.
An incompatible change gets a new name ending in `.v2`.

Task F added two clarifications about kind 4:

1. A kind 4 stamp is always the time of the first sample, even when the app does
   not advertise `live.timedMedia.v1`. An `AudioAligner` (task D) for playback
   therefore needs `stamp_at_end=False`.
2. When capture loses audio, the app skips one kind 4 sequence number. The aligner
   then reports a `Loss` and re-anchors, even for a gap under its 200 ms threshold.

### `live.settings.v1`

With this capability the brain sends `live.settings` with the revision and the real
state of every setting: after `session.create`, after each request, and when Live
starts or stops. The app sends `live.settings` with a higher `rev` to change them.
Older revisions and malformed requests change nothing, and are answered with the
current state. `Config.live_request` gives the settings of an app that sends none.

| State of `live_fast_commands` | Meaning |
|---|---|
| `off` | Not requested. Its tasks have ended and its memory is cleared. |
| `ready` | Requested. It starts with Live. |
| `on` | Running. |
| `unavailable: missing` | Local Live has no check that speech is meant for Freefall. |
| `unavailable: unsupported` | A cloud Live provider runs. It hears and plans by itself. |

`live_timeline` has the same states. Only fast commands use the history, so it runs with them or not at
all: with `live_fast_commands` off it reports `unavailable: missing`.

### `live.dispatchFence.v1`

The brain's last check happens before the command crosses the socket. With this
capability the app checks again, on its input queue, right before it posts input.

1. The brain sends `live.dispatch {"generation": 4, "paused": false}` whenever either
   value changes, and always before the first command of a generation.
   `"generation": null` ends the rule.
2. A command of a Live request carries `live_generation`. The app refuses it with
   `superseded` if the generation is another one, and with `paused` while the user
   may be interrupting. Nothing is posted in either case.
3. Stop and takeover on the Mac invalidate queued input at once, without the brain.
4. After the nack, the app still sends one result for every cut-off command that has a
   `live_generation`: the real result if it ran, else `superseded`. The brain waits up to
   one second for it before the next action. If none comes, the brain says that it
   cannot tell, and does not repeat the action.

Commands without `live_generation` (planner tasks, MCP, older brains) behave as before.
An app without the capability gets no `live.dispatch`, ignores the extra field, and
relies on the brain's check alone.

## Fast commands at run time

```text
microphone -> LocalSpeechStream -> FastCommandParser -> LocalTargetResolver -> Ticket -> app
                                        |                      |
                                        +---- planner <--------+  (complex request, or no match)
```

- `LiveAgent.use_fast(on)` switches it. Off returns only after its work has ended. A
  delegated task is not part of that work: it runs on in both directions.
- `Session.live_act(lines, guard=Ticket(...))` is the only way to send input for a request.
  The safety gate and the confirmation come first. Then `LiveAgent.clear_to_send` waits
  for silence, finds the target again, calls `live.bindFrame` in Drive, and runs
  `check_dispatch` with no wait before the send.
- A mark only draws. A select is one click. A scroll goes to its target, or to the
  middle of the front window. Each runs at most once. A refused attempt is tried again
  up to three times, because it sent nothing.
- A request belongs to the app that was in front when the user began to speak. If another
  app comes to the front before the send, the request is refused for good.
- A click also belongs to one window of that app. `ax.result` and `ax.elements` carry `window_id`, the
  number of the front window. 0 means that the app cannot say, for example because it changed during
  the read. An older app sends no `window_id`. Then the front rectangle in `windows` stands for the window,
  unless two windows have the same one. If the window is unknown, the user is told and nothing is sent.
  The last step before the send, after the bind, asks the app for its windows again (`ax.query` with
  `"elements": false`; an older app answers in full). A change after that answer is not noticed.
- Speech that the addressee check rejects never starts anything. If it sounds like a correction while an
  action waits or is on its way, it ends that action and advances the generation.
- If the app does not confirm a planner action, the planner's turn ends. It does not try again.
- In Drive, a fast command sends `live.restoreFocus` after its `live.bindFrame`, however it ends. With
  `"restore": "no"` the app only unpins and does not return to an earlier app. An older app ignores that field.
- If several elements match, Freefall asks. If none does, the planner gets the request.
  Once a target was found and then lost, Freefall says so and does nothing.
- A tool call from a planner reply that comes after a stop, takeover or correction is refused.
- Targets come from accessibility only. No text recognition (OCR) is connected.
- Without `live_timeline`, frames and sound carry their arrival time (`basis=receipt`) with an
  assumed uncertainty of 200 ms.

It needs a `local:` Live provider and a decider that checks speech. In the Mac app, only
the app's own switch counts: the app sends its settings when it connects, and they replace
the config. Switching it off changes a running session at once, and Live goes on without it.
For a client that sends no settings, such as a test runner, use `live_fast_commands = true`
in the config or `FREEFALL_LIVE_FAST_COMMANDS=true`. That needs a restart of the brain.

## Screen history at run time

With `live_timeline` on, `Session.history` (`live/history.py`) keeps the last 8 seconds of the screen and of
what was said, in memory only. It answers requests about the moment when the user said something:

| The user says | What happens |
|---|---|
| "Mark." | Freefall confirms it. Any other words can name a moment too, also words that were not for Freefall. |
| "What color was the light when I said mark?" | The planner's model gets that one old picture and the question, with no tools and no chat history. Its answer is shown. |
| "Click the Save button that was there when I said mark" | The old screen only says which element is meant. It is found again on the newest frame, and only that place is used. The risk check, the confirmation and the last check are the same as for every click. |

- The moment is the middle of the spoken words. If anything else was said with them, also "okay" or "please", they can
  be anywhere in it, so the uncertainty grows by half the utterance.
- `Timeline.shown` gives the picture that was on screen then. Between two equal sightings it counts as unchanged.
  Before a different one, it counts only if the new picture came more than 250 ms after the moment, plus the
  uncertainty, and the app seems to have seen the change: it reported one, all differences are inside `changed_rect`,
  and the brain finds no part that is too faint in the app's brightness (a step of 8 of 255 or less; the app's own step is 6). The app compares brightness at a grid of points. It
  misses a change from red to an equally bright green, or a very small one, and sends it up to a second late, with a
  heartbeat or with another change. If the brain finds such a part, Freefall asks. It does not find every one (limit 2).
  It also asks while there is no next sighting. Colorful changes of a large area often have such a part, so they lead to more questions.
- Three limits remain, and in each the answer can be wrong:
  1. A change that the app misses and that is undone before the next sighting leaves no trace.
  2. `changed_rect` is one box around everything that the app noticed. A small bright detail between the app's sample
     points (about 5 pixels apart), or a faint change within about 8 pixels of a noticed one, can be inside it and
     still have come up to a second earlier. The same holds for a small shape (about 12 to 16 pixels) that changes
     colour at equal brightness: JPEG colour bleed can make it look noticed. In a review test with random colours of
     equal brightness, about 11 of 656 such cases were dated wrongly. A very slow fade inside such a box is dated
     wrongly too, because the app compares captured frames and the brain compares sent ones. The brain cannot tell.
  3. A client that sends fewer than 4 frames a second must say so first, because nothing reports the rate today.
- Freefall asks, and sends nothing, if the words were not heard or were heard twice, if the screen changed around that
  moment, if frames are missing or were held by the privacy guard, if the moment is too old, or if the element is not on
  the screen now. A stop stops, and "don't ..." does nothing. None of these requests falls back to the planner, which sees only the present. Any change counts, also a blinking
  cursor, so a busy screen leads to questions.
- Only wordings with "when I said ..." or "at the moment I said ..." count as a request about the past. Other wordings,
  such as "a moment ago", go the normal way and see the present.
- Only frames that the privacy guard admitted get in. A held frame leaves a `Loss`, so nobody claims to know that time.
- The memory is cleared at once, before anything else runs, on a guard trip, a stop or takeover, another app in front
  (without a target app), another display, Live off, a closed connection, and when `live_timeline` or
  `live_fast_commands` goes off. An answer in progress is dropped, and the user is told unless they ended it or Live ended. A new connection starts empty.

To go back, switch "Screen history" off in the app, or set `live_timeline = false` for a client that sends no settings.
It takes effect in the running session, and arrival times count again.

## Trace

One JSON record per line: `speech_start`, `speech_end`, `partial`, `intent`,
`lookup`, `planner`, `bind`, `dispatch`, `ack`, `mark_visible`, `verify`,
`cancel` and `drop`. `dispatch` means input was requested, `ack` that the app
posted it, `mark_visible` that a mark was presented, and `verify` that the outcome
was checked. Do not write one in place of another.

No field accepts free text. `count` holds characters for speech, candidates for an
abstention and lost items for `drop`. Invalid fields raise `ContractError`. A disk
error stops the trace, prints one line and leaves the session running.
`read_trace` rejects damaged, missing, reordered or mixed-session records.

Set `log_sessions` to write one file per session with Live:
`<runs_dir>/live-trace/<session>.jsonl`. It is off by default. The old speech path writes
`speech_start`, `speech_end`, `planner`, `dispatch`, `ack` and `verify`, so the two can
be compared. `lookup` is written for each request about a past moment. Nothing writes `mark_visible` yet.

## Fixtures

`tests/live_fixtures` has `FakeClock`, `load()` and one synthetic session in
`correction_v1.jsonl`: a brief screen change, a late frame, lost frames, a spoken
correction and a final result that arrives too late. `correction_v1.trace.jsonl`
is the trace that session must produce.

## Changing a contract

Ask task A. Both versions are 1. Readers reject unknown fields and versions, so
any new field needs a version bump and new fixtures.

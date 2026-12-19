# Local audiovisual observer (experimental)

**Status: connected to local Live, off by default, not yet tried with a real screen, voice or speaker.**
See [In Live](#in-live) and [Try it](#try-it). The model was measured once on synthetic media (2026-12-18). It
answered every color question correctly in about 0.2 s. It gave no benefit that
the screen history and sound cues do not already give. Its cost to the planner
has not been measured yet. The numbers are for MiniCPM-o 4.5 on its own local
server, the only model that the observer is documented for.

The observer shows a local model one JPEG, and optionally one second of audio,
once a second. It asks one question with a fixed list of answers. Each answer
becomes `Evidence`, with the frame and audio it came from and an expiry time.

It cannot act. It has no tools, no speech output and no say over transcripts.
Its answers are untrusted data, like text read from the screen.

## In Live

The code is `src/freefall/live/watch.py`. The user sets the question by voice:

| The user says | What happens |
|---|---|
| "Tell me when the light turns red" | The observer is asked once a second: `Is this true now? "the light is red"`. The answers are yes and no. |
| "Mark it when the music starts" | The same, with "the music is playing". |
| "Did the light turn red just now?" | Freefall answers from the observer's own answers of the last 8 seconds. |
| "Stop watching" | The request ends. "Stop" also ends it, and so does "stop looking for the light" while the light is watched. "Stop looking for" anything else goes to the planner. |
| "What did you click just now?", "Did your click work just now?", "Why did that fail just now?" | Not for the observer. These go to the planner, as before. |
| "Tell me when the meeting is", "... when the song was released" | Asks for a time. This goes to the planner, as before. |
| "Tell me when it changes", "... turns red and click Save", "... blinks three times" | Freefall says that it cannot watch for that. It starts nothing. |

**The choice.** Every question has the same two answers, yes and no. A short list of verbs in `watch.py` changes
the user's sentence into a statement that one picture, or one second of sound, can show. No model does this
step. Change, comparison, count, order, duration and double conditions do not fit, so Freefall refuses them in words.
It knows them from a list of words, such as "louder" or "twice". "The lower light turns red" is accepted, because
"lower" only names the light there. A comparison with a word that is not on the list gets
through, and is then watched as if one look could show it. Freefall always shows the statement, so the user can see this.
"Click Save when the light turns red" is not a request for the observer. It goes to the planner, as before.

Rules:

- A sentence goes to the planner, as before, unless it clearly is a watch request or a question about what was seen or
  heard. Questions with "you", "your", "I" or "my" are about somebody's work, except "did you see it?".
- One request at a time. A new one replaces the old one. It ends after 5 minutes, or 1 minute after the first yes.
- The first yes is reported once, with the time since then if that is 2 seconds or more.
- A question about the last seconds counts only answers to the same statement, and only clear ones. "Not that I
  saw" also says how often Freefall looked. If the question is about something that nobody watched, Freefall says so.
- If the speech check was unsure that the user spoke to Freefall, nothing starts and Freefall asks.
- Requests with "when I said ..." still go to the screen history.

**What appears on the screen.** Nothing is spoken.

| Result | Mark | Text |
|---|---|---|
| The first yes of the observer | Yes: a frame around the whole picture, 12 s, with the statement | Yes |
| The next sudden sound from the app (app audio without the observer) | Yes, the same frame | Yes |
| No, "unknown", an unsure answer | No | No |
| The answer to "did ... just now?" | No | Yes |
| Request accepted, refused, ended or expired. Server missing or not answering | No | Yes |

The frame is around the whole picture because the observer cannot say where something is.

**What it can never do.** `watch.py` has no path to a click, key or scroll. The text holds fixed words and the user's
own statement, never words of the model. Observer answers do not go to the planner or into the user's transcript.

**Sound.** With `live_playback` on and running, the observer hears the target app. Otherwise it hears the microphone.
It never hears both. If the target app sends no sound for 1.5 s, the observer goes on with pictures alone.
App audio goes to the observer and to the sound cue (`acoustics.py`), and nowhere else.
With `live_playback` on and no observer, only "when the music starts" and similar requests work. Freefall then marks
the next sudden sound, and says that it cannot tell what kind of sound it is.

**When it forgets.** On another app in front (without a target app) or another display, the memory is cleared, and the observer drops all media
and unread answers and goes on with the new picture. On a stop, the request ends. On a privacy guard trip, Live
off, a closed connection or a changed setting, the observer, its tasks and the app audio end. Nothing is kept
for the next session.

**When the server fails.** Freefall checks every 5 seconds whether the server answers, and Settings shows the result. If
it stops during a request, Freefall says so once and keeps trying. Commands do not wait for the observer.

## Try it

This needs the Mac app and the brain from the same revision. The app must advertise `live.playback.v1` for app audio.

1. Build both, with `make app` in the checkout that the app uses. This writes the path of that checkout
   to the app's `brain.json`. The app is `app/build/Freefall.app`.
2. Start the model server: `scripts/live_observer/serve.sh run /Volumes/seagate2tb/freefall-observer`.
   The first start from that drive took about 10 minutes.
3. Add to `~/.config/freefall/config.toml`, above any `[section]`:

   ```toml
   live_observer_url = "http://127.0.0.1:18791"
   live_observer_model = "/Volumes/seagate2tb/freefall-observer/model"
   log_sessions = true   # optional: one trace per session, without words or media
   ```

4. Quit and reopen Freefall, so that the brain reads the file. Use local Live.
5. In Settings, switch on fast commands, screen history and the observer. Sound from the target app also needs
   Background mode with a target app, because Freefall never records the whole Mac.
6. Start Live. Settings must say "Running." for the observer. Then say "Tell me when the light turns red."

To go back, switch the observer and the app audio off in Settings. This takes effect at once, also during Live. Then stop the
server with Control-C. To undo all of it, also remove the two `live_observer_` lines.

### What only a real run can show

- Whether the answers are right on real screens. A "yes" is a bare claim by the model, and a wrong one is shown as a mark.
- Whether the model can say that sound is absent. In the measurement below it probably never did.
- Whether the planner becomes slower while the observer runs.
- Whether one look a second and a frame around the whole screen feel good enough.
- The delay from the real event to the mark.
- Whether macOS gives the app's sound without a new permission prompt.

**Echo, with the Mac's built-in speakers and the laptop microphone** (no headphones, and no Bluetooth speaker). Sound from
the Mac reaches the microphone, so check all of these:

1. Play a video in which somebody says "click Save" or "stop". Freefall must do nothing. Count every command and every
   "Was that for me?". Nothing but the check for speech that is meant for Freefall (code name: addressee
   filter) protects against the copy in the room.
2. Speak a command and a "stop" while the video plays. Freefall must still hear them.
3. Start a click that needs confirmation while the video plays. Speech from the speakers can hold it back. It must not
   cancel or approve it.
4. With app audio off, say "Tell me when the music starts" and play music. The observer then hears it through the microphone.
5. With app audio on, do the same. Compare the delay and the wrong answers.
6. Say "Tell me when you hear a bell" with no bell. Your own voice or room noise must not count as one.

`tests/test_live_watch.py` covers a part of this with generated sound: app audio alone is never transcribed
(`test_app_audio_is_never_speech`), a quieter copy in the microphone gives no command when the filter says no
(`test_speakers_in_the_room_do_not_give_commands`), and the observer hears one source
(`test_the_observer_hears_one_source`). In these tests the filter's answer is scripted. They do not show that the
real filter turns the echo away.

## Use in code

```python
from freefall.live import observer
from freefall.live.contracts import Evidence, SessionMicros, Source

obs = observer.create(
    {"live_observer": True, "live_timeline": True},  # both, or create() returns None
    "http://127.0.0.1:18791", "/path/to/DIR/model",
    SessionMicros(session_clock), session_id,
    "What color is the status light?", ["red", "green"],
    audio=Source.PLAYBACK,  # or Source.MIC, or None for frames only
    numbers=observer_numbers,  # one itertools.count(1) per session
)
obs.offer_frame(frame_ref, jpeg)  # after the privacy guard. False = not taken
obs.offer_audio(audio_ref, pcm)   # only the source named above is accepted

async for item in obs.observations():  # one reader; ends on close()
    if isinstance(item, Evidence):
        timeline.add(item)

obs.pause()   # forget all media and unread answers now, and stop asking
obs.resume()
await obs.close()
```

Keep one `itertools.count(1)` for each session, and pass it to every observer in that
session. Without it, a second observer repeats the IDs of the first.

Call it from the event loop. Offers never wait for the model. For tests, pass
`ReplayTransport([Reply("red", 0.9), TimeoutError()])` to `Observer` directly.

To turn it off, set `live_observer` to false and stop the server. Nothing else
depends on it.

## What one answer covers

- With audio, a window is one second of unbroken audio. It uses the newest frame
  captured in that second, or up to 0.5 s before it.
- Without audio, or when an app played nothing for 1.5 s, each window is one frame. A frame is taken when at least 0.9 s has
  passed since the last one taken, so a frame that comes a little early still counts.
- The span covers the media that was sent. `source_ids` names the one frame that
  was seen, and the audio chunks.
- **One frame a second misses short changes.** A 200 ms flash usually falls
  between frames. An answer says what its own frame showed. It never says that
  nothing else happened. Use the screen history for brief changes.
- `confidence` is the model's probability for the exact answer text. It is not
  calibrated. Answers under 0.6 are dropped.

## When something goes wrong

| Event | Result |
|---|---|
| Model is slow | The newest waiting window is kept. Each older one is a `Loss(queue_full)`. |
| No reply in 2.5 s | `Abstention(timeout)` |
| Server missing or connection lost | `Abstention(unavailable)`. The next window tries again. |
| Redirect, HTTP error, oversized or malformed reply, answer not on the list | `Abstention(error)` |
| Model says "unknown", or is unsure | `Abstention(low_confidence)` |
| Reply arrives after its expiry (3 s after capture, 8 s in Live) | `Abstention(expired)` |
| No usable frame | `Abstention(missing)`. The model is not asked. |
| macOS reports memory pressure | `Abstention(unavailable)`. The model is not asked. |
| Audio chunk lost, or its clock jumps | `Loss`, from the start of the dropped audio to the start of the next chunk. Audio from both sides is never joined. |
| Nobody reads the answers | The newest 32 are kept. |

Every `Loss` has source `observer`. It means that the observer skipped that time.
The screen and audio themselves may have arrived, so do not treat it as a gap in them.

## Privacy

- The address must be `http://` on this Mac. Redirects and proxies are refused.
- Media stays in memory, here and in the server as `serve.sh` starts it. That script
  turns off the network, the prompt cache and the image cache.
- Keep the server's `--log-level CRITICAL`. At `ERROR` it can log a whole rejected image.
- Error text never quotes a reply, a frame or a label.

## Model server

| | |
|---|---|
| Model | [openbmb/MiniCPM-o-4_5](https://huggingface.co/openbmb/MiniCPM-o-4_5), Apache-2.0 |
| Files used | [mlx-community/MiniCPM-o-4_5-4bit](https://huggingface.co/mlx-community/MiniCPM-o-4_5-4bit), revision `592c09d85e7bffbc8f8e45a417aa8e9a96119814` |
| Storage | 6.14 GB of weights, plus about 0.2 GB of Python packages to download (more when unpacked) |
| Runtime | [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) 0.8.4, its own environment, pinned in `scripts/live_observer/requirements.txt` |

These files hold the vision, audio and language parts. They leave out speech output.

Two other runtimes were checked on 2026-12-15 and not used. The llama.cpp-omni
server writes every image and audio chunk to a temporary folder. In mainline
llama.cpp, the change that added MiniCPM-o 4.5 was titled "vision only", and no
audio support for it was found in the source.

```bash
scripts/live_observer/serve.sh fetch DIR   # needs 9 GB free; this is the only step that downloads
scripts/live_observer/serve.sh run DIR     # 127.0.0.1:18791, stop with Control-C
```

To remove it, stop the server and delete `DIR`.

### Other models and servers considered (2026-12-19)

- **MiniCPM-V 4.7: rejected, because it has no audio input.** Its
  [config](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B/blob/main/config.json)
  and its llama.cpp image part (`mmproj`) have no audio encoder. llama.cpp build
  b12716 sets it up for images only. No MiniCPM-o 4.7 was found among OpenBMB's
  models on Hugging Face.
- **Atomic Server: not supported now.** It is the server that hosts Freefall's planner.
  [openbmb/MiniCPM-o-4_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-4_5-gguf) is a
  possible later way to host this model there. Audio through that server is not
  verified. The observer would need to send a key, and to check each time that the
  model is not a cloud one. Atomic Server can pass a model name on to a cloud provider,
  so a local address alone does not keep media on this Mac.

## Results (2026-12-18, M5 Max, 128 GB)

MiniCPM-o 4.5 4-bit served from the external drive (`/Volumes/seagate2tb`).
30 one-second windows per trial, synthetic 1280 × 800 JPEGs and 24 kHz app audio.
Raw output is in the bullpen briefs folder: `BP-7-measure-2.json`.

| Measure | Result |
|---|---|
| First start, external drive, nothing cached | Ready after about 10 min 20 s. 156 s of that was loading weights. The rest was first-time Python imports from the drive. |
| Restart right after, files cached | `/health` said ready after 2.3 s. No request was sent to confirm it. |
| First answer | 292 ms after its window ended |
| Color of a large square, 4 choices | 30 of 30 right. Median 201 ms, 95th percentile 213 ms. |
| Tone or silence, 1 s of app audio with a frame | 16 answered, all right. 14 dropped as unsure. **Silence was probably never reported**, see below. |
| 200 ms red flash, frames at 4 per second | 30 of 30 right about the frame it saw. It saw 6 of 30 flashes, as one frame a second predicts. |
| Server memory | 6.4 GB now, 8.06 GB peak |
| Media written to disk | None found under the temporary folders or the server folder. |
| Planner slowdown | Not measured. The Qwen4 server crashed before the first planner request returned. |

The sound trial played 16 tones and 14 silences. The numbers fit a model that
answered every tone and no silence. A model that always said "tone" would also get 16
right. The saved output does not show which windows were dropped, so this trial does
not show that the observer can report silence. In a separate request by hand, a silent
second got "silence" with probability 0.54, under the 0.6 limit. `measure.py` now
counts each kind of window separately, so the next run will settle it.

After these trials, the handling of lost audio, early frames and answer text changed.
The request to the model did not. The trials have not been repeated.

The model ends each answer with `<|tts_eos|>`, which the observer removes before it matches
the answer.

## Measuring

```bash
scripts/live_observer/serve.sh run DIR &
.venv/bin/python scripts/live_observer/measure.py --model DIR/model --pid $!
```

Use the absolute path of `DIR`. The script plays synthetic panels and tones in real
time and prints numbers only. It reports warmup, time to the first answer, accuracy
for color and sound, 200 ms flashes seen, and peak memory. Add
`--planner-model NAME` to measure how much the observer slows the planner. The planner
runs on Atomic Server (`http://127.0.0.1:1339/v1`, or `--planner-url`). Put its key in
`ATOMIC_API_KEY`. The script stops if that model is not loaded on this Mac.

The observer earns its place only if it answers something the screen history and
sound cues cannot, without slowing commands. Until that is measured, leave it off.

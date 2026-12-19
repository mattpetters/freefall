# Local audiovisual observer (experimental)

**Status: measured once on synthetic media (2026-12-18). Keep it off.** It
answered every color question correctly in about 0.2 s. It gave no benefit that
the screen history and sound cues do not already give. Its cost to the planner
has not been measured yet. The numbers are for MiniCPM-o 4.5 on its own local
server, the only model that the observer is documented for.

The observer shows a local model one JPEG, and optionally one second of audio,
once a second. It asks one question with a fixed list of answers. Each answer
becomes `Evidence`, with the frame and audio it came from and an expiry time.

It cannot act. It has no tools, no speech output and no say over transcripts.
Its answers are untrusted data, like text read from the screen.

## Use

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
- Without audio, each window is one frame. A frame is taken when at least 0.9 s has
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
| Reply arrives after its expiry (3 s after capture) | `Abstention(expired)` |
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

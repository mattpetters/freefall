# Local audiovisual observer (experimental)

**Status: keep it off.** The planned model, MiniCPM-V 4.7 on Atomic Server, has
only been tested against a fake server. The earlier model, MiniCPM-o 4.5, was
measured once on synthetic media (2026-12-18). It answered every color question
correctly in about 0.2 s. It gave no benefit that the screen history and sound
cues do not already give. The cost to the planner has not been measured for
either model.

The observer shows a local model one JPEG, and optionally one second of audio,
once a second. It asks one question with a fixed list of answers. Each answer
becomes `Evidence`, with the frame and audio it came from and an expiry time.

It cannot act. It has no tools, no speech output and no say over transcripts.
Its answers are untrusted data, like text read from the screen.

## Use

```python
from freefall.config import load_config
from freefall.live import observer
from freefall.live.contracts import Evidence, SessionMicros, Source

obs = observer.create(
    {"live_observer": True, "live_timeline": True},  # both, or create() returns None
    "atomic:MODEL", load_config(),  # no model name: create() returns None
    SessionMicros(session_clock), session_id,
    "What color is the status light?", ["red", "green"],
    audio=None,  # frames only. Source.PLAYBACK or Source.MIC needs a model that hears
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

Call it from the event loop. Offers never wait for the model. For tests, pass
`ReplayTransport([Reply("red", 0.9), TimeoutError()])` to `Observer` directly.

The address and key come from Freefall's config, as they do for the planner:

```toml
[base_urls]
atomic = "http://127.0.0.1:1339/v1"  # or FREEFALL_ATOMIC_BASE_URL
```

Put the server's key in the environment variable `ATOMIC_API_KEY`. `MODEL` is the
name that the server's `/v1/models` gives. Nothing in the app passes a model name
yet, so the observer stays off.

To turn it off, set `live_observer` to false and stop the server. Nothing else
depends on it.

## What one answer covers

- With audio, a window is one second of unbroken audio. It uses the newest frame
  captured in that second, or up to 0.5 s before it.
- Without audio, the first frame of each second is the window.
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
| Model not loaded, or served by a cloud provider | `Abstention(error)`. No media is sent. |
| Key missing or wrong | `Abstention(error)`. No media is sent. |
| Audio sent to a model that cannot hear | `Abstention(error)` for every window. Use `audio=None`. |
| Redirect, HTTP error, oversized or malformed reply, answer not on the list | `Abstention(error)` |
| Model says "unknown", or is unsure | `Abstention(low_confidence)` |
| Reply arrives after its expiry (3 s after capture) | `Abstention(expired)` |
| No usable frame | `Abstention(missing)`. The model is not asked. |
| macOS reports memory pressure | `Abstention(unavailable)`. The model is not asked. |
| Audio chunk lost, or its clock jumps | `Loss`. Audio from both sides is never joined. |
| Nobody reads the answers | The newest 32 are kept. |

Every `Loss` has source `observer`. It means that the observer skipped that time.
The screen and audio themselves may have arrived, so do not treat it as a gap in them.

## Privacy

- The address must be `http://` on this Mac. Redirects and proxies are refused.
- Atomic Server can pass a model name on to a cloud provider, so a local address is not
  enough. Before each frame, the observer reads the server's model list. It sends
  nothing if the model is missing from the list or is marked `remote`.
- Media stays in memory here. Whether Atomic Server writes any of it to disk or to
  its log is not verified. Check that in the first real run.
- `serve.sh` turns off the network, the prompt cache and the image cache of the
  MiniCPM-o server. Keep its `--log-level CRITICAL`. At `ERROR` it can log a whole
  rejected image.
- Error text never quotes a reply, a frame or a label.

## Model server: MiniCPM-V 4.7 on Atomic Server

Freefall's models share one server, Atomic Server (`atc`), and one copy of each model.

| | |
|---|---|
| Model | [openbmb/MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B), Apache-2.0 |
| Files used | [AtomicChat/MiniCPM-V-4.7-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/MiniCPM-V-4.7-35B-A3B-Uncensored-GGUF): `AD-Q4_K-IQ4_XS` and its image part (`mmproj`) |
| Storage | 20.1 GB, plus 1.1 GB for the image part |
| Runtime | llama.cpp with [change 29416](https://github.com/ggml-org/llama.cpp/pull/29416). Build b12716, which `atc` has installed, includes it. |

**This model cannot hear.** Its config and its image part have no audio encoder.
llama.cpp b12716 sets it up for images only, and the llama.cpp docs do not list it
under audio. Sound questions, such as "is an alarm playing?", need the MiniCPM-o
server below, or the sound cues.

The model card says that vision was not tested after the edit that made this version,
and that it has not been run on a Mac. Treat its accuracy and speed as unknown.

The observer asks the model not to think first (`enable_thinking: false`). Thinking
would use up the 24 tokens that an answer may have.

## Model server with sound: MiniCPM-o 4.5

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

To use it, add its address to `[base_urls]` under a name of your choice, for example
`minicpm-o = "http://127.0.0.1:18791/v1"`. The model is then `"minicpm-o:DIR/model"`,
with the absolute path of `DIR`. To remove it, stop the server and delete `DIR`.

The observer has changed since the results below: it now reads the model list before
each frame and asks for no thinking. It has not been run against this server since.

## Results with MiniCPM-o 4.5 (2026-12-18, M5 Max, 128 GB)

MiniCPM-o 4.5 4-bit served from the external drive (`/Volumes/seagate2tb`).
30 one-second windows per trial, synthetic 1280 × 800 JPEGs and 24 kHz app audio.
Raw output is in the bullpen briefs folder: `BP-7-measure-2.json`.

| Measure | Result |
|---|---|
| First start, external drive, nothing cached | Ready after about 10 min 20 s. 156 s of that was loading weights. The rest was first-time Python imports from the drive. |
| Restart right after, files cached | `/health` said ready after 2.3 s. No request was sent to confirm it. |
| First answer | 292 ms after its window ended |
| Color of a large square, 4 choices | 30 of 30 right. Median 201 ms, 95th percentile 213 ms. |
| Tone or silence, 1 s of app audio with a frame | 16 answered, all right. 14 dropped as unsure. |
| 200 ms red flash, frames at 4 per second | 30 of 30 right about the frame it saw. It saw 6 of 30 flashes, as one frame a second predicts. |
| Server memory | 6.4 GB now, 8.06 GB peak |
| Media written to disk | None found under the temporary folders or the server folder. |
| Planner slowdown | Not measured. The Qwen4 server crashed before the first planner request returned. |

The dropped sound answers were correct but unsure. For example, a silent second
got "silence" with probability 0.54, under the 0.6 limit. The model also ends
each answer with `<|tts_eos|>`, which the observer removes before it matches
the answer.

## Measuring

```bash
# Atomic Server, with the model loaded and the key in ATOMIC_API_KEY
.venv/bin/python scripts/live_observer/measure.py --model MODEL --frames-only --pid PID

# MiniCPM-o, with the absolute path of DIR
scripts/live_observer/serve.sh run DIR &
.venv/bin/python scripts/live_observer/measure.py --url http://127.0.0.1:18791/v1 --model DIR/model --pid $!
```

`PID` is the process that holds the model. The script plays synthetic panels and tones in real
time and prints numbers only. It reports warmup, time to the first answer, accuracy
for color and sound, 200 ms flashes seen, and peak memory. Add
`--planner-model` to measure how much the observer slows a planner on the same server.

The observer earns its place only if it answers something the screen history and
sound cues cannot, without slowing commands. Until that is measured, leave it off.

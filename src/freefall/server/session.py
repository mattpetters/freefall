"""One app, one task store and at most one acting turn at a time."""

import asyncio
import json
import math
import re
import struct
import sys
import uuid
import zlib
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

from PIL import Image

from ..audio.stt import make_stt
from ..brain import BrainConfig
from ..capture.ring import FrameRing
from ..clock import SessionClock
from ..config import live_report, live_request
from ..decide import Question, get_decider
from ..providers import get_provider
from ..tasks import TaskStore
from ..elements import ElementStore, window_number
from ..live import contracts as c
from ..live.history import ScreenHistory
from ..live.targets import Snapshot
from ..live.trace import TraceWriter
from ..live.watch import Watch
from ..types import Frame
from .dispatch import DryRunOnly, SessionBrain, WireGate, WireSink, scripted

HEADER = struct.Struct(">BdI")
MODES = {"dry-run", "background", "drive"}
CAP_SETTINGS = "live.settings.v1"  # the app shows and changes the experimental switches
CAP_FENCE = "live.dispatchFence.v1"  # the app checks the generation itself and reports interrupted commands
AX_LIMIT = 300  # AXSearch.elements stops here, so a longer list may be cut
# Frames and sound are timed by their arrival, unless live_timeline runs and maps the client's stamps.
# ponytail: a guess at encoding plus transport, not a measurement.
RECEIPT_UNCERTAINTY_US = 200_000


def plain_error(error):
    """One sentence for the app. Never echoes provider text, which may quote the request."""
    e = error or ""
    if "text-only" in e or "image input is not supported" in e:
        return "This model cannot see images, pick another"
    if "Timeout" in e:
        return "The model took too long to answer"
    if "Connect" in e:
        return "The model server is not running"
    if "no frames" in e:
        return "No screen image (Screen Recording is off?)"
    return "The model returned an error"


class LiveStartError(ValueError):
    """Live did not start. The client already has the reason in `live.state`."""


def live_start_error(exc):
    """Why Live did not start, in at most 40 characters (the buddy label's limit)."""
    if m := re.match(r"no (\w+) API key", str(exc)):
        name = {"openai": "OpenAI"}.get(m[1].lower(), m[1])
        return f"Live needs {'an' if name[0] in 'AEIOU' else 'a'} {name} API key"
    return "cannot start the live session"


class Session:
    def __init__(self, cfg, ws=None):
        self.ws = ws
        self.local = ws is None
        self.cfg = cfg
        self.id = "s_" + uuid.uuid4().hex
        self.clock = SessionClock()
        self.ring = FrameRing(cfg.ring_size)
        self.tasks = TaskStore()
        self.mode = "dry-run"
        self.modes = {"dry-run"}
        self.consent = False
        self.serial = 0
        self.pending = {}
        self.audio = bytearray()
        self.job = None
        self.current = None
        self.stopping = False
        self.stopped = set()
        self.state = {}
        self.held = set()
        self.status = "Listening"
        self.fresh_after = None
        self.capture = None
        self.transcription = None
        self.display = 0
        self.live = None
        # Set from session.create when the client limits itself to one app
        # (frames masked and cropped to its windows). The pointer lane needs
        # it: it must never see the whole display.
        self.target_app = None
        self.last_error = None
        self.capabilities = set()
        self.acted = []  # (t, verb, line) for every acknowledged mutating command
        self.media_seq = 0
        self.frame_guard = None  # optional per-frame privacy check (privacy.FrameGuard)
        self.ax_windows = []  # target window rects from the last ax.result, frame px
        self.ax_frame = None  # [w, h] of the frame those rects belong to
        self.window_id = None  # the front window in the last answer that named one, see front_window
        self.elements = ElementStore()  # accessibility element tables (ax.elements)
        self.guard_refresh = None
        self.guard_stopped = False
        self.live_request = cfg.live_request(loopback=self.loopback(), target_app=None)
        self.tracer = None  # redacted Live trace, only with log_sessions
        self.unsettled = {}  # cmd_id -> line: Live input sent, with no result yet
        self.frame_refs = {}  # seq -> (place, FrameRef), only while fast commands run
        self.frame_place = self.seen_display = None
        self.history = None  # live.history.ScreenHistory, only while live_timeline runs (sync_history)
        self.watch = None  # live.watch.Watch: the observer and app audio, only while the history runs (sync_watch)
        self.geometry_rev = self.target_rev = 0
        self.switched_us = -1  # when target_rev last changed
        self.telemetry = None  # also set by the bench for planner runs
        if getattr(cfg, "log_sessions", False):
            from ..telemetry import Telemetry

            self.telemetry = Telemetry(cfg.runs_dir, self.clock, session_id=self.id)

    def loopback(self):
        """Does this client connection stay on this Mac?"""
        peer = getattr(self.ws, "remote_address", None)
        return self.ws is None or bool(peer) and peer[0] in ("127.0.0.1", "::1")

    def trace(self, kind, event=None, **fields):
        if self.tracer is not None:
            self.tracer.emit(kind, event, **fields)

    def open_trace(self):
        if self.tracer is not None or not getattr(self.cfg, "log_sessions", False):
            return
        path = Path(self.cfg.runs_dir) / "live-trace" / f"{self.id}.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.trace_file = path.open("a", encoding="utf-8")
        except OSError as exc:  # tracing must not stop Live
            print(f"Live trace unavailable: {type(exc).__name__}", file=sys.stderr, flush=True)
            return
        self.tracer = TraceWriter(self.trace_file, self.id, c.SessionMicros(self.clock))

    async def emit(self, kind, **data):
        if self.ws is not None:
            await self.ws.send(
                json.dumps(
                    dict(
                        type=kind,
                        id="evt_" + uuid.uuid4().hex,
                        session=self.id,
                        ts=self.clock.now(),
                        data=data,
                    ),
                    allow_nan=False,
                )
            )

    async def emit_media(self, kind, payload):
        """Binary frame to the client (kind 3 = agent voice, PCM16 24 kHz)."""
        if self.ws is not None and payload:
            self.media_seq += 1
            await self.ws.send(HEADER.pack(kind, self.clock.now(), self.media_seq) + payload)

    async def label(self, value):
        if value in ("Paused", "Listening"):
            self.held.clear()
        if value != self.status:
            self.status = value
            await self.emit("computer.label.updated", label=value)

    async def request(self, key, kind, timeout, **data):
        future = self.pending[key] = asyncio.get_running_loop().create_future()
        try:
            await self.emit(kind, **data)
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            return None
        finally:
            self.pending.pop(key, None)

    def resolve(self, key, value):
        future = self.pending.get(key)
        if future and not future.done():
            future.set_result(value)

    def validate_mode(self, mode):
        if mode not in MODES or mode not in self.modes:
            raise ValueError("mode unavailable on this client")
        if mode == "drive" and not self.consent:
            raise ValueError("drive requires explicit app consent")

    def scripted_ok(self, mode):
        """May a scripted model (fake:) send input in `mode`? Dry-run always.
        Otherwise only background mode for a client that limits capture and
        input to one declared app (`target_app`, e.g. FixtureApp in tests
        and benches): events then go to that app's pid and nowhere else."""
        return mode == "dry-run" or (mode == "background" and bool(self.target_app) and not self.local)

    async def create(self, data):
        modes = data.get("modes", [])
        displays = data.get("displays", [])
        if not isinstance(modes, list) or not isinstance(displays, list):
            raise ValueError("invalid session capabilities")
        if displays and (type(displays[0]["id"]) is not int or not 0 <= displays[0]["id"] <= 0xFFFFFFFF):
            raise ValueError("invalid display")
        self.modes = MODES.intersection(modes) | {"dry-run"}
        self.consent = data.get("drive_consent") is True
        self.mode = data.get("mode", "dry-run")
        self.validate_mode(self.mode)
        if data.get("displays"):
            self.display = data["displays"][0]["id"]
        self.capabilities = {c for c in data.get("capabilities", []) if isinstance(c, str)}
        target = data.get("target_app")
        if target is not None and not (isinstance(target, str) and len(target) <= 256 and target.isprintable()):
            raise ValueError("invalid target_app")
        self.target_app = target if isinstance(target, str) and target.strip() else None
        self.live_request = self.cfg.live_request(loopback=self.loopback(), target_app=self.target_app)
        await self.emit(
            "session.created",
            session=self.id,
            brain="freefall/0.2",
            provider=self.cfg.provider,
            decider=self.cfg.decider,
        )
        await self.emit("computer.label.updated", label=self.status)
        await self.report_settings()

    # ------------------------------------------------ experimental Live switches
    async def report_settings(self):
        """Tell the app what really runs. Older apps never hear of it."""
        if CAP_SETTINGS not in self.capabilities:
            return
        states = {}
        if self.live is not None and self.live.fast:
            states[c.FAST_COMMANDS] = ("on", "")
        elif self.live_request.allowed[c.FAST_COMMANDS]:
            # Local Live without an addressee check lacks something. A cloud service hears and plans by itself.
            local = hasattr(self.live.backend, "filters_speech") if self.live else False
            why = c.Reason.MISSING if local else c.Reason.UNSUPPORTED
            states[c.FAST_COMMANDS] = ("ready", "") if self.live is None else ("unavailable", why.value)
        if self.history is not None:
            states[c.TIMELINE] = ("on", "")
        elif self.live_request.allowed[c.TIMELINE]:  # only fast commands ask it anything, so it runs with them or not at all
            state = states.get(c.FAST_COMMANDS)
            states[c.TIMELINE] = state if state and state[0] != "on" else ("unavailable", c.Reason.MISSING.value)
        for name in (c.PLAYBACK, c.OBSERVER):
            if self.live_request.allowed[name]:
                state = states.get(c.TIMELINE, ("unavailable", c.Reason.MISSING.value))
                states[name] = state if state[0] != "on" else ("starting", "")
        if self.watch is not None:
            states |= self.watch.states()
        await self.emit("live.settings", **live_report(self.live_request, states))

    async def change_settings(self, data):
        try:
            request = live_request(data, loopback=self.loopback(), target_app=self.target_app)
        except ValueError:
            request = self.live_request  # no report could answer it: keep what runs
        if request.rev > self.live_request.rev:
            self.live_request, cut = request, False
            if self.watch is not None and self.watch.key != Watch.key_of(self):
                self.watch.halt()
            if not (request.allowed[c.TIMELINE] and request.allowed[c.FAST_COMMANDS]):
                cut = self.drop_history()  # before anything that waits
            if self.live is not None:
                await self.live.use_fast(request.allowed[c.FAST_COMMANDS])
            self.sync_history()
            await self.sync_watch()
            if cut:
                await self.live.say_forgotten()
        await self.report_settings()

    # --------------------------------------------------------- screen history
    def sync_history(self):
        """Start or end the memory of the last seconds of the screen, as the settings and Live allow."""
        if (self.live_request.allowed[c.TIMELINE] and self.live is not None and self.live.fast
                and not self.guard_tripped()):
            if self.history is None:
                self.history = ScreenHistory(self.id, c.SessionMicros(self.clock),
                                             stamp_at_end=c.CAP_TIMED_MEDIA not in self.capabilities)
        else:
            self.drop_history()

    async def sync_watch(self):
        """Start or end the observer and the app audio, as the settings and the history allow."""
        on = self.live_request.allowed
        want = self.history is not None and (on[c.OBSERVER] or on[c.PLAYBACK])
        if self.watch is not None and not (want and self.watch.key == Watch.key_of(self)):
            if await self.end_watch() and self.live is not None:
                await self.live._notice("I stopped watching, because a setting changed.")
        if want and self.watch is None:
            self.watch = Watch(self)
            await self.watch.start()

    async def end_watch(self):
        """No observer task and no app audio is left on return. True if that cut off a request."""
        watch, self.watch = self.watch, None
        if watch is None:
            return False
        await watch.close()
        return watch.cut

    def forget(self):
        """Clear the memory at once: guard trip, another app in front, another display, stop.
        True if that cut off an answer about it."""
        if self.history is None:
            return False
        self.history.clear()
        if self.watch is not None:
            self.watch.forget()
        return self.live is not None and self.live.forget()

    def drop_history(self):
        cut = self.forget()
        if self.watch is not None:
            self.watch.halt()
        self.history = None
        return cut

    # ------------------------------------------------- frames as contract events
    def frame_ref(self, f, header=None):
        """The identity of one admitted frame. Asking again gives the same one, unless
        its metadata arrived in between and showed that the capture area had changed.
        `header`: its mapped capture time. Without one the arrival time stands in."""
        m = f.meta
        place = (f.width, f.height, m.get("display"), m.get("scale"), str(m.get("region")), m.get("windows"))
        if "scale" not in m and self.frame_place and self.frame_place[:2] == place[:2]:
            place = self.frame_place  # metadata follows the frame: assume no change until it says so
        known = self.frame_refs.get(f.seq)
        if known and known[0] == place:
            return known[1]
        if place != self.frame_place:
            self.geometry_rev += 1
            self.frame_place = place
        if "scale" in m and m.get("display") != self.seen_display:  # only metadata names the display for sure
            before, self.seen_display = self.seen_display, m.get("display")
            if before is not None and self.forget():
                self.live.tell_forgotten()
        at = c.to_us(f.t)
        if known:
            header = known[1].header  # when it was captured does not change
        ref = c.FrameRef(
            header=header or c.Header(
                session=self.id, source=c.Source.SCREEN, seq=f.seq, span=c.Span(start_us=at, end_us=at),
                uncertainty_us=RECEIPT_UNCERTAINTY_US, basis=c.Basis.RECEIPT, received_us=at),
            width=f.width, height=f.height, display_id=m.get("display") or 0,
            geometry_rev=self.geometry_rev,
            target_rev=known[1].target_rev if known else self.target_rev)  # late metadata does not renew a picture
        self.frame_refs[f.seq] = place, ref
        while len(self.frame_refs) > 64:
            del self.frame_refs[next(iter(self.frame_refs))]
        return ref

    def newest_ref(self):
        f = self.ring.newest()
        return None if f is None else self.frame_ref(f)

    @staticmethod
    def noticed(f):
        """Where the app saw a change in this frame, or None: a heartbeat, or an app that does not say."""
        r = f.meta.get("changed_rect")
        if not (isinstance(r, list) and len(r) == 4 and all(type(v) is int and 0 <= v <= 100_000 for v in r) and r[2] and r[3]):
            return None
        return c.Box(x0=float(r[0]), y0=float(r[1]), x1=float(r[0] + r[2]), y1=float(r[1] + r[3]))

    async def look(self, ref):
        """What accessibility says about the screen in `ref` (targets.Look)."""
        if self.target_app and "ax.elements" in self.capabilities:
            table = await self.elements.wait_for(ref.header.seq, ref.width, ref.height)
            window = table and table.window_id
            if table and window is None and "ax.query" in self.capabilities and await self.ax_query() is not None:
                window = self.window_id  # an older client names its windows only here
            return Snapshot.of_table(ref, window, table)
        if "ax.query" not in self.capabilities:
            return Snapshot(ref, None, None)
        els = await self.ax_query()
        new = self.newest_ref()
        # The app answers for its own latest frame. That is as good as `ref` only while nothing moved.
        if els is None or new is None or (new.geometry_rev, new.target_rev) != (ref.geometry_rev, ref.target_rev) or (
                self.ax_frame not in (None, [ref.width, ref.height])):
            return None
        return Snapshot(ref, self.window_id, els, truncated=len(els) >= AX_LIMIT)

    async def reconcile(self, timeout=1.0):
        """Wait for the results of Live input that was interrupted after it was sent.
        False: nobody can say whether it happened, so it must not simply be repeated."""
        end = self.clock.now() + (timeout if CAP_FENCE in self.capabilities else 0)
        while self.unsettled and self.clock.now() < end:
            await asyncio.sleep(0.02)
        known = not self.unsettled
        self.unsettled.clear()
        return known

    def media(self, msg):
        kind, ts, seq = HEADER.unpack_from(msg)
        if not math.isfinite(ts) or ts < 0:
            raise ValueError('invalid timestamp')
        payload = msg[HEADER.size :]
        if kind == 2 and self.live is not None:
            if len(payload) % 2:
                raise ValueError("invalid PCM16")
            self.live.feed_audio(payload, ts, seq)
            return
        if kind == 2:
            if len(payload) % 2 or len(self.audio) + len(payload) > 24000 * 2 * 120:
                self.audio.clear()
                raise ValueError("invalid or oversized PCM16")
            self.audio.extend(payload)
            return
        if kind == c.MEDIA_PLAYBACK and c.CAP_PLAYBACK in self.capabilities:
            if not payload or len(payload) % 2 or len(payload) > c.MEDIA_RATE * 2:
                raise ValueError("invalid app audio")
            if self.watch is not None:  # else it was sent before the app heard that it may not
                self.watch.play(payload, ts, seq)
            return
        if kind != 1 or (self.ring.newest() and seq <= self.ring.seq):
            raise ValueError("invalid frame kind or sequence")
        try:
            image = Image.open(BytesIO(payload), formats=["JPEG"])
        except Image.DecompressionBombError as exc:
            raise ValueError("frame too large") from exc
        with image as im:
            if im.width * im.height > 16000000:
                raise ValueError("frame too large")
            im.load()
            w, h = im.size
        if self.frame_guard is not None and not self.frame_guard(payload):
            # Dropped before the ring, so no model ever sees it. A tripped
            # guard ends Live and any task at once; a frame of a new size
            # (the capture region changed) needs fresh window rects.
            g = self.frame_guard
            work = None
            if g.tripped:
                self.forget()  # now, not when the task below gets its turn
                if self.watch is not None:
                    self.watch.halt()
            elif self.history is not None:  # nobody may say later what was on screen here
                now = c.to_us(self.clock.now())
                self.history.timeline.add(c.Loss(
                    session=self.id, source=c.Source.SCREEN, count=1, reason=c.LossReason.PRIVACY,
                    span=c.Span(start_us=max(0, now - RECEIPT_UNCERTAINTY_US), end_us=now)))
            if g.tripped and not self.guard_stopped:
                self.guard_stopped = True
                work = self.stop_for_guard()
            elif not g.tripped and g.unknown and (self.guard_refresh is None or self.guard_refresh.done()):
                work = self.refresh_guard()
            if work is not None:
                try:
                    self.guard_refresh = asyncio.get_running_loop().create_task(work)
                except RuntimeError:
                    work.close()  # no event loop (unit tests)
            return
        prev = self.ring.newest()
        frame = self.ring.push(
            Frame(
                payload,
                w,
                h,
                self.clock.now(),
                changed=not prev or prev.jpeg != payload,
                meta={"client_ts": ts, "display": self.display},
            ),
            seq=seq,
        )
        if self.history is not None:  # only past the guard
            ref = self.frame_ref(frame, self.history.frame_header(seq, ts, c.to_us(frame.t)))
            self.history.timeline.add_frame(ref, payload)
            if self.watch is not None:
                self.watch.see(ref, payload)
        elif self.live is not None and self.live.fast:
            self.newest_ref()  # fix its revisions now, not when someone asks

    def guard_tripped(self):
        return self.frame_guard is not None and bool(self.frame_guard.tripped)

    async def listen(self, pcm):
        try:
            text = await make_stt(self.cfg.stt, self.cfg).transcribe(pcm, 24000)
            if text.strip() and not self.guard_tripped():
                await self.start(text)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]  # local only, for logs and benches
            await self.emit(
                "error", code="audio", message="Cannot transcribe or start task"
            )

    async def receive(self, msg):
        if isinstance(msg, bytes):
            self.media(msg)
            return
        event = json.loads(msg)
        d = event["data"]
        if not isinstance(d, dict):
            raise ValueError("invalid event data")
        match event["type"]:
            case "media.frame.meta":
                if type(d["seq"]) is not int or ("display" in d and (
                    type(d["display"]) is not int or not 0 <= d["display"] <= 0xFFFFFFFF
                )):
                    raise ValueError("invalid frame metadata")
                for f in self.ring.latest(self.cfg.ring_size):
                    if f.seq == d["seq"]:
                        f.meta.update(
                            {
                                k: d[k]
                                for k in ("display", "scale", "changed_rect", "region", "windows")
                                if k in d
                            }
                        )
                        if self.live is not None and self.live.fast and f is self.ring.newest():
                            ref = self.frame_ref(f)
                            if self.history is not None:
                                self.history.timeline.revise(ref, self.noticed(f))
            case "input.audio.end":
                # Always consume this recording, including on cancellation or
                # overlap. Otherwise the next utterance inherits old audio.
                pcm = bytes(self.audio)
                self.audio.clear()
                if d.get("cancel") is True or self.live is not None:
                    return
                if self.transcription and not self.transcription.done():
                    if pcm:
                        await self.emit("error", code="audio", message="Still transcribing the previous recording")
                    return
                if not pcm:
                    await self.emit("computer.label.updated", label=self.status)
                    return
                self.transcription = asyncio.create_task(self.listen(pcm))
            case "input.text.append":
                await self.start(d["text"])
            case "client.state":
                held = d.get("held", [])
                if not isinstance(held, list) or not all(isinstance(k, str) for k in held):
                    raise ValueError("invalid held keys")
                if not self.target_app and "frontmost_app" in d and d["frontmost_app"] != self.state.get("frontmost_app"):
                    self.target_rev += 1  # input would reach another app now
                    self.switched_us = c.to_us(self.clock.now())
                    if self.forget():
                        await self.live.say_forgotten()
                self.state.update(d)
                if "drive_consent" in d:
                    self.consent = d["drive_consent"] is True
                    if not self.consent and self.mode == "drive":
                        await self.stop()
                        self.mode = "dry-run"
            case "computer.command.results":
                for r in d["results"]:
                    self.unsettled.pop(r["cmd_id"], None)
                    if r["cmd_id"] == getattr(self, "cmd_id", None):
                        self.resolve(r["cmd_id"], r)
            case "confirm.reply":
                if d["confirm_id"] != getattr(self, "cmd_id", None):
                    self.resolve(d["confirm_id"], d["approved"] is True)
            case "computer.input.nack":
                taken = d.get("scope") == "user-input"
                await self.stop(why=c.InterruptKind.TAKEOVER if taken else c.InterruptKind.STOP)
                if d.get("scope") == "escape":
                    await self.live_stop()  # Esc twice ends the live session too
            case "live.start":
                try:
                    await self.live_start(d.get("provider"))
                except LiveStartError:
                    pass  # already told the client; the session goes on without Live
            case "live.stop":
                await self.live_stop()
            case "live.settings":
                await self.change_settings(d)
            case "live.sound":
                if self.live and getattr(self.live.backend, "cues_enabled", False):
                    self.live.backend.sound_event(d)
            case "live.playback":
                if self.watch is not None:
                    await self.watch.playback_state(d)
            case "ax.result" | "live.appResult" | "live.focusResult":
                self.resolve(d["query_id"], d)
            case "ax.elements":
                # Only from a client bound to one target app: its tables hold
                # that app's elements and nothing else (PROTOCOL.md).
                if not self.target_app or self.local:
                    raise ValueError("element tables need a client with a target app")
                self.elements.receive(d)
                if (window := window_number(d)) is not None:
                    self.window_id = window
                if self.live is not None:
                    self.live.saw_elements(self.elements.latest)
            case "task.activate" | "task.dismiss" | "task.finish":
                key = int(d["task_id"])
                if not self.tasks.get(key):
                    raise ValueError("unknown task")
                if self.current == key or (
                    event["type"] == "task.activate"
                    and self.job
                    and not self.job.done()
                ):
                    await self.stop()
                if event["type"] == "task.activate":
                    await self.start(self.tasks.get(key).title, key=key)
                else:
                    self.tasks.done(key)
                    if event["type"] == "task.dismiss":
                        self.stopped.add(key)
                    else:
                        self.stopped.discard(key)
                    await self.publish_tasks()
            case _:
                raise ValueError("unknown event")

    def describe(self, t):
        if t is None:
            raise ValueError("unknown task")
        return dict(
            task_id=t.id,
            title=t.title,
            state="stopped" if t.id in self.stopped else t.status,
            notes=self.tasks.notes(t.id),
        )

    async def publish_tasks(self):
        for t in self.tasks.list():
            await self.emit("task.updated", **self.describe(t))

    def pointer(self):
        """The pointer lane, only for a remote client capturing one target app.

        A local session captures the whole display, so it never gets one.
        """
        if not self.cfg.pointer or self.local or not self.target_app:
            return None
        from ..point import get_pointer

        return get_pointer(self.cfg.pointer, self.cfg)

    def brain(self, provider=None, decider=None, planning=False):
        """planning=True: the provider writes the lines (a task), not the owner (`act`)."""
        cfg = self.cfg
        decision = get_decider(decider or cfg.decider, cfg)
        sink = WireSink(self, scripted=planning and scripted(provider or cfg.provider))
        sink.held.keys = list(self.state.get("held", []))
        b = SessionBrain(
            provider=get_provider(provider or cfg.provider, cfg),
            decider=decision,
            ring=self.ring,
            executor=sink,
            clock=self.clock,
            tasks=self.tasks,
            gate=WireGate(self, decision),
            printer=lambda _: None,
            pointer=self.pointer(),
            elements=self.elements if self.target_app and not self.local else None,
            telemetry=self.telemetry,
            config=BrainConfig(
                dry_run=self.mode == "dry-run",
                max_turns=cfg.max_turns,
                max_seconds=cfg.max_seconds,
                max_tokens=cfg.max_tokens,
                frames_per_turn=cfg.frames_per_turn,
                app_response_timeout_s=cfg.app_response_timeout_s,
                coordinate_space=cfg.coordinate_space,
            ),
        )
        if self.state:
            b.hints.append("Client state (untrusted): " + json.dumps(self.state)[:1024])
        return b

    def idle(self):
        if self.stopping or self.job and not self.job.done():
            raise ValueError("busy, stop the active task first")

    async def start(self, text, mode=None, provider=None, decider=None, key=None):
        self.idle()
        if not text.strip():
            raise ValueError("empty task")
        self.validate_mode(mode or self.mode)
        # A scripted planner (fake:demo and friends) replays fixed clicks and
        # keys without looking at the screen: never let them reach a real app.
        if scripted(provider or self.cfg.provider) and not self.scripted_ok(mode or self.mode):
            raise DryRunOnly()
        previous = self.mode
        self.mode = mode or self.mode
        try:
            b = self.brain(provider, decider, planning=True)
        except Exception:
            self.mode = previous
            raise
        t = self.tasks.activate(key) if key else self.tasks.add(text, activate=True)
        if self.telemetry:
            self.telemetry.event("task_start", task_id=t.id, mode=self.mode)
        self.stopped.discard(t.id)
        self.current = t.id
        self.job = asyncio.create_task(self.plan(b, t))
        return self.describe(t)

    async def fresh(self):
        if self.fresh_after is not None:
            if not await self.ring.wait_for(lambda f: f.t > self.fresh_after, 5):
                raise ValueError("waiting for a fresh frame")
            self.fresh_after = None

    async def plan(self, b, t):
        try:
            await self.publish_tasks()
            await self.label("Thinking")
            async with asyncio.timeout(self.cfg.max_seconds):
                await self.fresh()
                result = await b.run(t.title)
            # A dry run never changes the screen, so "unverified" is its normal end.
            ok = result.status == "done" or (self.mode == "dry-run" and result.status == "unverified")
            why = plain_error(result.error) if result.status == "error" else ""
            self.tasks.note(why or result.summary or result.status, t.id)
            if not ok:
                self.stopped.add(t.id)
                await self.emit(
                    "error",
                    code=result.status,
                    message=why or "Task ended without verification",
                )
        except Exception as exc:
            why = "The model took too long to answer" if isinstance(exc, TimeoutError) else "Task failed"
            self.tasks.note(why, t.id)
            self.stopped.add(t.id)
            await self.emit("error", code="task", message=why)
        self.tasks.done(t.id)
        self.current = None
        await self.publish_tasks()
        await self.label("Listening")

    # ------------------------------------------------------------- live mode
    async def live_start(self, provider=None):
        from ..live import LiveAgent, ProviderGrounder, Resolver, make_backend

        if self.live is not None or self.guard_tripped():
            return
        cfg = self.cfg
        spec = provider or cfg.live_provider
        try:
            backend = make_backend(spec, cfg, silence_ms=cfg.live_silence_ms)
        except Exception as exc:
            why = live_start_error(exc)
            await self.emit("live.state", on=False, provider=spec, error=why)
            raise LiveStartError(why) from exc
        if "sound.cues" in self.capabilities and getattr(backend, "speech_filter", None) is not None:
            from ..config import is_loopback
            backend.cues_enabled = is_loopback(backend.url) or getattr(backend, "router", None) is not None
        grounder = None
        grounder_spec = getattr(backend, "grounder", "") or cfg.grounder
        if grounder_spec:
            try:
                grounder = ProviderGrounder(grounder_spec, cfg)
            except Exception:
                grounder = None
        ax = self.ax_query if "ax.query" in self.capabilities else None
        decider = get_decider(cfg.decider, cfg)
        resolver = Resolver(ax, grounder, self.ring.newest, chooser=decider)
        agent = LiveAgent(self, backend, resolver, decider)
        try:
            self.open_trace()
            if hasattr(backend, "trace"):
                backend.trace = self.trace
            await agent.start()
            await agent.use_fast(self.live_request.allowed[c.FAST_COMMANDS])
        except Exception as exc:
            await agent.close()
            why = live_start_error(exc)
            await self.emit("live.state", on=False, provider=backend.name, error=why)
            raise LiveStartError(why) from exc
        self.live = agent
        self.sync_history()
        self.audio.clear()
        await self.emit("live.state", on=True, provider=backend.name, fps=backend.max_fps, audio_rate=24000)
        await self.sync_watch()  # after live.state: the app takes requests for its sound only during Live
        await self.report_settings()
        await self.label("Listening")

    async def live_stop(self, *, notify=True):
        self.drop_history()
        await self.end_watch()
        agent, self.live = self.live, None
        if agent is not None:
            await agent.close()
            if notify:
                await self.emit("live.state", on=False, provider=agent.backend.name)
                await self.report_settings()

    async def ax_query(self, elements=True):
        """Actionable elements of the session's target app (only that app when
        one is set; the frontmost app only without a target), in frame px.
        elements=False asks for its windows only, which is quick. An older app answers in full."""
        key = "ax_" + uuid.uuid4().hex
        reply = await self.request(key, "ax.query", 2.0 if elements else 1.0, query_id=key, **({} if elements else {"elements": False}))
        if not reply:
            return None
        wins = reply.get("windows")
        self.ax_windows = [r for r in wins if isinstance(r, list)] if isinstance(wins, list) else []
        self.ax_frame = reply.get("frame")
        self.window_id = self.front_window(reply)
        if self.frame_guard is not None:
            self.frame_guard.learn(self.ax_frame, self.ax_windows)
        return [e for e in reply.get("elements", []) if isinstance(e, dict)]

    def front_window(self, reply):
        """Which window of the app is in front? 0: nobody can say, so no click may rely on it.

        An older client sends no number, only rectangles, front to back. The front one then stands
        for its window, unless another window has the same place. Two windows that take turns in one
        place, such as tabs, look the same to that."""
        if (n := window_number(reply)) is not None:
            return n
        rects = self.ax_windows
        if not rects or rects.count(rects[0]) > 1:
            return 0
        return zlib.crc32(json.dumps(rects[0]).encode())

    async def refresh_guard(self):
        """Fetch window rects for the client's newest frame size; the guard
        keeps dropping frames until they arrive."""
        try:
            await self.ax_query()
        except Exception as exc:
            self.last_error = f"guard refresh: {type(exc).__name__}: {exc}"[:300]

    async def stop_for_guard(self):
        """The frame guard tripped: end Live and any running task now, so no
        further model call happens in this session."""
        self.last_error = f"frame guard tripped: {self.frame_guard.tripped}"
        await self.live_stop()
        await self.stop(False)

    async def live_act(self, lines, guard=None):
        """Live tool `act`: the same path as MCP act (safety gate, modes).
        `guard` (agent.Ticket) is asked once more right before input is sent."""
        if self.job and not self.job.done():
            return ["busy: a delegated task is running (task stop to cancel it)"]
        self.validate_mode(self.mode)
        if self.live is not None and scripted(self.live.backend.name) and not self.scripted_ok(self.mode):
            return ["denied: " + DryRunOnly.MESSAGE]
        await self.fresh()
        try:
            brain = self.brain()
            brain.executor.guard = guard
            return await brain.raw(lines)
        finally:
            await self.label("Listening")

    async def stop(self, notify=True, *, why=c.InterruptKind.STOP, heard=False):
        """`heard`: the speech stream ended the work already and keeps what was said next."""
        self.forget()
        watching = self.watch is not None and self.watch.drop()
        self.stopping = True
        self.audio.clear()
        if self.live is not None:
            await self.live.halt(why, heard=heard)
        self.fresh_after = self.clock.now()
        for job in (self.transcription, self.job):
            if job and not job.done() and job != asyncio.current_task():
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
        if self.current:
            self.stopped.add(self.current)
            self.tasks.done(self.current)
            self.current = None
        self.stopping = False
        if notify:
            if watching and self.live is not None:
                await self.live._notice("I stopped watching.")
            await self.label("Paused")
            await self.publish_tasks()

    async def close(self):
        self.ws = None  # the socket is gone: nothing that ends now may write to it
        self.drop_history()
        await self.stop(False)
        await self.live_stop(notify=False)
        if self.capture:
            self.capture.stop()
        self.tasks.close()
        if self.tracer:
            self.tracer = None
            self.trace_file.close()
        if self.telemetry:
            self.telemetry.close()

    async def call(self, op, **args):
        if self.local and op == "run_task":
            self.validate_mode(args.get("mode") or self.mode)
        if (
            self.local
            and op in ("observe", "run_task", "act", "decide")
            and not self.capture
        ):
            from ..capture.backends import make_backend
            from ..capture.capturer import Capturer
            from ..capture.displays import pick_display

            self.capture = Capturer(
                make_backend("auto", self.cfg.exclude_bundle_ids),
                pick_display(self.cfg.display),
                self.clock,
                self.ring,
            ).start()
        if self.local and op in ("act", "decide") and not await self.ring.wait_first():
            raise ValueError("no screen frame")
        match op:
            case "observe":
                if not await self.ring.wait_first():
                    raise ValueError("no screen frame")
                f = self.ring.newest()
                return dict(
                    jpeg=f.b64(),
                    seq=f.seq,
                    label=self.status,
                    mode=self.mode,
                    tasks=await self.call("tasks"),
                )
            case "tasks":
                return [self.describe(t) for t in self.tasks.list()]
            case "task_status":
                return self.describe(self.tasks.get(args["id"]))
            case "set_mode":
                self.idle()
                self.validate_mode(args["mode"])
                self.mode = args["mode"]
                return dict(mode=self.mode)
            case "stop":
                await self.stop()
                return dict(stopped=True)
            case "run_task":
                return await self.start(**args)
            case "act":
                self.idle()
                self.validate_mode(self.mode)

                async def act():
                    await self.fresh()
                    return await self.brain().raw(args["lines"])

                self.job = asyncio.create_task(act())
                try:
                    return await self.job
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    raise ValueError("interrupted")
                finally:
                    await self.label("Listening")
            case "decide":
                answers = await get_decider(self.cfg.decider, self.cfg).decide(
                    [Question(**q) for q in args["questions"]],
                    images=self.ring.latest(),
                )
                return [asdict(a) for a in answers]
            case _:
                raise ValueError("unknown operation")

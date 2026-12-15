"""WebSocket sessions and an owner-only local control channel."""

import asyncio
import json
import os
import struct
import sys
from pathlib import Path

from websockets.asyncio.server import serve as listen
from websockets.exceptions import ConnectionClosed

from .dispatch import DryRunOnly
from .session import LiveStartError, Session


def socket_path(port):
    directory = Path.home() / ".freefall"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("~/.freefall must be private (0700)")
    return directory / f"control-{port}.sock"


class Hub:
    def __init__(self, cfg):
        self.cfg = cfg
        self.sessions = set()

    async def websocket(self, ws):
        if ws.request.path != "/v1/session":
            await ws.close(1008, "expected /v1/session")
            return
        s = Session(self.cfg, ws)
        try:
            raw = await asyncio.wait_for(ws.recv(), 10)
            if not isinstance(raw, str):
                raise ValueError
            first = json.loads(raw)
            if not isinstance(first["data"], dict):
                raise ValueError
            if first["type"] != "session.create":
                raise ValueError
            await s.create(first["data"])
            self.sessions.add(s)
            async for msg in ws:
                try:
                    await s.receive(msg)
                except LiveStartError:
                    # live.state already delivered the specific backend error.
                    continue
                except DryRunOnly as exc:
                    await s.emit("error", code="dry_run_only", message=str(exc))
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                    RecursionError,
                    OverflowError,
                    SyntaxError,
                    struct.error,
                    OSError,
                ) as exc:
                    # Never log raw frames, transcripts, command arguments or arbitrary exception text.
                    reason = {
                        "invalid frame kind or sequence": "Screen frames arrived out of order",
                        "busy, stop the active task first": "Stop the current task before starting another",
                        "missing audio or busy": "No audio or transcription still running",
                        "invalid or oversized PCM16": "Audio recording too long or invalid",
                        "invalid PCM16": "Invalid microphone audio",
                        "empty task": "Task text was empty",
                        "unknown event": "Unsupported client event",
                        "unknown task": "Task is no longer available",
                    }.get(str(exc), "Invalid media frame" if isinstance(msg, bytes) else "Invalid client event")
                    print(f"Rejected {type(exc).__name__}: {reason}", file=sys.stderr, flush=True)
                    await s.emit("error", code="bad_event", message=reason)
        except (ValueError, TypeError, KeyError, IndexError, RecursionError, TimeoutError):
            await ws.close(1008, "invalid session.create or missing consent")
        except ConnectionClosed:
            pass
        finally:
            self.sessions.discard(s)
            await s.close()

    async def control(self, reader, writer):
        try:
            req = json.loads(await asyncio.wait_for(reader.readline(), 5))
            if not self.sessions:
                result = {"offline": True}
            elif len(self.sessions) > 1:
                raise ValueError("connect only one app for MCP control")
            else:
                result = {"value": await next(iter(self.sessions)).call(**req)}
        except ValueError as exc:
            result = {"error": str(exc)}
        except Exception:
            result = {"error": "control request failed"}
        try:
            writer.write(json.dumps(result).encode() + b"\n")
            await writer.drain()
        finally:
            writer.close()


async def serve(host, port, cfg):
    hub = Hub(cfg)
    async with listen(hub.websocket, host, port, max_size=8 << 20, origins=[None]):
        async with await asyncio.start_unix_server(hub.control, socket_path(port)):
            await asyncio.Future()

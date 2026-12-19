"""Typed configuration from TOML + environment + CLI overrides.

Lookup order (later wins): defaults, ~/.config/freefall/config.toml,
./freefall.toml, environment (FREEFALL_*), CLI flags.

API keys are never stored in config. Config only names the environment
variable that holds each key, so `secret-run exec --use NAME` style injection
works without the key touching disk.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# vendor -> env var names tried in order
DEFAULT_KEY_ENVS: dict[str, list[str]] = {
    "deepseek": ["DEEPSEEK_API_KEY"],
    "profile": ["FREEFALL_PROFILE_API_KEY"],
    "openai": ["OPENAI_API_KEY"],
    "anthropic": ["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"],
    "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    "openrouter": ["OPENROUTER_API_KEY"],
    "openai-compatible": ["OPENAI_COMPATIBLE_API_KEY"],
    # Local servers: a key only if you turned one on in that server.
    "atomic": ["ATOMIC_API_KEY"],
    "omlx": ["OMLX_API_KEY"],
    "lmstudio": ["LMSTUDIO_API_KEY"],
    "custom": ["FREEFALL_CUSTOM_API_KEY"],
    "deepgram": ["DEEPGRAM_API_KEY"],
    "typesafe": ["TYPESAFE_API_KEY"],
    "dashscope": ["DASHSCOPE_API_KEY"],
    # Bearer key of a dexter-server started with DEXTER_SERVER_KEY (optional).
    "dexter": ["FREEFALL_DEXTER_KEY"],
}

DEFAULT_BASE_URLS: dict[str, str] = {
    "deepseek": "https://api.deepseek.com",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openrouter": "https://openrouter.ai/api/v1",
    "atomic": "http://127.0.0.1:1337/v1",
    "omlx": "http://127.0.0.1:8000/v1",
    "custom": "http://127.0.0.1:8080/v1",
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
    "vllm": "http://localhost:8000/v1",
    "openai-compatible": "http://localhost:8000/v1",
}

FREEFALL_ENVS = {
    "FREEFALL_POINTER": "pointer",
    "FREEFALL_DEXTER_URL": "dexter_url",
    "FREEFALL_POINTER_GUARD_BOX": "pointer_guard_box",
    "FREEFALL_DEXTER_ALLOW_CLEARTEXT": "dexter_allow_cleartext",
}

# Experimental local Live paths, all off unless set to a real true
# (contracts.SETTINGS; contracts.effective_settings holds the dependency rule).
LIVE_SETTINGS = ("live_fast_commands", "live_timeline", "live_playback", "live_observer")
LOOPBACK_ONLY = ("live_playback", "live_observer")  # their media never leaves this Mac
LIVE_STATES = ("off", "ready", "starting", "on", "degraded", "unavailable")

CONFIG_PATHS = [
    Path.home() / ".config" / "freefall" / "config.toml",
    Path("freefall.toml"),
]


@dataclass
class Config:
    provider: str = "openrouter:google/gemini-3.1-flash-lite"
    decider: str = "openai:gpt-6-luna"
    dry_run: bool = True

    # capture
    max_edge: int = 1280
    fps: float = 4.0
    jpeg_quality: int = 70
    change_threshold: float = 1.5  # mean abs diff (0..255) on a small gray thumbnail
    heartbeat_s: float = 2.0  # keep a frame at least this often even if unchanged
    ring_size: int = 8
    display: int = 0  # 0 = display under the cursor, else CGDirectDisplayID index (1-based)
    exclude_bundle_ids: list[str] = field(default_factory=list)

    # brain
    max_turns: int = 6
    max_seconds: float = 120.0
    max_tokens: int = 600
    frames_per_turn: int = 1
    app_response_timeout_s: float = 1.5
    coordinate_space: str = "auto"  # how the planner writes X Y: auto (per provider) | pixels | norm1000

    # safety
    risk_threshold: float = 0.6  # normalized 0..1; at or above needs confirmation
    risk_timeout_s: float = 2.5
    risk_check: str = "mutating"  # "mutating" | "off"

    # pointer lane: the planner writes `point "Click the Apply button"` and a
    # pointer model does the mouse work. Off unless set. FREEFALL_POINTER and
    # FREEFALL_DEXTER_URL set these from the environment.
    pointer: str = ""  # "" | "dexter" | "dexter:ws://host:port/ws"
    dexter_url: str = ""
    pointer_max_seconds: float = 20.0
    # When the screen does not show the effect, Dexter presses again. Cap it.
    pointer_max_presses: int = 2
    # "x0,y0,x1,y1" in frame pixels (with a target app the frame is the app
    # crop, so these are crop-relative): refuse any frame lit outside this box
    # (privacy.check). For benches and tests against one fixture app.
    pointer_guard_box: str = ""
    # ws:// to a host that is not this Mac is refused unless this is set.
    dexter_allow_cleartext: bool = False

    # Extra JSON fields for OpenAI-compatible chat requests, e.g.
    # { chat_template_kwargs = { enable_thinking = false } } for Qwen.
    extra_body: dict[str, Any] = field(default_factory=dict)

    # voice
    stt: str = "openai:gpt-4o-mini-transcribe"
    partial_every_s: float = 1.0

    # live mode (README: Live mode)
    live_router: str = ""  # optional private, loopback intent model
    live_provider: str = "gemini-live:gemini-4-live"
    grounder: str = "gemini-computer-use:gemini-3.5-flash-lite"  # "" = AX only
    live_silence_ms: int = 300  # end-of-speech silence before the live model answers
    # Experiments, off by default. An app that sends `live.settings` replaces
    # all of these for its session; they serve clients that do not.
    live_fast_commands: bool = False
    live_timeline: bool = False
    live_playback: bool = False  # needs live_timeline and live_playback_app
    live_playback_app: str = ""  # bundle id: the one app whose sound may be heard
    live_observer: bool = False  # needs live_timeline
    live_observer_url: str = ""  # its model server on this Mac. No url or no model: no observer
    live_observer_model: str = ""

    # storage
    runs_dir: str = "runs"
    log_sessions: bool = False  # serve: write one JSONL timing log per app session to runs_dir
    data_dir: str = str(Path.home() / ".freefall")

    key_envs: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_KEY_ENVS.items()})
    base_urls: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BASE_URLS))

    # ---- secrets (never stored, read from env at call time) ----
    def api_key(self, vendor: str) -> str | None:
        for name in self.key_envs.get(vendor, []):
            value = os.environ.get(name)
            if value:
                return value
        # A server on this Mac that was configured on purpose needs no key.
        if is_loopback(self.base_url(vendor)) and self.base_url(vendor) != DEFAULT_BASE_URLS.get(vendor):
            return "local"
        return None

    def api_key_source(self, vendor: str) -> str | None:
        """Name of the env var that supplies the key (never the value)."""
        for name in self.key_envs.get(vendor, []):
            if os.environ.get(name):
                return name
        return None

    def base_url(self, vendor: str) -> str:
        env = os.environ.get(f"FREEFALL_{vendor.upper().replace('-', '_')}_BASE_URL")
        return (env or self.base_urls.get(vendor) or "").rstrip("/")

    def set_key_env(self, vendor: str, env_name: str) -> None:
        from .redact import remember_env

        remember_env(env_name)  # its value is scrubbed from provider errors
        envs = self.key_envs.setdefault(vendor, [])
        if env_name in envs:
            envs.remove(env_name)
        envs.insert(0, env_name)

    def live_request(self, *, loopback: bool, target_app: str | None) -> LiveRequest:
        """The settings for a session whose client sent none (revision 0)."""
        data = {"rev": 0, "settings": {name: getattr(self, name) for name in LIVE_SETTINGS},
                "playback_app": self.live_playback_app}
        return live_request(data, loopback=loopback, target_app=target_app)

    def public_dict(self) -> dict[str, Any]:
        """Config for logs. Contains env var names only, never values."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


def is_loopback(url: str) -> bool:
    return (urlsplit(url).hostname or "") in {"127.0.0.1", "localhost", "::1"}


@dataclass(frozen=True)
class LiveRequest:
    """What a session was asked to run, and what it may run."""

    rev: int  # echoed in the report, so the app knows which request it answers
    requested: dict[str, bool]
    allowed: dict[str, bool]  # the only switches the session may act on
    blocked: dict[str, str]  # requested but not allowed: contracts.Reason value
    playback_app: str | None


def live_request(data: dict[str, Any], *, loopback: bool, target_app: str | None) -> LiveRequest:
    """Check a `live.settings` request from the app (or `Config.live_request`).

    `loopback` is whether the client connection stays on this Mac. Playback is
    allowed only for the app it was authorized for, and only while that app is
    the session's target. Malformed settings count as off. A bad `rev` raises
    ValueError, because no report could answer it: the caller must catch that
    and keep the current settings.
    """
    from .live.contracts import Reason, effective_settings

    rev = data.get("rev")
    if type(rev) is not int or not 0 <= rev < 2**53:
        raise ValueError("invalid live settings revision")
    raw = data.get("settings")
    raw = raw if isinstance(raw, dict) else {}
    requested = {name: raw.get(name) is True for name in LIVE_SETTINGS}
    app = data.get("playback_app")
    app = app if isinstance(app, str) and 0 < len(app) <= 256 and app.isprintable() else None
    effective = effective_settings(requested)
    blocked = {name: Reason.MISSING.value for name in LIVE_SETTINGS if requested[name] and not effective[name]}
    for name in LOOPBACK_ONLY:
        if effective[name] and not loopback:
            blocked[name] = Reason.PRIVACY.value
    if effective["live_playback"] and "live_playback" not in blocked and (app is None or app != target_app):
        blocked["live_playback"] = Reason.TARGET_CHANGED.value if app and target_app else Reason.MISSING.value
    allowed = {name: effective[name] and name not in blocked for name in LIVE_SETTINGS}
    return LiveRequest(rev, requested, allowed, blocked, app)


def live_report(request: LiveRequest, states: dict[str, tuple[str, str]] | None = None) -> dict[str, Any]:
    """Data for the brain's `live.settings` event: what really runs.

    `states` maps a setting to (state, reason) as the runtime knows it. State is
    one of LIVE_STATES, reason a contracts.Reason value or "". Pass "off" or
    "unavailable" only after the feature's work has ended and its buffers are
    cleared: the app takes either as proof of that. An allowed setting missing from `states` is
    reported as unsupported, never as running.
    """
    from .live.contracts import Reason

    features = {}
    for name in LIVE_SETTINGS:
        if states and name in states:
            state, reason = states[name]  # the truth, even for a switch that should be off
        elif request.allowed[name]:
            state, reason = "unavailable", Reason.UNSUPPORTED.value
        else:
            state, reason = "off", ""
        if name in request.blocked and state == "off":
            state, reason = "unavailable", request.blocked[name]
        if state not in LIVE_STATES:
            raise ValueError("unknown live setting state")
        features[name] = {"state": state, "reason": Reason(reason).value if reason else ""}
    heard = features["live_playback"]["state"] in ("starting", "on", "degraded")
    return {"rev": request.rev, "features": features, "playback_app": request.playback_app if heard else None}


def _apply(cfg: Config, data: dict[str, Any]) -> None:
    names = {f.name for f in fields(cfg)}
    for key, value in data.items():
        key = key.replace("-", "_")
        if key == "keys" and isinstance(value, dict):
            for vendor, env_name in value.items():
                cfg.set_key_env(vendor, str(env_name))
        elif key == "base_urls" and isinstance(value, dict):
            cfg.base_urls.update({k: str(v) for k, v in value.items()})
        elif key in LIVE_SETTINGS:
            setattr(cfg, key, value is True)  # "false" in quotes must not enable one
        elif key in names:
            setattr(cfg, key, value)


def _coerce(current: Any, raw: str) -> Any:
    if isinstance(current, bool):
        return raw.lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return [p for p in raw.split(",") if p]
    return raw


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    cfg = Config()
    paths = [Path(path)] if path else CONFIG_PATHS
    for p in paths:
        if p.is_file():
            with p.open("rb") as fh:
                _apply(cfg, tomllib.load(fh))
    for f in fields(cfg):
        raw = os.environ.get(f"FREEFALL_{f.name.upper()}")
        if raw is not None and not isinstance(getattr(cfg, f.name), dict):
            setattr(cfg, f.name, _coerce(getattr(cfg, f.name), raw))
    for env, name in FREEFALL_ENVS.items():
        if os.environ.get(env):
            setattr(cfg, name, _coerce(getattr(cfg, name), os.environ[env]))
    if overrides:
        # The Mac app overrides the planner. Preserve a configured loopback
        # planner for private intent classification before applying that override.
        if not cfg.live_router and overrides.get("provider"):
            vendor, model = split_spec(cfg.provider)
            if model and is_loopback(cfg.base_url(vendor)):
                cfg.live_router = cfg.provider
        _apply(cfg, {k: v for k, v in overrides.items() if v is not None})
    return cfg


def split_spec(spec: str) -> tuple[str, str]:
    """"openrouter:google/gemini-2.5-flash" -> ("openrouter", "google/gemini-2.5-flash")."""
    vendor, sep, rest = spec.partition(":")
    if not sep:
        return vendor.strip().lower(), ""
    return vendor.strip().lower(), rest.strip()

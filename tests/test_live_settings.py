"""Experimental Live switches: loading, requests and reports (task H)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from freefall.config import LIVE_SETTINGS, LIVE_STATES, Config, live_report, live_request, load_config
from freefall.live import contracts

WIRE = json.loads((Path(__file__).parent / "live_settings_wire.json").read_text())  # also read by the Swift tests
APP = "com.example.player"
ALL = {name: True for name in LIVE_SETTINGS}
OFF = {name: False for name in LIVE_SETTINGS}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (*LIVE_SETTINGS, "live_playback_app"):
        monkeypatch.delenv(f"FREEFALL_{name.upper()}", raising=False)


def load(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return load_config(path)


def ask(settings=ALL, *, app=APP, target=APP, loopback=True, rev=1):
    return live_request({"rev": rev, "settings": settings, "playback_app": app}, loopback=loopback, target_app=target)


def test_names_match_the_contracts_and_default_to_off():
    assert LIVE_SETTINGS == contracts.SETTINGS
    cfg = Config()
    assert all(getattr(cfg, name) is False for name in LIVE_SETTINGS)
    assert cfg.live_request(loopback=True, target_app=APP).allowed == OFF


def test_config_from_before_the_switches_loads_unchanged(tmp_path):
    cfg = load(tmp_path, 'provider = "openai:gpt-6-luna"\nlive_provider = "gemini-live:gemini-4-live"\nlive_silence_ms = 250\n')
    assert (cfg.provider, cfg.live_provider, cfg.live_silence_ms) == (
        "openai:gpt-6-luna", "gemini-live:gemini-4-live", 250)
    assert cfg.live_request(loopback=True, target_app=APP).allowed == OFF


def test_config_enables_only_with_a_real_true(tmp_path, monkeypatch):
    cfg = load(tmp_path, 'live_fast_commands = true\nlive_timeline = "false"\nlive_observer = 1\n')
    assert (cfg.live_fast_commands, cfg.live_timeline, cfg.live_observer) == (True, False, False)
    monkeypatch.setenv("FREEFALL_LIVE_FAST_COMMANDS", "0")
    monkeypatch.setenv("FREEFALL_LIVE_TIMELINE", "1")
    cfg = load_config(tmp_path / "config.toml")
    assert (cfg.live_fast_commands, cfg.live_timeline) == (False, True)


def test_config_example_for_every_switch(tmp_path):
    cfg = load(tmp_path, "".join(f"{name} = true\n" for name in LIVE_SETTINGS) + f'live_playback_app = "{APP}"\n')
    request = cfg.live_request(loopback=True, target_app=APP)
    assert request.allowed == ALL and request.rev == 0
    assert cfg.provider == Config().provider and cfg.live_provider == Config().live_provider


def test_playback_and_observer_need_the_timeline():
    request = ask({**ALL, "live_timeline": False})
    assert request.allowed == {**OFF, "live_fast_commands": True}
    assert request.blocked == {"live_playback": "missing", "live_observer": "missing"}


@pytest.mark.parametrize("app, target, why", [
    (None, APP, "missing"), (APP, None, "missing"), (APP, "com.example.other", "target_changed"), (7, APP, "missing"),
])
def test_playback_is_only_for_the_app_it_was_authorized_for(app, target, why):
    request = ask(app=app, target=target)
    assert request.allowed == {**ALL, "live_playback": False}
    assert request.blocked == {"live_playback": why}


def test_playback_and_observer_stay_on_this_mac():
    request = ask(loopback=False)
    assert request.allowed == {**ALL, "live_playback": False, "live_observer": False}
    assert set(request.blocked.values()) == {"privacy"}


def test_malformed_requests_enable_nothing():
    for settings in (None, [], "live_timeline", {"live_timeline": "true", "live_fast_commands": 1, "other": True}):
        assert ask(settings).allowed == OFF
    for rev in (None, True, -1, "1", 1.0, 2**53):
        with pytest.raises(ValueError):
            ask(rev=rev)


def test_wire_example_shared_with_the_app():
    request = live_request(WIRE["request"], loopback=True, target_app=APP)
    states = {name: ("on", "") for name in LIVE_SETTINGS} | {"live_observer": ("unavailable", "unavailable")}
    assert live_report(request, states) == WIRE["report"]


def test_report_never_claims_what_the_runtime_did_not_say():
    features = live_report(ask())["features"]
    assert {f["state"] for f in features.values()} == {"unavailable"}
    assert {f["reason"] for f in features.values()} == {"unsupported"}
    report = live_report(ask(OFF, rev=9))
    assert report["rev"] == 9 and {f["state"] for f in report["features"].values()} == {"off"}


def test_report_shows_work_that_outlives_its_switch():
    report = live_report(ask(OFF), {"live_playback": ("on", "")})
    assert report["features"]["live_playback"]["state"] == "on" and report["playback_app"] == APP


def test_report_keeps_the_reason_for_a_blocked_switch():
    report = live_report(ask(target="com.example.other"), {name: ("off", "") for name in LIVE_SETTINGS})
    assert report["features"]["live_playback"] == {"state": "unavailable", "reason": "target_changed"}
    assert report["playback_app"] is None


def test_report_takes_codes_not_text():
    for bad in (("running", ""), ("unavailable", "sk-secret at http://host")):
        with pytest.raises(ValueError):
            live_report(ask(), {"live_observer": bad})
    assert "on" in LIVE_STATES

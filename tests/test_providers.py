import asyncio
import json

import httpx
import pytest

from freefall.config import Config, load_config, split_spec
from freefall.decide import get_decider
from freefall.providers import _http, get_provider
from freefall.providers.base import Message, ProviderError
from freefall.types import Frame

FRAME = Frame(b"jpg", 4, 2, 0.0)
MSGS = [Message("system", "sys"), Message("user", "do it")]


def sse(events):
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


@pytest.fixture
def mock(monkeypatch):
    seen = []

    def install(handler):
        def wrapped(request):
            seen.append(request)
            return handler(request)

        c = httpx.AsyncClient(transport=httpx.MockTransport(wrapped))
        monkeypatch.setattr(_http, "client", lambda base_url="": c)
        return seen

    return install


def collect(provider, images=(FRAME,)):
    async def go():
        return [c async for c in provider.stream(MSGS, images=images, max_tokens=50)]

    return asyncio.run(go())


def cfg_with(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return Config()


def test_anthropic_stream(mock, monkeypatch):
    seen = mock(lambda r: sse([
        {"type": "message_start", "message": {"usage": {"input_tokens": 12}}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "click 1 "}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "2\n"}},
        {"type": "message_delta", "usage": {"output_tokens": 4}},
        {"type": "message_stop"},
    ]))
    p = get_provider("anthropic:claude-haiku-5-5", cfg_with(monkeypatch, ANTHROPIC_API_KEY="k"))
    assert "".join(collect(p)) == "click 1 2\n"
    body = json.loads(seen[0].content)
    assert seen[0].headers["x-api-key"] == "k"
    assert body["system"] == "sys" and body["stream"] is True
    assert body["messages"][0]["content"][0]["type"] == "image"
    assert p.timing.input_tokens == 12 and p.timing.first_token_at is not None


def test_gemini_stream(mock, monkeypatch):
    seen = mock(lambda r: sse([
        {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": "press return\n"}]}}]},
        {"usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 3}},
    ]))
    p = get_provider("gemini:gemini-3.1-flash-lite", cfg_with(monkeypatch, GEMINI_API_KEY="g"))
    assert collect(p) == ["press return\n"]
    req = seen[0]
    assert req.url.path.endswith(":streamGenerateContent") and req.headers["x-goog-api-key"] == "g"
    body = json.loads(req.content)
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    assert "inline_data" in body["contents"][0]["parts"][0]
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}


def test_openrouter_and_compatible(mock, monkeypatch):
    seen = mock(lambda r: sse([
        {"choices": [{"delta": {"content": "wait 5"}}]},
        {"choices": [{"delta": {"content": "\n"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 2}},
    ]))
    cfg = cfg_with(monkeypatch, OPENROUTER_API_KEY="o")
    p = get_provider("openrouter:any/model-id:free", cfg)
    assert p.model == "any/model-id:free"
    assert "".join(collect(p)) == "wait 5\n"
    body = json.loads(seen[0].content)
    assert seen[0].url.host == "openrouter.ai" and seen[0].headers["authorization"] == "Bearer o"
    assert body["messages"][-1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert body["reasoning"] == {"enabled": False}
    local = get_provider("ollama:llava", cfg)
    collect(local, images=())
    assert seen[1].url.host == "localhost" and seen[1].url.port == 11434
    assert "authorization" not in seen[1].headers


def test_http_error_is_sanitized(mock, monkeypatch):
    mock(lambda r: httpx.Response(404, json={"error": {"message": "model gone", "code": 404}, "user_id": "user_secret"}))
    p = get_provider("openrouter:x/y", cfg_with(monkeypatch, OPENROUTER_API_KEY="o"))
    with pytest.raises(ProviderError) as e:
        collect(p)
    assert "model gone" in str(e.value) and "user_secret" not in str(e.value)


def test_missing_key_errors_without_network(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    p = get_provider("anthropic:x", Config())
    with pytest.raises(ProviderError):
        collect(p)


def test_registry_and_config(monkeypatch, tmp_path):
    assert split_spec("openrouter:a/b:free") == ("openrouter", "a/b:free")
    with pytest.raises(ValueError):
        get_provider("nope:x")
    with pytest.raises(ValueError):
        get_provider("anthropic")
    assert get_decider("local").name == "local"
    assert get_decider("fake").name == "fake"
    monkeypatch.setenv("MY_CLAUDE", "secret-value-123")
    toml = tmp_path / "c.toml"
    toml.write_text('provider = "anthropic:m"\nmax_turns = 9\n[keys]\nanthropic = "MY_CLAUDE"\n')
    cfg = load_config(toml)
    assert cfg.provider == "anthropic:m" and cfg.max_turns == 9
    assert cfg.api_key("anthropic") == "secret-value-123" and cfg.api_key_source("anthropic") == "MY_CLAUDE"
    assert "secret-value-123" not in json.dumps(cfg.public_dict())
    monkeypatch.setenv("FREEFALL_MAX_TURNS", "4")
    assert load_config(toml).max_turns == 4


def test_gemini_thinking_defaults_and_400_retry(mock, monkeypatch):
    from freefall.providers.gemini import default_thinking

    assert default_thinking("gemini-2.5-flash") == {"thinkingBudget": 0}
    assert default_thinking("gemini-3.5-flash-lite") == {"thinkingLevel": "minimal"}
    assert default_thinking("gemini-3-pro") is None

    def handler(request):
        body = json.loads(request.content)
        if "thinkingConfig" in body["generationConfig"]:
            return httpx.Response(400, json={"error": {"message": "Request contains an invalid argument."}})
        return sse([{"candidates": [{"content": {"parts": [{"text": "wait 1\n"}]}}]}])

    seen = mock(handler)
    p = get_provider("gemini:gemini-3.5-flash-lite", cfg_with(monkeypatch, GEMINI_API_KEY="g"))
    assert collect(p) == ["wait 1\n"]
    assert len(seen) == 2 and p.thinking is None


def test_deepseek_flash_vision_stream_and_key_isolation(mock, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    cfg = cfg_with(monkeypatch, FREEFALL_CUSTOM_API_KEY="different-local-key")
    cfg.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    with pytest.raises(ProviderError, match="DeepSeek API key"):
        get_provider("deepseek:deepseek-flash", cfg)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-test-value")
    seen = mock(lambda request: sse([{"choices": [{"delta": {"content": "done"}}]}]))
    assert collect(get_provider("deepseek:deepseek-flash", cfg)) == ["done"]
    req, = seen
    assert str(req.url) == "https://api.deepseek.com/chat/completions"
    assert req.headers["authorization"] == "Bearer deepseek-test-value"
    body = json.loads(req.content)
    assert body["thinking"] == {"type": "disabled"} and "chat_template_kwargs" not in body
    assert body["model"] == "deepseek-flash" and body["stream"]
    assert body["messages"][-1]["content"][0]["type"] == "image_url"


def test_hosted_planning_keeps_local_router_private(mock, monkeypatch, tmp_path):
    from freefall.audio.stt import FakeSTT
    from freefall.live import make_backend, cues, TOOLS
    path = tmp_path / "models.toml"
    path.write_text('provider = "custom:qwen4"\n[extra_body.chat_template_kwargs]\nenable_thinking=false\n')
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-test-value")
    monkeypatch.setenv("FREEFALL_CUSTOM_API_KEY", "local-only")
    cfg = load_config(path, {"provider": "deepseek:deepseek-flash"})
    b = make_backend("local", cfg, stt=FakeSTT(""))
    seen = mock(lambda request: httpx.Response(200, json={"choices": [{"message": {"content": '{"kind":"now"}'}}]}))

    async def run():
        await b.connect("system", TOOLS)
        assert (await cues.route(b, "show newest issues", None))["kind"] == "now"
        await b.send_frame(FRAME)
        await b._chat(b._messages(), b.tools)
        await b.close()

    asyncio.run(run())
    router, planner = seen
    assert router.url.host == "127.0.0.1" and router.headers["authorization"] == "Bearer local-only"
    assert json.loads(router.content)["model"] == "qwen4"
    assert planner.url.host == "api.deepseek.com" and planner.headers["authorization"] == "Bearer deepseek-test-value"
    body = json.loads(planner.content)
    assert body["tools"] and body["thinking"]["type"] == "disabled"
    assert "chat_template_kwargs" not in body and "image_url" in str(body["messages"])


def test_profile_no_cross_provider_auth(monkeypatch):
    cfg = cfg_with(monkeypatch, FREEFALL_PROFILE_BASE_URL="https://models.example/v1",
                   FREEFALL_CUSTOM_API_KEY="never-forward", OPENAI_API_KEY="also-private")
    monkeypatch.delenv("FREEFALL_PROFILE_API_KEY", raising=False)
    p = get_provider("profile:vision-model", cfg)
    assert "authorization" not in p.headers()
    assert p.base_url == "https://models.example/v1"


def test_profile_realtime_transport_and_scope(monkeypatch):
    from freefall.live import make_backend
    cfg = cfg_with(monkeypatch, FREEFALL_PROFILE_BASE_URL="https://models.example/v1",
                   FREEFALL_PROFILE_API_KEY="synthetic")
    with pytest.raises(ProviderError):
        make_backend("profile-realtime:voice", cfg)
    cfg.provider = "profile:vision"
    assert make_backend("profile-realtime:voice", cfg).url() == "wss://models.example/v1/realtime?model=voice"
    monkeypatch.setenv("FREEFALL_PROFILE_BASE_URL", "http://127.0.0.1:8000/v1")
    assert make_backend("profile-realtime:voice", cfg).url().startswith("ws://127.0.0.1:8000/v1/realtime?")
    monkeypatch.setenv("FREEFALL_PROFILE_BASE_URL", "http://models.example/v1")
    with pytest.raises(ProviderError):
        make_backend("profile-realtime:voice", cfg)

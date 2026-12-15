"""Opt-in OpenAI Realtime protocol on the selected compatible endpoint."""
from urllib.parse import urlsplit

from ..config import is_loopback, split_spec
from ..providers.base import ProviderError
from .openai import OpenAIRealtimeBackend


class ProfileRealtimeBackend(OpenAIRealtimeBackend):
    vendor = "profile"

    def url(self):
        return super().url().replace("http://", "ws://", 1)


def create(model, config, **kw):
    url = config.base_url("profile")
    parts = urlsplit(url)
    if (split_spec(config.provider)[0] != "profile" or not model or not parts.hostname
            or parts.username is not None or parts.password is not None or parts.query or parts.fragment
            or not (parts.scheme == "https" or (parts.scheme == "http" and is_loopback(url)))):
        raise ProviderError("Select a compatible realtime profile and model")
    return ProfileRealtimeBackend(model, api_key=config.api_key("profile"), base_url=url,
                                  transcribe=None, **kw)

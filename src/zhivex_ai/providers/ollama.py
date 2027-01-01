from __future__ import annotations

import os
from urllib.parse import urlsplit

from .._http import Fetcher
from ..types import AgentCapabilities, PortableSupport
from ._gateway_media import install_ollama_media
from .base import create_provider_bundle
from ._decisions import decision_model_factory
from .openai_compat import create_openai_compatible_provider


def _default_api_key(base_url: str) -> str:
    # OLLAMA_API_KEY is a cloud credential. Keep it away from other servers.
    url = urlsplit(base_url)
    if url.scheme == "https" and url.hostname == "ollama.com":
        return (os.getenv("OLLAMA_API_KEY") or "").strip() or "ollama"
    return "ollama"


def create_ollama(
    *,
    api_key: str | None = None,
    base_url: str = "http://localhost:11434/v1",
    fetch: Fetcher | None = None,
):
    resolved_key = api_key or _default_api_key(base_url)
    native = create_openai_compatible_provider(
        provider_name="ollama",
        env_var="OLLAMA_API_KEY",
        api_key=resolved_key,
        base_url=base_url,
        fetch=fetch,
    )
    install_ollama_media(native)
    native._decision_model_factory = decision_model_factory(
        "ollama", base_url, fetch, api_key=resolved_key
    )
    return create_provider_bundle(
        name="ollama",
        native=native,
        agent_capabilities=native.language_model("").capabilities.agent_capabilities or AgentCapabilities(),
        portable_support=PortableSupport(
            text_generation=True,
            streaming=True,
            structured_output=True,
            tools=True,
            embeddings=True,
            grounding=False,
            retrieval=True,
            transcription=True,
            speech=True,
            portable_badge=False,
            tier="compatibility",
        ),
    )

"""Beta namespace for the bundled model catalog and provider capability discovery.

All objects are compatibility re-exports of the same objects available from
:mod:`zhivex_ai`.
"""

from __future__ import annotations

from ..catalog import (
    default_model_catalog,
)
from ..messages import (
    get_agent_capabilities,
    get_agent_support_tier,
)
from ..provider_support import (
    ProviderSupportRow,
    build_provider_support_rows,
    render_provider_support_markdown,
)
from ..types import (
    NativeSupport,
    PortableProviderTier,
    PortableSupport,
)

__all__ = [
    "NativeSupport",
    "PortableProviderTier",
    "PortableSupport",
    "ProviderSupportRow",
    "build_provider_support_rows",
    "default_model_catalog",
    "get_agent_capabilities",
    "get_agent_support_tier",
    "render_provider_support_markdown",
]

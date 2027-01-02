"""Beta namespace for message helpers, content parts and custom model contracts.

All objects are compatibility re-exports of the same objects available from
:mod:`zhivex_ai`.
"""

from __future__ import annotations

from ..errors import (
    ParseError,
)
from ..messages import (
    assistant,
    create_text_message,
    remote_tool,
    system,
    text_part,
    tool_call_part,
    tool_result_part,
    user,
)
from ..providers.base import (
    PortableProviderNamespace,
    ProviderBundle,
)
from ..types import (
    ContentPart,
    EmbeddingPart,
    FilePart,
    GenerateResult,
    GroundingSource,
    ImagePart,
    MCPServerConfig,
    MCPToolConfig,
    MessageRole,
    ModelGenerateInput,
    PortableDocument,
    PortableGroundingConfig,
    PortableRetrievalConfig,
    ReasoningConfig,
    RemoteHTTPToolConfig,
    StreamFinishEvent,
    StreamTextDeltaEvent,
    TextPart,
    ToolSource,
)

__all__ = [
    "ContentPart",
    "EmbeddingPart",
    "FilePart",
    "GenerateResult",
    "GroundingSource",
    "ImagePart",
    "MCPServerConfig",
    "MCPToolConfig",
    "MessageRole",
    "ModelGenerateInput",
    "ParseError",
    "PortableDocument",
    "PortableGroundingConfig",
    "PortableProviderNamespace",
    "PortableRetrievalConfig",
    "ProviderBundle",
    "ReasoningConfig",
    "RemoteHTTPToolConfig",
    "StreamFinishEvent",
    "StreamTextDeltaEvent",
    "TextPart",
    "ToolSource",
    "assistant",
    "create_text_message",
    "remote_tool",
    "system",
    "text_part",
    "tool_call_part",
    "tool_result_part",
    "user",
]

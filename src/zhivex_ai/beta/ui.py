"""Beta namespace for UI message parsing and serialization.

All objects are compatibility re-exports of the same objects available from
:mod:`zhivex_ai`.
"""

from __future__ import annotations

from ..transport import (
    create_ui_message_json_response,
    create_ui_message_lines_response,
    parse_ui_message_request,
)
from ..types import (
    UIMessage,
    UIMessageChunk,
    UIMessageProviderDataChunk,
    UIMessageToolApprovalChunk,
)
from ..ui import (
    collect_ui_message,
    deserialize_ui_message,
    deserialize_ui_message_chunk,
    from_ui_message,
    from_ui_messages,
    serialize_ui_message,
    serialize_ui_message_chunk,
    to_ui_message,
    to_ui_message_stream,
    to_ui_messages,
)

__all__ = [
    "UIMessage",
    "UIMessageChunk",
    "UIMessageProviderDataChunk",
    "UIMessageToolApprovalChunk",
    "collect_ui_message",
    "create_ui_message_json_response",
    "create_ui_message_lines_response",
    "deserialize_ui_message",
    "deserialize_ui_message_chunk",
    "from_ui_message",
    "from_ui_messages",
    "parse_ui_message_request",
    "serialize_ui_message",
    "serialize_ui_message_chunk",
    "to_ui_message",
    "to_ui_message_stream",
    "to_ui_messages",
]

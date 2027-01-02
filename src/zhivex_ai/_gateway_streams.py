"""Gateway stream result wrappers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, Awaitable, Callable
from typing import Any, TypeVar

from ._gateway_attempts import _is_refusal_result as _is_refusal_result
from ._gateway_contracts import GatewayError as GatewayError
from ._gateway_contracts import GatewayObjectResponse as GatewayObjectResponse
from ._gateway_contracts import GatewayResponse as GatewayResponse
from ._streaming import Broadcast, OwnedStream, stream_activity
from .generate_object import _object_events
from .types import (
    StreamErrorEvent,
    StreamObjectCompleteEvent,
    StreamObjectPartialEvent,
    StreamProviderDataEvent,
    StreamTextDeltaEvent,
)

_ResponseT = TypeVar("_ResponseT", bound=GatewayResponse)

class _GatewayStreamResult(OwnedStream[_ResponseT]):
    def __init__(
        self,
        route: Callable[[_GatewayStreamResult], Awaitable[_ResponseT]],
        *,
        stream_buffer_size: int | None,
    ) -> None:
        self._broadcast = Broadcast(max_events=stream_buffer_size)
        self.committed = False
        self._refusal_events: list[Any] = []
        self._runner = asyncio.create_task(self._produce(route))
        # Event-only consumers receive the failure through the stream.
        self._runner.add_done_callback(lambda task: None if task.cancelled() else task.exception())

    async def _produce(
        self, route: Callable[[_GatewayStreamResult], Awaitable[_ResponseT]],
    ) -> _ResponseT:
        try:
            response = await route(self)
            if not self.committed:
                for event in self._refusal_events:
                    await self._broadcast.publish(event)
            if isinstance(response, GatewayObjectResponse):
                await self._broadcast.publish(StreamObjectCompleteEvent(object=response.object))
            return response
        except Exception as error:
            await self._broadcast.publish(StreamErrorEvent(error=error))
            raise
        finally:
            await self._broadcast.close()

    async def consume(
        self,
        open_stream: Callable[..., Any],
        *,
        first_event_timeout: asyncio.Timeout,
        fallback_on_refusal: bool,
        idle_timeout_ms: int | None = None,
    ) -> Any:
        # Forward directly from the producer. An internal replay subscriber
        # could miss an entire burst before getting scheduled.
        held_refusal: list[Any] = []
        refused = False

        def extend_timeout() -> None:
            if first_event_timeout.expired():
                return
            if idle_timeout_ms is not None:
                first_event_timeout.reschedule(asyncio.get_running_loop().time() + idle_timeout_ms / 1000)
            elif first_event_timeout.when() is not None:
                first_event_timeout.reschedule(None)

        async def forward(event: Any) -> None:
            nonlocal refused
            if isinstance(event, StreamErrorEvent):
                raise event.error or GatewayError("Provider stream returned an error.", False)
            extend_timeout()
            if not self.committed and fallback_on_refusal:
                refused = refused or _is_refusal_result(event)
                # Metadata such as a response reference precedes the finish
                # event, so it must not commit the stream before the outcome is known.
                if refused or isinstance(event, StreamProviderDataEvent):
                    held_refusal.append(event)
                    return
            self.committed = True
            for held in held_refusal:
                await self._broadcast.publish(held)
            held_refusal.clear()
            await self._broadcast.publish(event)

        token = stream_activity.set(extend_timeout)
        try:
            # The stream producer task inherits this context.
            upstream = open_stream(on_event=forward, stream_buffer_size=1)
        finally:
            stream_activity.reset(token)
        try:
            final = await upstream.collect()
            if held_refusal:
                self._refusal_events = held_refusal
            return final
        finally:
            await upstream.aclose()

    def event_stream(self) -> AsyncIterable[Any]:
        return self._broadcast.stream()

    async def text_stream(self) -> AsyncIterable[str]:
        async for event in self._broadcast.stream():
            if isinstance(event, StreamTextDeltaEvent):
                yield event.text_delta
            elif isinstance(event, StreamErrorEvent) and event.error is not None:
                raise event.error

    async def collect(self) -> _ResponseT:
        try:
            return await self._runner
        finally:
            if self._runner.cancelled():
                await self._broadcast.close()


class _GatewayStreamObjectResult(_GatewayStreamResult[GatewayObjectResponse]):
    def event_stream(self) -> AsyncIterable[Any]:
        return _object_events(self._broadcast.stream())

    async def partial_object_stream(self) -> AsyncIterable[Any]:
        async for event in self.event_stream():
            if isinstance(event, StreamObjectPartialEvent):
                yield event.partial_object
            elif isinstance(event, StreamErrorEvent) and event.error is not None:
                raise event.error


# Keep historical pickle paths and module identity.
for _moved in (
    _GatewayStreamResult,
    _GatewayStreamObjectResult,
):
    _moved.__module__ = "zhivex_ai.gateway"
del _moved

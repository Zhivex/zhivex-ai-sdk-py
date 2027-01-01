from __future__ import annotations

import math
from contextlib import asynccontextmanager
from typing import Any

from anyio import CancelScope
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from zhivex_ai import (
    ConfigurationError,
    aclose_default_clients,
    ParseError,
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderResponseError,
    UnsupportedFeatureError,
    ValidationError,
    create_openai,
    stream_text,
    to_text_stream_response,
    to_ui_message_stream_response,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        yield
    finally:
        await aclose_default_clients()


app = FastAPI(title="Zhivex AI SDK FastAPI Streaming Example", lifespan=lifespan)


class StreamRequest(BaseModel):
    prompt: str = Field(min_length=1)
    system: str | None = None
    model: str = "gpt-5.6-terra"
    timeout_ms: int = Field(default=30_000, gt=0)


def _http_exception_from_sdk_error(error: Exception) -> HTTPException:
    if isinstance(error, (ValidationError, ParseError, UnsupportedFeatureError)):
        return HTTPException(status_code=400, detail=str(error))
    if isinstance(error, ConfigurationError):
        return HTTPException(status_code=500, detail="Server configuration error.")
    if isinstance(error, ProviderHTTPError):
        headers: dict[str, str] = {}
        if error.retry_after_ms is not None:
            headers["Retry-After"] = str(max(1, math.ceil(error.retry_after_ms / 1000)))
        return HTTPException(
            status_code=503 if error.retryable else 502,
            detail={
                "message": "Upstream provider request failed.",
                "provider_status": error.status,
                "retryable": error.retryable,
            },
            headers=headers,
        )
    if isinstance(error, ProviderConnectionError):
        status_code = 504 if error.timed_out else 503 if error.retryable else 502
        return HTTPException(status_code=status_code, detail="Upstream provider is unreachable.")
    if isinstance(error, ProviderResponseError):
        return HTTPException(status_code=502, detail="Upstream provider returned an invalid response.")
    return HTTPException(status_code=500, detail="Internal server error.")


async def _wait_for_first_chunk(response: Any, result: Any) -> Any:
    # Provider failures happen after stream_text() returns. Waiting for the
    # first chunk lets the handler map early failures to an HTTP error status.
    chunks = aiter(response.body)
    try:
        first = await anext(chunks, None)
    except BaseException:
        with CancelScope(shield=True):
            await result.aclose()
        raise

    async def body():
        if first is not None:
            yield first
            async for chunk in chunks:
                yield chunk

    response.body = body()
    return response


def _to_fastapi_stream(response: Any, result: Any) -> StreamingResponse:
    async def body():
        try:
            # A failure after the first chunk aborts the connection, so clients
            # can tell an incomplete stream from a finished one.
            async for chunk in response.body:
                yield chunk
        finally:
            # Starlette cancels the response scope on disconnect. Shield cleanup
            # so provider shutdown can finish inside that cancelled scope.
            with CancelScope(shield=True):
                await result.aclose()

    return StreamingResponse(
        body(),
        status_code=response.status_code,
        headers=response.headers,
        media_type=response.headers.get("content-type"),
    )


@app.post("/v1/chat/stream")
async def stream_chat(request: StreamRequest) -> StreamingResponse:
    provider = create_openai()
    try:
        result = stream_text(
            model=provider(request.model),
            prompt=request.prompt,
            system=request.system,
            timeout_ms=request.timeout_ms,
            total_timeout_ms=request.timeout_ms,
            retry_jitter=0.2,
            stream_buffer_size=4096,
        )
        response = await _wait_for_first_chunk(to_text_stream_response(result), result)
        return _to_fastapi_stream(response, result)
    except Exception as error:
        raise _http_exception_from_sdk_error(error) from error


@app.post("/v1/chat/ui-stream")
async def stream_chat_ui(request: StreamRequest) -> StreamingResponse:
    provider = create_openai()
    try:
        result = stream_text(
            model=provider(request.model),
            prompt=request.prompt,
            system=request.system,
            timeout_ms=request.timeout_ms,
            total_timeout_ms=request.timeout_ms,
            retry_jitter=0.2,
            stream_buffer_size=4096,
        )
        return _to_fastapi_stream(to_ui_message_stream_response(result), result)
    except Exception as error:
        raise _http_exception_from_sdk_error(error) from error


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "examples.integrations.fastapi_streaming_api:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )

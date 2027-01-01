"""Offline transports shared by the media client tests."""

import asyncio
import base64
import json

from zhivex_ai._http import BufferedResponse


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def reply(payload=None, status=200, headers=None):
    body = payload if isinstance(payload, bytes) else json.dumps(payload if payload is not None else {}).encode()
    return BufferedResponse(status, body, headers or {})


class FakeHTTP:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    async def __call__(self, url, *, method="POST", headers, json_body=None, body=None, timeout_ms, stream=False):
        self.calls.append({"url": url, "method": method, "headers": headers, "json": json_body, "body": body,
                           "timeout_ms": timeout_ms})
        response = self.responses.pop(0) if self.responses else {}
        return response if isinstance(response, BufferedResponse) else reply(response)

    @property
    def last(self):
        return self.calls[-1]


class FakeSocket:
    def __init__(self, *events, on_send=None):
        self.sent = []
        self.incoming = asyncio.Queue()
        self.closed = False
        self.on_send = on_send
        for event in events:
            self.incoming.put_nowait(event)

    async def send_json(self, payload):
        self.sent.append(payload)
        if self.on_send:
            for event in self.on_send(payload) or ():
                self.incoming.put_nowait(event)

    async def recv_json(self):
        event = await self.incoming.get()
        if isinstance(event, Exception):
            raise event
        return event

    async def close(self):
        self.closed = True


class FakeConnector:
    def __init__(self, *sockets):
        self.sockets = list(sockets)
        self.calls = []

    async def __call__(self, url, headers, options):
        self.calls.append((url, headers))
        socket = self.sockets.pop(0)
        if isinstance(socket, Exception):
            raise socket
        return socket


class BinarySocket(FakeSocket):
    def __init__(self, *events, on_send=None):
        super().__init__(*events, on_send=on_send)
        self.binary = []

    async def send_bytes(self, data):
        self.binary.append(data)


async def collect(session):
    async with asyncio.timeout(2):
        return [event async for event in session.event_stream()]


async def take(stream, count):
    async with asyncio.timeout(2):
        return [await anext(stream) for _ in range(count)]

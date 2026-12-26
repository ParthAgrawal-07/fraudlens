"""Brotli and gzip for text responses (FL-88).

Render's edge compresses for the live demo already; this covers every other way to run the
image, and traffic between the edge and the API. A score is smaller than ``MIN_BYTES`` and
passes through untouched, so scoring latency does not change.
"""

from __future__ import annotations

import gzip

import brotli
from starlette.types import ASGIApp, Message, Receive, Scope, Send

#: Below this, compression saves less than one network packet.
MIN_BYTES = 1024
#: Brotli 0-11 and gzip 1-9: levels that are quick enough to run per response.
BROTLI_QUALITY = 5
GZIP_LEVEL = 6
TEXT_TYPES = ("text/", "application/json", "application/problem+json", "application/openmetrics")


def choose_encoding(accept: str) -> str | None:
    """``br``, ``gzip`` or None for an Accept-Encoding header; Brotli wins a tie."""
    weights: dict[str, float] = {}
    for part in accept.lower().split(","):
        name, *params = (p.strip() for p in part.split(";"))
        weight = 1.0
        for param in params:
            if param.startswith("q="):
                try:
                    weight = float(param[2:])
                except ValueError:
                    weight = 0.0
        if name:
            weights[name] = weight
    anything = weights.get("*", 0.0)
    offers = {name: weights.get(name, anything) for name in ("br", "gzip")}
    best = max(offers, key=lambda name: offers[name])
    return best if offers[best] > 0 else None


def compress(body: bytes, encoding: str) -> bytes:
    if encoding == "br":
        packed: bytes = brotli.compress(body, mode=brotli.MODE_TEXT, quality=BROTLI_QUALITY)
        return packed
    return gzip.compress(body, compresslevel=GZIP_LEVEL, mtime=0)


class CompressionMiddleware:
    """Compresses whole text responses. A response sent in several parts is left alone."""

    def __init__(self, app: ASGIApp, min_bytes: int = MIN_BYTES) -> None:
        self.app = app
        self.min_bytes = min_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        accept = b",".join(v for k, v in scope.get("headers", []) if k == b"accept-encoding")
        encoding = choose_encoding(accept.decode("latin-1"))
        start: Message | None = None

        async def packed(message: Message) -> None:
            nonlocal start
            if message["type"] == "http.response.start":
                start = message
                return
            if start is not None:
                head, start = start, None
                head, message = self._pack(head, message, encoding)
                await send(head)
            await send(message)

        await self.app(scope, receive, packed)

    def _pack(
        self, head: Message, message: Message, encoding: str | None
    ) -> tuple[Message, Message]:
        headers = [(bytes(k).lower(), bytes(v)) for k, v in head.get("headers", [])]
        kind = next((v for k, v in headers if k == b"content-type"), b"").decode("latin-1")
        body = message.get("body", b"")
        if (
            message["type"] != "http.response.body"
            or message.get("more_body", False)
            or len(body) < self.min_bytes
            or not kind.startswith(TEXT_TYPES)
            or any(k == b"content-encoding" for k, _ in headers)
        ):
            return head, message
        # A cache must keep the variants apart even when this one is not compressed.
        headers.append((b"vary", b"Accept-Encoding"))
        if encoding is not None:
            body = compress(body, encoding)
            headers = [(k, v) for k, v in headers if k != b"content-length"]
            headers.append((b"content-encoding", encoding.encode()))
            headers.append((b"content-length", str(len(body)).encode()))
        return {**head, "headers": headers}, {**message, "body": body}

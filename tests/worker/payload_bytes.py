from typing import Any


class _Sink:
    """Takes what an aiohttp payload writes, as the stream writer a request gives it."""

    def __init__(self):
        self.data = b''

    async def write(self, data: bytes) -> None:
        self.data += bytes(data)

    async def write_eof(self, data: bytes = b'') -> None:
        self.data += bytes(data)


async def payload_bytes(payload: Any) -> bytes:
    """A payload's bytes through `write()`, which every aiohttp version the package supports has (as_bytes is newer)."""
    sink = _Sink()
    await payload.write(sink)
    return sink.data

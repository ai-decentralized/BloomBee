"""Lean data-plane channel: persistent TCP + length-prefixed frames.

Prototype for replacing the libp2p daemon hop on the data plane (steps and
pushes). The DHT keeps doing discovery; tensors move over this channel with a
4-byte length header, no protobuf envelope, no daemon round trip.
"""
from __future__ import annotations

import asyncio
import struct
import time

HDR = struct.Struct("!I")


async def _read_frame(reader: asyncio.StreamReader) -> bytes:
    hdr = await reader.readexactly(HDR.size)
    (n,) = HDR.unpack(hdr)
    return await reader.readexactly(n)


async def _write_frame(writer: asyncio.StreamWriter, payload: bytes) -> None:
    writer.write(HDR.pack(len(payload)) + payload)
    await writer.drain()


async def serve_echo(port: int, host: str = "0.0.0.0") -> asyncio.AbstractServer:
    async def handle(reader, writer):
        try:
            while True:
                payload = await _read_frame(reader)
                await _write_frame(writer, payload)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    return await asyncio.start_server(handle, host, port, reuse_address=True)


class FastChannelClient:
    """One persistent connection; round trips are a single write+read pair."""

    def __init__(self, host: str, port: int) -> None:
        self._host, self._port = host, port
        self._reader = None
        self._writer = None

    async def connect(self, timeout: float = 3.0) -> None:
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(self._host, self._port, limit=1 << 20), timeout
        )
        try:
            self._writer.get_extra_info("socket").setsockopt(6, 1, 1)  # TCP_NODELAY
        except Exception:
            pass

    async def roundtrip(self, payload: bytes) -> bytes:
        if self._writer is None:
            await self.connect()
        await _write_frame(self._writer, payload)
        return await _read_frame(self._reader)

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=32800)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    srv = asyncio.get_event_loop().run_until_complete(serve_echo(args.port, args.host))
    print(f"fastchannel echo on {args.host}:{args.port}", flush=True)
    asyncio.get_event_loop().run_forever()


async def serve_tokens(port: int, step_fn, host: str = "0.0.0.0"):
    """Token protocol for the monolithic executor.

    request:  u32 n + int64[n] token ids
    response: u32 k + int64[k] generated tokens
    """
    import torch

    async def handle(reader, writer):
        try:
            while True:
                (n,) = HDR.unpack(await reader.readexactly(HDR.size))
                raw = await reader.readexactly(8 * n)
                ids = torch.frombuffer(bytearray(raw), dtype=torch.int64).view(1, -1)
                out = step_fn(ids).reshape(-1).to(torch.int64).cpu().numpy().tobytes()
                writer.write(HDR.pack(len(out) // 8) + out)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    return await asyncio.start_server(handle, host, port, reuse_address=True)


class FastTokenClient:
    """Client side of the token protocol (same framing as FastChannelClient)."""

    def __init__(self, host: str, port: int) -> None:
        self._host, self._port = host, port
        self._reader = None
        self._writer = None

    async def connect(self, timeout: float = 3.0) -> None:
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(self._host, self._port), timeout
        )
        try:
            self._writer.get_extra_info("socket").setsockopt(6, 1, 1)
        except Exception:
            pass

    async def step(self, ids) -> list:
        import torch

        arr = ids.reshape(-1).to(torch.int64).cpu().numpy().tobytes()
        self._writer.write(HDR.pack(len(arr) // 8) + arr)
        await self._writer.drain()
        (k,) = HDR.unpack(await self._reader.readexactly(HDR.size))
        raw = await self._reader.readexactly(8 * k)
        return torch.frombuffer(bytearray(raw), dtype=torch.int64).tolist()

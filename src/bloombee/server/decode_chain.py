"""Synchronous decode chain: the pipeline generates, the client only collects.

A BloomBee client normally drives every token: it embeds, sends hidden states
to the first worker, the last worker sends hidden states back, the client runs
the LM head and starts over. Every token therefore pays a full client round
trip (two libp2p exchanges) on top of the pipeline itself.

This module keeps the autoregressive loop *inside* the pipeline. Two layouts
are supported and both talk over one persistent TCP connection per hop (the
DHT is not on the data path):

1. Linear - the last stage owns the lm_head:

       client --T--> head stage (embed + first layers)
                           |  --H-->  tail stage (last layers + lm_head)
                           |  <--T--   next token
       client <--T----------+

2. Edge node (BLOOMBEE_HEAD_ON_EDGE=1) - the stage that embeds also owns the
   head, so a CPU laptop never has to stream the huge fp32 lm_head:

       client --T--> edge stage (embed + layers 0:k + norm + lm_head)
                           |  --H-->  middle stage (layers k:n, no head)
                           |  <--H--
                      applies the lm_head locally --T--> client

Frames (no protobuf envelope):
    'T' + u32 n + int64[n]                  token ids
    'H' + u32 rows + u32 dim + float32[...] hidden states
    'G' + u32 k                             generate k tokens from the last one
    'S' + u32 flags + u32 rows + u32 max_len  greeting: what this stage can do
    'P' + u32 T_milli + u32 p_milli + u32 seed  per-session sampling parameters

A token/hidden frame with more than one element starts a new session, a
single-element frame continues the current one.
"""
from __future__ import annotations

import asyncio
import logging
import os
import struct
import threading
import time
from typing import Any, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

TRACE = os.environ.get("BLOOMBEE_CHAIN_TRACE", "0") == "1"

_U32 = struct.Struct("!I")
MAX_HIDDEN_ROWS = 8192


def _trace_frame(role: str, t0: float, *, local: float, down: float, payload: torch.Tensor) -> None:
    if not TRACE:
        return
    total = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "[CHAIN_STEP] role=%s cols=%d local=%.2f ms downstream=%.2f ms total=%.2f ms",
        role, payload.shape[1], local * 1000.0, down * 1000.0, total,
    )


def _encode_tokens(ids: torch.Tensor) -> bytes:
    flat = ids.reshape(-1).to(torch.int64).cpu().contiguous()
    return b"T" + _U32.pack(flat.numel()) + flat.numpy().tobytes()


def _encode_hidden(hidden: torch.Tensor) -> bytes:
    if hidden.dim() == 3:
        b, t, d = hidden.shape
        rows, dim = b * t, d
    else:  # [rows, dim]
        rows, dim = hidden.shape
    flat = hidden.reshape(rows, dim).detach().to(torch.float32).cpu().contiguous()
    return b"H" + _U32.pack(rows) + _U32.pack(dim) + flat.numpy().tobytes()


def _encode_count(k: int) -> bytes:
    return b"G" + _U32.pack(int(k))


def _encode_hello(sampling: bool, rows: int, max_len: int) -> bytes:
    """Greeting: what this stage can do, so a client can tell greedy from sampled."""
    return b"S" + _U32.pack(1 if sampling else 0) + _U32.pack(int(rows)) + _U32.pack(int(max_len))


def _encode_sampling(temperature: float, top_p: float, seed: int) -> bytes:
    return (b"P" + _U32.pack(int(round(max(0.0, temperature) * 1000)))
            + _U32.pack(int(round(min(1.0, max(0.0, top_p)) * 1000)))
            + _U32.pack(int(seed) & 0xFFFFFFFF))


def _encode_frame(kind: str, value: torch.Tensor) -> bytes:
    return _encode_tokens(value) if kind == "T" else _encode_hidden(value)


async def _read_frame(reader: asyncio.StreamReader) -> Tuple[str, Any]:
    kind = await reader.readexactly(1)
    if kind == b"T":
        (n,) = _U32.unpack(await reader.readexactly(4))
        raw = await reader.readexactly(8 * n)
        return "T", torch.frombuffer(bytearray(raw), dtype=torch.int64).view(1, n)
    if kind == b"G":
        (k,) = _U32.unpack(await reader.readexactly(4))
        return "G", int(k)
    if kind == b"S":  # server greeting: flags, rows, max_len
        flags, rows, max_len = struct.unpack("!III", await reader.readexactly(12))
        return "S", bool(flags & 1), int(rows), int(max_len)
    if kind == b"P":  # per-session sampling: temperature, top-p (milli), seed
        t_ms, p_ms, seed = struct.unpack("!III", await reader.readexactly(12))
        return "P", (t_ms / 1000.0, p_ms / 1000.0, int(seed))
    if kind == b"H":
        (rows,) = _U32.unpack(await reader.readexactly(4))
        (dim,) = _U32.unpack(await reader.readexactly(4))
        if rows > MAX_HIDDEN_ROWS:
            raise ValueError(f"hidden frame too large: rows={rows}")
        raw = await reader.readexactly(4 * rows * dim)
        return "H", torch.frombuffer(bytearray(raw), dtype=torch.float32).view(1, rows, dim)
    raise ValueError(f"bad frame kind {kind!r}")


async def _write_frame(writer: asyncio.StreamWriter, kind: str, value: torch.Tensor,
                      drain: bool = True) -> None:
    """Send one frame; `drain=False` lets a token stream fill the socket buffer first.

    A token frame is 13 bytes, and awaiting `drain()` for each of them costs an event
    loop turn per token on the hot path. The buffer is flushed once it grows past
    64 KiB (or when the caller asks), which keeps backpressure for a slow client.
    """
    writer.write(_encode_frame(kind, value))
    if drain or writer.transport.get_write_buffer_size() > (1 << 16):
        await writer.drain()


class ChainClient:
    """Bidirectional exchange with the next stage."""

    def __init__(self, host: str, port: int) -> None:
        self._host, self._port = host, port
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None

    async def connect(self, timeout: float = 5.0) -> None:
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(self._host, self._port, limit=1 << 22), timeout
        )
        try:  # one small frame per token must not wait for Nagle
            self._writer.get_extra_info("socket").setsockopt(6, 1, 1)
        except Exception:
            pass
        kind, *info = await _read_frame(self._reader)  # the stage greets first
        if kind != "S":
            raise RuntimeError(f"unexpected greeting {kind!r}")
        self.info = tuple(info)

    async def send_sampling(self, temperature: float, top_p: float, seed: int) -> None:
        """Pass a session's parameters to the stage that actually decides tokens."""
        if self._writer is None:
            await self.connect()
        self._writer.write(_encode_sampling(temperature, top_p, seed))
        await self._writer.drain()

    async def exchange(self, kind: str, payload: torch.Tensor) -> Tuple[str, torch.Tensor]:
        """Send one frame and return whatever kind of frame the downstream sent back."""
        if self._writer is None:
            await self.connect()
        self._writer.write(_encode_frame(kind, payload))
        await self._writer.drain()
        return await _read_frame(self._reader)

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


class RowEngine:
    """One batched replay serves one token per session (one KV row each).

    The replay width is the deployment's `rows` (BLOOMBEE_CHAIN_BATCH), never the
    number of clients currently online: a narrower GEMM selects a different tiling,
    and at an fp16 near-tie that flips a token. With a fixed width the same prompt
    decodes to the same tokens whether one client is connected or all of them.

    The stage owns a single executor with `rows` KV slots. A connection takes a row
    for its session; a small scheduler collects the pending token of every row and
    hands them to one replay, then scatters the results. Weights are read once for
    all rows, which is what makes several clients cheap instead of additive.
    """

    def __init__(self, executor: Any, rows: int) -> None:
        self.executor = executor
        self.rows = int(rows)
        self._free = list(range(self.rows))
        self._pending = {}
        self._task: Optional[asyncio.Task] = None
        # prefill and step both run in worker threads; the executor's KV/positions
        # are shared, so they must never run at the same time
        self._lock = asyncio.Lock()

    @property
    def active(self) -> int:
        """How many connections hold a row right now (the batch they can form)."""
        return self.rows - len(self._free)

    def set_sampling(self, row: int, temperature: float, top_p: float, seed: int) -> None:
        self.executor.set_sampling(temperature, top_p, seed, row)

    def acquire(self) -> Optional[int]:
        return self._free.pop() if self._free else None

    def release(self, row: int) -> None:
        self._free.append(row)

    async def prefill(self, row: int, ids: torch.Tensor) -> torch.Tensor:
        async with self._lock:
            return await asyncio.get_running_loop().run_in_executor(None, self.executor.prefill_row, row, ids)

    async def step(self, row: int, token: int) -> int:
        fut = asyncio.get_running_loop().create_future()
        self._pending[row] = (int(token), fut)
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._pump())
        return await fut

    async def _pump(self) -> None:
        loop = asyncio.get_running_loop()
        window = float(os.environ.get("BLOOMBEE_CHAIN_BATCH_WINDOW_MS", "1.0")) / 1000.0
        while self._pending:
            if window > 0 and len(self._pending) < self.active:
                # Give the other *connected* sessions a moment to submit their token,
                # so one replay serves several sessions instead of one at a time.
                # Waiting for rows nobody holds would be pure latency: with one
                # client online this branch is never taken.
                await asyncio.sleep(window)
            batch, self._pending = self._pending, {}
            tokens = torch.zeros(self.rows, 1, dtype=torch.long)
            active = torch.zeros(self.rows, dtype=torch.bool)
            for row, (tok, _) in batch.items():
                tokens[row, 0] = tok
                active[row] = True
            _t0 = time.perf_counter()
            try:
                async with self._lock:
                    out = await loop.run_in_executor(None, self.executor.step_rows, tokens, active)
            except Exception as exc:  # fail the waiters instead of leaving them hanging
                for row, (_, fut) in batch.items():
                    if not fut.done():
                        fut.set_exception(exc)
                self._pending.clear()
                return
            if TRACE:
                logger.info("[CHAIN_BATCH] rows=%s active=%d took=%.2f ms",
                            sorted(batch), int(active.sum()), (time.perf_counter() - _t0) * 1000)
            for row, (_, fut) in batch.items():
                if not fut.done():
                    fut.set_result(int(out[row, 0]))


class ChainStage:
    """One pipeline stage. Every connection gets its own executor replica.

    `pool` is a MonolithicPool: handlers and the chain share the same replicas,
    so a chain session can never touch an RPC session's KV cache. A replica is
    taken when a connection is accepted and returned when it closes.
    """

    def __init__(
        self,
        pool: Any,
        want_embed: bool,
        want_head: bool,
        next_addr: Optional[str] = None,
        engine: Optional[RowEngine] = None,
    ) -> None:
        self.pool = pool
        self.want_embed = want_embed
        self.want_head = want_head
        self.next_addr = next_addr
        # A standalone head stage can batch every connection into one replay.
        self.engine = engine if next_addr is None and want_head else None
        self.max_len = int(getattr(pool.executor(0), "max_len", 0))
        # set by the startup probe: this stage may have no head, but a later one has
        self.downstream_sampling = False

    def sampling_enabled(self) -> bool:
        """Can this chain sample? Either here or on the stage that owns the head."""
        executor = self.engine.executor if self.engine is not None else self.pool.executor(0)
        local = bool(getattr(executor, "_samp_rows", None) or getattr(executor, "_samp_single", None))
        return bool(local or (self.next_addr is not None and self.downstream_sampling))

    def source(self, slot: int) -> Any:
        """A GPU worker talks to its executor through the service thread."""
        return self.pool.executor(slot) if self.pool.in_process else self.pool.service(slot)


class _StageSession:
    """Per-connection state: one replica, one downstream link, one last token."""

    def __init__(self, stage: ChainStage, writer: asyncio.StreamWriter) -> None:
        self.stage = stage
        self.writer = writer
        self.slot: Optional[int] = None
        self.row: Optional[int] = None
        self.src: Any = None
        self._downstream: Optional[ChainClient] = None
        self.last: Optional[torch.Tensor] = None  # last generated token, for 'G' frames

    async def open(self) -> None:
        if self.stage.engine is not None:
            self.row = self.stage.engine.acquire()
            if self.row is None:
                raise RuntimeError("no free row")
            return
        timeout = float(os.environ.get("BLOOMBEE_CHAIN_ADMISSION_TIMEOUT", "5"))
        slot = await asyncio.get_running_loop().run_in_executor(None, self.stage.pool.acquire, timeout)
        if slot is None:
            raise RuntimeError("no free executor replica")
        self.slot = slot
        self.src = self.stage.source(slot)

    async def close(self) -> None:
        if self.row is not None:
            self.stage.engine.release(self.row)
            self.row = None
        if self._downstream is not None:
            await self._downstream.close()
            self._downstream = None
        if self.slot is not None:
            self.stage.pool.release(self.slot)
            self.slot = None

    async def apply_sampling(self, params) -> None:
        """A 'P' frame: temperature / top-p / seed for this connection's own session."""
        temperature, top_p, seed = params
        if self.stage.next_addr is not None and not self.stage.want_head:
            # This stage has no head: the tokens are decided further down, so the
            # parameters belong to that stage's session (whose position, KV and step
            # count mirror this one).
            if self._downstream is None:
                host, _, port = self.stage.next_addr.rpartition(":")
                self._downstream = ChainClient(host or "127.0.0.1", int(port))
            await self._downstream.send_sampling(temperature, top_p, seed)
            return
        try:
            if self.stage.engine is not None:
                self.stage.engine.set_sampling(self.row, temperature, top_p, seed)
            elif self.slot is not None:
                await self._run(self.src.set_sampling, temperature, top_p, seed)
        except Exception as exc:
            # a stage without sampling keeps decoding greedily; the session must
            # survive, otherwise a client asking for a temperature would be dropped
            logger.warning("[CHAIN] sampling not applied (%s); this worker decodes greedily",
                           type(exc).__name__)

    def _reset_if_prompt(self, n: int) -> None:
        if n > 1:
            self.src.begin_session()

    async def _run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    async def _to_downstream(self, hidden: torch.Tensor) -> Tuple[str, torch.Tensor]:
        if self._downstream is None:  # one link per session: the next stage keeps its cache
            host, _, port = self.stage.next_addr.rpartition(":")
            self._downstream = ChainClient(host or "127.0.0.1", int(port))
        return await self._downstream.exchange("H", hidden)

    async def handle(self, kind: str, payload) -> Tuple[str, torch.Tensor]:
        t0 = time.perf_counter() if TRACE else 0.0
        head = self.stage.want_head

        if kind == "H":  # hidden states arrive: run this span's layers
            self._reset_if_prompt(payload.shape[1])
            out = await self._run(self.src.step_hidden, payload)
            if head:  # linear layout: this span ends the model
                tokens = await self._run(self.src.apply_head, out)
                _trace_frame("tail", t0, local=time.perf_counter() - t0, down=0.0, payload=payload)
                return "T", tokens
            if self.stage.next_addr is None:  # edge layout: transform stage, answer with hidden states
                _trace_frame("middle", t0, local=time.perf_counter() - t0, down=0.0, payload=payload)
                return "H", out
            resp = await self._to_downstream(out)
            _trace_frame(
                "middle", t0, local=time.perf_counter() - t0, down=time.perf_counter() - t0, payload=payload
            )
            return resp

        # 'T': token ids arrive
        if self.stage.engine is not None:
            if payload.shape[1] > 1:  # prompt: fill this row's KV, answer with the first token
                tok = await self.stage.engine.prefill(self.row, payload)
                _trace_frame("head+lm", t0, local=time.perf_counter() - t0, down=0.0, payload=payload)
                return "T", tok.reshape(1, 1)
            tok = await self.stage.engine.step(self.row, int(payload[0, -1]))
            return "T", torch.tensor([[tok]], dtype=torch.long)
        self._reset_if_prompt(payload.shape[1])
        if self.stage.next_addr is None:  # single stage: embed, layers and head in one span
            out = await self._run(self.src.step_tokens, payload, True)
            _trace_frame("head+lm", t0, local=time.perf_counter() - t0, down=0.0, payload=payload)
            return "T", out

        hidden = await self._run(self.src.step_tokens, payload, False)  # embed + layers only
        t_local = time.perf_counter()
        resp_kind, resp = await self._to_downstream(hidden)
        if not head:  # linear layout: the tail stage already decided the token
            _trace_frame("head", t0, local=t_local - t0, down=time.perf_counter() - t_local, payload=payload)
            return resp_kind, resp
        # edge layout: the middle stage answered with hidden states, head runs here
        tokens = await self._run(self.src.apply_head, resp)
        _trace_frame("edge", t0, local=t_local - t0, down=time.perf_counter() - t_local, payload=payload)
        return "T", tokens


async def serve_chain(port: int, stage: ChainStage, host: str = "0.0.0.0") -> asyncio.AbstractServer:
    async def handle(reader, writer):
        # One connection == one session: its own replica, downstream link and last
        # token, so several clients can drive the same stage concurrently.
        session = _StageSession(stage, writer)
        try:
            hello = _encode_hello(stage.sampling_enabled(),
                                  stage.engine.rows if stage.engine is not None else len(stage.pool),
                                  stage.max_len)
            writer.write(hello)
            await writer.drain()
            await session.open()
            while True:
                kind, payload = await _read_frame(reader)
                if kind == "P":  # parameters only, no answer
                    await session.apply_sampling(payload)
                    continue
                if kind == "G":  # generate k tokens without asking the client
                    if session.last is None:
                        raise RuntimeError("'G' frame without a previous token")
                    remaining, cur = int(payload), session.last
                    while remaining > 0:
                        out_kind, out = await session.handle("T", cur)
                        if out_kind != "T":
                            raise RuntimeError("generation must end in token ids")
                        take = min(remaining, out.shape[1])
                        await _write_frame(writer, "T", out[:, :take], drain=False)
                        remaining -= take
                        cur = out[:, take - 1:take]
                        session.last = cur
                    continue
                out_kind, out = await session.handle(kind, payload)
                if out_kind == "T":
                    session.last = out[:, -1:]
                await _write_frame(writer, out_kind, out)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        except Exception:  # one bad frame must not kill the listener
            logger.exception("[CHAIN] frame failed")
        finally:
            await session.close()
            writer.close()

    return await asyncio.start_server(handle, host, port, reuse_address=True)


async def _probe_downstream(stage: "ChainStage", attempts: int = 60, delay: float = 1.0) -> None:
    """Ask the next stage what it can do, so this stage can answer clients honestly.

    The greeting is written before a row is taken, so a probe costs the next stage
    nothing but a connection: it reads the header and disconnects.
    """
    host, _, port = stage.next_addr.rpartition(":")
    for _ in range(attempts):
        probe = ChainClient(host or "127.0.0.1", int(port))
        try:
            await probe.connect(timeout=2.0)
            stage.downstream_sampling = bool(probe.info[0])
            await probe.close()
            logger.info("[CHAIN] downstream %s: sampling=%s", stage.next_addr,
                        stage.downstream_sampling)
            return
        except Exception:
            await asyncio.sleep(delay)
    logger.warning("[CHAIN] downstream %s did not answer; assuming greedy", stage.next_addr)


def start_chain_thread(
    port: int,
    pool: Any,
    want_embed: bool,
    want_head: bool,
    next_addr: Optional[str] = None,
    host: str = "0.0.0.0",
    engine: Optional[RowEngine] = None,
) -> threading.Thread:
    """Serve the chain from a daemon thread with its own event loop."""
    stage = ChainStage(pool, want_embed, want_head, next_addr, engine)

    def _main() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        if stage.next_addr is not None:
            loop.run_until_complete(_probe_downstream(stage))
        server = loop.run_until_complete(serve_chain(port, stage, host))
        logger.info(
            "[CHAIN] listening on %s:%d embed=%s head=%s next=%s replicas=%d",
            host, port, want_embed, want_head, next_addr, len(pool),
        )
        try:
            loop.run_until_complete(server.serve_forever())
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass

    thread = threading.Thread(target=_main, name="decode-chain", daemon=True)
    thread.start()
    return thread


def chain_from_env(pool: Any, want_embed: bool, want_head: bool,
                   engine: Optional[RowEngine] = None) -> Optional[threading.Thread]:
    """Start the chain listener if BLOOMBEE_CHAIN_LISTEN is set (e.g. '0.0.0.0:32801')."""
    listen = os.environ.get("BLOOMBEE_CHAIN_LISTEN", "").strip()
    if not listen:
        return None
    host, _, port = listen.rpartition(":")
    next_addr = os.environ.get("BLOOMBEE_CHAIN_NEXT", "").strip() or None
    return start_chain_thread(int(port), pool, want_embed, want_head, next_addr, host or "0.0.0.0", engine)


# --------------------------------------------------------------------- client
class ChainSession:
    """Client side: send a prompt, then read tokens without touching the model."""

    def __init__(self, host: str, port: int) -> None:
        self._host, self._port = host, port
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self.sampling = False
        self.rows = 0
        self.max_len = 0

    async def set_sampling(self, temperature: float, top_p: float, seed: int = 0) -> None:
        """Ask this stage for temperature / top-p / seed on the session's own row."""
        if self._writer is None:
            await self.connect()
        self._writer.write(_encode_sampling(temperature, top_p, seed))
        await self._writer.drain()

    async def connect(self, timeout: float = 10.0) -> None:
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(self._host, self._port, limit=1 << 22), timeout
        )
        try:
            self._writer.get_extra_info("socket").setsockopt(6, 1, 1)
        except Exception:
            pass
        kind, *info = await _read_frame(self._reader)  # greeting: sampling, rows, max_len
        if kind != "S":
            raise RuntimeError(f"unexpected greeting {kind!r}")
        self.sampling, self.rows, self.max_len = info

    async def send(self, ids: torch.Tensor) -> torch.Tensor:
        if self._writer is None:
            await self.connect()
        self._writer.write(_encode_tokens(ids))
        await self._writer.drain()
        kind, out = await _read_frame(self._reader)
        if kind != "T":
            raise RuntimeError(f"chain head answered with {kind}")
        return out

    async def generate(self, k: int):
        """Ask the pipeline for k tokens; yields token ids as they arrive."""
        if self._writer is None:
            await self.connect()
        self._writer.write(_encode_count(k))
        await self._writer.drain()
        got = 0
        while got < k:
            kind, out = await _read_frame(self._reader)
            if kind != "T":
                raise RuntimeError(f"chain head answered with {kind}")
            for token_id in out.reshape(-1).tolist():
                got += 1
                yield token_id

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()

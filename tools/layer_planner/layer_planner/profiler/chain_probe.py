#!/usr/bin/env python3
"""Measure one fast-chain span using the hidden-state chain protocol.

This script runs *inside* a temporary worker container.  The worker serves a
middle layer range (no embed, no head), so a hidden-state frame (``H``) is a
valid input and the response is another ``H`` frame.  We warm up with a hidden
prompt of ``--prefill`` rows to reach the target context, then time single-token
decodes.  Standard library only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import time

MARK_BEGIN = "__LP_PROBE_JSON_BEGIN__"
MARK_END = "__LP_PROBE_JSON_END__"


def recv_exact(sock, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise EOFError("socket closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(sock):
    kind = recv_exact(sock, 1)
    if kind == b"S":
        flags, rows, max_len = struct.unpack("!III", recv_exact(sock, 12))
        return "S", (flags, rows, max_len)
    if kind == b"H":
        rows, dim = struct.unpack("!II", recv_exact(sock, 8))
        raw = recv_exact(sock, 4 * rows * dim)
        return "H", (rows, dim, raw)
    if kind == b"T":
        (count,) = struct.unpack("!I", recv_exact(sock, 4))
        raw = recv_exact(sock, 8 * count)
        return "T", (count, raw)
    raise RuntimeError(f"unexpected frame kind {kind!r}")


def write_hidden(sock, rows: int, dim: int) -> None:
    sock.sendall(b"H" + struct.pack("!II", rows, dim) + b"\0" * (4 * rows * dim))


def write_tokens(sock, count: int = 1) -> None:
    # Count is network byte order; the token payload is native/little-endian
    # int64, matching torch's _encode_tokens.
    sock.sendall(b"T" + struct.pack("!I", count) + struct.pack("<q", 1) * count)


def exchange(sock, rows: int, dim: int, *, step_kind: str):
    if step_kind == "T":
        write_tokens(sock, max(1, rows))
    else:
        write_hidden(sock, rows, dim)
    return read_frame(sock)


def emit(payload) -> None:
    print(MARK_BEGIN, flush=True)
    print(json.dumps(payload), flush=True)
    print(MARK_END, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--prefill", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument(
        "--step-kind",
        choices=["H", "T"],
        default="H",
        help="input for decode steps; H probes a hidden-state span, T exercises embed",
    )
    args = ap.parse_args()
    try:
        import socket

        sock = socket.create_connection((args.host, args.port), timeout=30.0)
        sock.settimeout(120.0)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        greeting = read_frame(sock)
        if greeting[0] != "S":
            raise RuntimeError(f"unexpected greeting {greeting[0]!r}")
        prefill_seconds = None
        if args.prefill > 0:
            start = time.perf_counter()
            kind, info = exchange(sock, args.prefill, args.hidden, step_kind="H")
            prefill_seconds = time.perf_counter() - start
            if kind not in {"H", "T"}:
                raise RuntimeError(f"prefill answered with {kind!r}")
        for _ in range(args.warmup):
            kind, _ = exchange(sock, 1, args.hidden, step_kind=args.step_kind)
            if kind not in {"H", "T"}:
                raise RuntimeError(f"decode answered with {kind!r}")
        times = []
        for _ in range(args.steps):
            start = time.perf_counter()
            kind, _ = exchange(sock, 1, args.hidden, step_kind=args.step_kind)
            elapsed = time.perf_counter() - start
            if kind not in {"H", "T"}:
                raise RuntimeError(f"decode answered with {kind!r}")
            times.append(elapsed * 1000.0)
        sock.close()
        emit(
            {
                "ok": True,
                "times_ms": times,
                "median_ms": float(statistics.median(times)),
                "prefill_rows": args.prefill,
                "prefill_seconds": prefill_seconds,
                "greeting": list(greeting[1]),
            }
        )
        return 0
    except Exception as exc:
        emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

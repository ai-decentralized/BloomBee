#!/usr/bin/env python3
"""Self-contained node probe, safe to copy to a worker host.

Subcommands:
  hardware   - nvidia-smi inventory (GPU name, VRAM)
  gpu-bench  - optional torch microbenchmark (run inside a CUDA container)
  net-server - temporary TCP echo server for pairwise measurements
  net-client - measure RTT and bandwidth to a list of targets

Only the stdlib is required except for ``gpu-bench``, which intentionally
imports torch so it can be executed inside the BloomBee image.
"""

from __future__ import annotations

import argparse
import json
import socket
import socketserver
import struct
import subprocess
import sys
import time
from statistics import median

MARK_BEGIN = "__LP_PROBE_JSON_BEGIN__"
MARK_END = "__LP_PROBE_JSON_END__"


def emit(payload: dict) -> None:
    print(MARK_BEGIN, flush=True)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    print(MARK_END, flush=True)


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise EOFError("connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def hardware() -> int:
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=30,
        )
    except Exception as exc:
        emit({"ok": False, "error": f"nvidia-smi failed: {type(exc).__name__}: {exc}"})
        return 1
    gpus = []
    driver = None
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        name, memory_mb, driver_version = parts[0], parts[1], parts[2]
        try:
            vram = int(float(memory_mb))
        except ValueError:
            continue
        gpus.append({"name": name, "vram_mb": vram})
        driver = driver_version or driver
    if not gpus:
        emit({"ok": False, "error": "nvidia-smi returned no GPUs"})
        return 1
    emit({"ok": True, "gpus": gpus, "driver": driver})
    return 0


def gpu_bench() -> int:
    try:
        import torch
    except Exception as exc:
        emit({"ok": False, "error": f"torch unavailable: {type(exc).__name__}: {exc}"})
        return 1
    if not torch.cuda.is_available():
        emit({"ok": False, "error": "CUDA is not available"})
        return 1
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    try:
        # Memory copy: read + write of a stable buffer.
        n = (64 * 1024 * 1024) // 4
        x = torch.randn(n, dtype=torch.float32, device=device)
        y = torch.empty_like(x)
        for _ in range(5):
            y.copy_(x)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        iterations = 20
        start.record()
        for _ in range(iterations):
            y.copy_(x)
        end.record()
        torch.cuda.synchronize()
        copy_seconds = start.elapsed_time(end) / 1000.0
        bandwidth_gbps = (
            2.0 * n * 4 * iterations / copy_seconds / 1e9 if copy_seconds > 0 else 0.0
        )
        del x, y

        # Dense fp16 matmul. Fall back to 2048 if the card cannot fit 4096.
        size = 4096
        try:
            a = torch.randn((size, size), dtype=torch.float16, device=device)
            b = torch.randn((size, size), dtype=torch.float16, device=device)
            c = a @ b
            del c
        except RuntimeError:
            torch.cuda.empty_cache()
            size = 2048
            a = torch.randn((size, size), dtype=torch.float16, device=device)
            b = torch.randn((size, size), dtype=torch.float16, device=device)
            c = a @ b
            del c
        for _ in range(2):
            a @ b
        torch.cuda.synchronize()
        iterations = 10
        start.record()
        for _ in range(iterations):
            a @ b
        end.record()
        torch.cuda.synchronize()
        mm_seconds = start.elapsed_time(end) / 1000.0
        fp16_tflops = (
            (2.0 * size ** 3 * iterations) / mm_seconds / 1e12 if mm_seconds > 0 else 0.0
        )
        emit(
            {
                "ok": True,
                "device": name,
                "torch": torch.__version__,
                "bandwidth_gbps": bandwidth_gbps,
                "fp16_tflops": fp16_tflops,
                "matmul_size": size,
                "copy_mb": 64,
            }
        )
        return 0
    except Exception as exc:
        emit({"ok": False, "error": f"gpu benchmark failed: {type(exc).__name__}: {exc}"})
        return 1


class _EchoHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        self.request.settimeout(600)
        try:
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        try:
            while True:
                header = recv_exact(self.request, 4)
                (size,) = struct.unpack("!I", header)
                payload = recv_exact(self.request, size)
                self.request.sendall(struct.pack("!I", size) + payload)
        except (EOFError, ConnectionError, OSError):
            return


class _ThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def net_server(host: str, port: int) -> int:
    server = _ThreadingTCPServer((host, port), _EchoHandler)
    emit({"ok": True, "event": "listening", "host": host, "port": port})
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def measure_target(host: str, port: int, *, rounds: int = 20, bandwidth_rounds: int = 3) -> dict:
    result: dict = {"target": f"{host}:{port}"}
    sock: socket.socket | None = None
    try:
        sock = socket.create_connection((host, port), timeout=5.0)
        sock.settimeout(10.0)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        # Small echo round trips.
        latencies = []
        payload = b"L" * 16
        for _ in range(rounds):
            start = time.perf_counter()
            sock.sendall(struct.pack("!I", len(payload)) + payload)
            (size,) = struct.unpack("!I", recv_exact(sock, 4))
            recv_exact(sock, size)
            latencies.append((time.perf_counter() - start) * 1000.0)
        result["rtt_ms"] = float(median(latencies))
        result["latency_rounds"] = rounds

        # Echo a larger payload; both directions carry the payload.  The
        # measured per-direction rate is bytes * 8 / elapsed on a full-duplex
        # GbE link.
        rates = []
        payload = b"B" * (1024 * 1024)
        frame = struct.pack("!I", len(payload)) + payload
        for _ in range(bandwidth_rounds):
            start = time.perf_counter()
            sock.sendall(frame)
            (size,) = struct.unpack("!I", recv_exact(sock, 4))
            recv_exact(sock, size)
            elapsed = time.perf_counter() - start
            if elapsed > 0:
                rates.append(len(payload) * 8.0 / elapsed)
        result["bandwidth_bps"] = float(median(rates)) if rates else 0.0
        result["ok"] = True
    except Exception as exc:
        result["ok"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
    return result


def net_client(targets: list[str]) -> int:
    results = []
    for target in targets:
        host, sep, port_text = target.rpartition(":")
        if not sep:
            results.append({"target": target, "ok": False, "error": "target must be host:port"})
            continue
        try:
            port = int(port_text)
        except ValueError:
            results.append({"target": target, "ok": False, "error": "invalid port"})
            continue
        results.append(measure_target(host, port))
    emit({"ok": True, "results": results})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hardware")
    sub.add_parser("gpu-bench")
    server = sub.add_parser("net-server")
    server.add_argument("--host", default="0.0.0.0")
    server.add_argument("--port", type=int, default=32900)
    client = sub.add_parser("net-client")
    client.add_argument("--targets", nargs="+", required=True)
    args = parser.parse_args()
    if args.command == "hardware":
        return hardware()
    if args.command == "gpu-bench":
        return gpu_bench()
    if args.command == "net-server":
        return net_server(args.host, args.port)
    if args.command == "net-client":
        return net_client(args.targets)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

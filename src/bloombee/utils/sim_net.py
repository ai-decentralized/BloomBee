"""Per-node network emulation for LoRA training benchmarks (workers and client).

BLOOMBEE_SIM_NET=<topology.json> turns it on; BLOOMBEE_SIM_NODE=<name> says which node this
process is (default "client"). The file:

    {"nodes": {"client": {"site": "home", "up_mbit": 100, "down_mbit": 500},
               "w0": {"site": "dc-a", "up_mbit": 1000, "down_mbit": 1000}},
     "latency_ms": {"home|dc-a": 40}, "same_site_latency_ms": 0.2, "default_latency_ms": 50,
     "peers": {"<base58 peer id>": "w0"}}

The sender pays: a message waits behind this node's earlier messages on its uplink, is
serialised at min(sender uplink, receiver downlink), then takes the one-way site latency.
Peers missing from "peers" are the client. Downlink contention between different senders is
not modelled. The file is re-read when it changes, so a benchmark can add peer ids after
its workers start. BLOOMBEE_SIM_NET_STATS=<path> appends "src dst bytes" per message.
Unset (the default) adds no delay.
"""

import asyncio
import json
import os
import threading
import time

_lock = threading.Lock()
_cache = {"mtime": None, "config": None}
_busy_until = 0.0


def enabled():
    return bool(os.getenv("BLOOMBEE_SIM_NET"))


def node_name():
    return os.getenv("BLOOMBEE_SIM_NODE", "client")


def load_config():
    path = os.getenv("BLOOMBEE_SIM_NET")
    mtime = os.stat(path).st_mtime_ns
    if mtime != _cache["mtime"]:
        with open(path) as f:
            _cache["config"], _cache["mtime"] = json.load(f), mtime
    return _cache["config"]


def link(config, src, dst):
    """(one-way latency in seconds, bytes per second) between two named nodes."""
    a, b = config["nodes"][src], config["nodes"][dst]
    sites = (a.get("site", src), b.get("site", dst))
    if sites[0] == sites[1]:
        latency = config.get("same_site_latency_ms", 0.0)
    else:
        table = config.get("latency_ms", {})
        latency = table.get("|".join(sites), table.get("|".join(sites[::-1]), config.get("default_latency_ms", 0.0)))
    mbit = min(a.get("up_mbit", float("inf")), b.get("down_mbit", float("inf")))
    return latency / 1000.0, mbit * 1e6 / 8.0


def delay(nbytes, dst, *, src=None, now=None, config=None):
    """Seconds until `nbytes` sent now by `src` has arrived at node `dst`."""
    global _busy_until
    config = config or load_config()
    latency, bytes_per_s = link(config, src or node_name(), dst)
    with _lock:
        now = time.monotonic() if now is None else now
        start = max(now, _busy_until)
        _busy_until = start + nbytes / bytes_per_s
        return _busy_until - now + latency


def reset():
    global _busy_until
    with _lock:
        _busy_until = 0.0
        _cache.update(mtime=None, config=None)


async def send(peer, nbytes):
    """Wait as long as sending `nbytes` to the peer with base58 id `peer` would take."""
    if not enabled():
        return
    config = load_config()
    dst = config.get("peers", {}).get(str(peer), "client")
    stats = os.getenv("BLOOMBEE_SIM_NET_STATS")
    if stats:
        with open(stats, "a") as f:
            f.write(f"{node_name()} {dst} {int(nbytes)}\n")
    seconds = delay(nbytes, dst, config=config)
    if seconds > 0:
        await asyncio.sleep(seconds)

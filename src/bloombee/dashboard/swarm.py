"""Read-only view of a BloomBee swarm, built from what servers publish to the DHT.

Every server periodically stores two kinds of records (see ``ModuleAnnouncerThread``):

* ``_petals.models[<dht_prefix>] = ModelInfo`` -- the registry of models in the swarm;
* ``<dht_prefix>.<block_index>[<peer_id>] = ServerInfo`` -- who serves which block.

``SwarmMonitor`` polls those records in a background thread and keeps the latest
snapshot as plain JSON-ready dicts, so HTTP handlers never block on the DHT.
"""

from __future__ import annotations

import asyncio
import threading
import time
from functools import partial
from typing import Any, Dict, List, Optional, Sequence

from bloombee.data_structures import UID_DELIMITER, ModelInfo, ServerState
from bloombee.utils.dht import get_remote_module_infos
from bloombee.utils.hivemind_compat import DHT, get_logger

logger = get_logger(__name__)

MODELS_REGISTRY_KEY = "_petals.models"


async def _list_connected_peers(dht: DHT, node) -> Dict[str, List[str]]:
    """Runs inside the DHT process: peer id -> multiaddrs of peers we are connected to."""
    result = {}
    for info in await node.p2p.list_peers():
        result[info.peer_id.to_base58()] = [str(addr) for addr in info.addrs]
    return result


async def _ping_peers(dht: DHT, node, peer_ids: Sequence[str]) -> Dict[str, Optional[float]]:
    """Runs inside the DHT process: peer id -> round-trip time in seconds, or None if it did not answer.

    DHT records outlive the servers that wrote them (until they expire), so a stopped node still
    looks "online" for a while; a direct ping tells whether it is actually alive.
    """
    from hivemind.p2p import PeerID

    async def ping(peer_id: str):
        started = time.perf_counter()
        response = await node.protocol.call_ping(PeerID.from_base58(peer_id))
        return peer_id, (time.perf_counter() - started) if response is not None else None

    results = await asyncio.gather(*(ping(peer_id) for peer_id in peer_ids), return_exceptions=True)
    return {item[0]: item[1] for item in results if isinstance(item, tuple)}


def _short(peer_id: str) -> str:
    return "…" + peer_id[-6:]


def _maddr_host(maddrs: Sequence[str]) -> Optional[str]:
    """Pick a human-friendly ``ip:port`` out of a list of multiaddrs."""
    for maddr in maddrs:
        parts = maddr.strip("/").split("/")
        if len(parts) >= 4 and parts[0] in ("ip4", "ip6", "dns", "dns4", "dns6") and parts[2] == "tcp":
            return f"{parts[1]}:{parts[3]}"
    return None


class SwarmMonitor:
    def __init__(
        self,
        dht: DHT,
        *,
        refresh_period: float = 5.0,
        extra_models: Optional[Dict[str, ModelInfo]] = None,
    ):
        self.dht = dht
        self.refresh_period = refresh_period
        # Models that must be shown even if no server has registered them yet
        # (e.g. private "_"-prefixed swarms are never written to the registry).
        self.extra_models = dict(extra_models or {})
        self._lock = threading.Lock()
        self._snapshot: Dict[str, Any] = {"updated_at": None, "models": [], "peers": [], "error": None}
        self._stop = threading.Event()
        self._wakeup = threading.Event()
        self._thread = threading.Thread(target=self._run, name="SwarmMonitor", daemon=True)

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> "SwarmMonitor":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._wakeup.set()

    def refresh_now(self) -> None:
        self._wakeup.set()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._snapshot

    def model_registry(self) -> Dict[str, Dict[str, Any]]:
        """dht_prefix -> model dict from the latest snapshot."""
        return {model["dht_prefix"]: model for model in self.snapshot()["models"]}

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.perf_counter()
            try:
                snapshot = self.collect()
            except Exception as exc:  # keep serving the previous snapshot
                logger.warning(f"Swarm refresh failed: {exc!r}")
                with self._lock:
                    self._snapshot = {**self._snapshot, "error": f"{type(exc).__name__}: {exc}"}
            else:
                with self._lock:
                    self._snapshot = snapshot
            delay = max(0.0, self.refresh_period - (time.perf_counter() - started))
            self._wakeup.wait(delay)
            self._wakeup.clear()

    # ------------------------------------------------------------------ collection

    def _fetch_models(self) -> Dict[str, ModelInfo]:
        models: Dict[str, ModelInfo] = dict(self.extra_models)
        record = self.dht.get(MODELS_REGISTRY_KEY, latest=True)
        if record is not None and isinstance(record.value, dict):
            for dht_prefix, item in record.value.items():
                try:
                    models[dht_prefix] = ModelInfo.from_dict(item.value)
                except Exception as exc:
                    logger.debug(f"Skipping malformed model record {dht_prefix}: {exc!r}")
        return models

    def collect(self) -> Dict[str, Any]:
        models = self._fetch_models()
        now = time.time()

        try:
            connected = self.dht.run_coroutine(_list_connected_peers)
        except Exception as exc:
            logger.debug(f"Could not list connected peers: {exc!r}")
            connected = {}

        peers: Dict[str, Dict[str, Any]] = {}
        model_rows = []
        for dht_prefix, model_info in sorted(models.items()):
            uids = [f"{dht_prefix}{UID_DELIMITER}{i}" for i in range(model_info.num_blocks)]
            module_infos = get_remote_module_infos(self.dht, uids, latest=True)

            blocks = []
            for index, module_info in enumerate(module_infos):
                online, joining = [], []
                for peer_id, server_info in module_info.servers.items():
                    peer_key = peer_id.to_base58()
                    if server_info.state == ServerState.ONLINE:
                        online.append(peer_key)
                    elif server_info.state == ServerState.JOINING:
                        joining.append(peer_key)
                    peer = peers.get(peer_key)
                    if peer is None:
                        peer = peers[peer_key] = self._peer_row(peer_key, server_info, connected)
                    peer["models"].setdefault(dht_prefix, []).append(index)
                blocks.append({"index": index, "online": online, "joining": joining})

            covered = sum(1 for block in blocks if block["online"])
            model_rows.append(
                {
                    "dht_prefix": dht_prefix,
                    "name": _model_name(dht_prefix, model_info),
                    "repository": model_info.repository,
                    "num_blocks": model_info.num_blocks,
                    "covered_blocks": covered,
                    "healthy": covered == model_info.num_blocks,
                    "blocks": blocks,
                    "num_servers": len({p for block in blocks for p in block["online"] + block["joining"]}),
                }
            )

        try:
            rtts = self.dht.run_coroutine(partial(_ping_peers, peer_ids=list(peers))) if peers else {}
        except Exception as exc:
            logger.debug(f"Could not ping peers: {exc!r}")
            rtts = {}
        for peer_key, peer in peers.items():
            if peer_key in rtts:
                rtt = rtts[peer_key]
                peer["reachable"] = rtt is not None
                peer["rtt_ms"] = None if rtt is None else round(rtt * 1000, 1)
            if peer["reachable"] is False and peer["state"] == "online":
                peer["state"] = "unreachable"  # announced as online, but does not answer
        for peer in peers.values():
            peer["spans"] = {prefix: _to_spans(indices) for prefix, indices in peer["models"].items()}
            del peer["models"]
        dead = {key for key, peer in peers.items() if peer["state"] == "unreachable"}
        for model in model_rows:
            for block in model["blocks"]:
                block["unreachable"] = [p for p in block["online"] if p in dead]
                block["online"] = [p for p in block["online"] if p not in dead]
            model["covered_blocks"] = sum(1 for block in model["blocks"] if block["online"])
            model["healthy"] = model["covered_blocks"] == model["num_blocks"]

        return {
            "updated_at": now,
            "error": None,
            "dashboard_peer_id": self.dht.peer_id.to_base58(),
            "models": model_rows,
            "peers": sorted(peers.values(), key=lambda p: (p["public_name"] or "", p["peer_id"])),
        }

    @staticmethod
    def _peer_row(peer_key: str, server_info, connected: Dict[str, List[str]]) -> Dict[str, Any]:
        maddrs = connected.get(peer_key, [])
        pings = server_info.next_pings or {}
        return {
            "peer_id": peer_key,
            "short_id": _short(peer_key),
            "public_name": server_info.public_name,
            "state": server_info.state.name.lower(),
            "address": _maddr_host(maddrs),
            "maddrs": maddrs,
            "version": server_info.version,
            "throughput": _round(server_info.throughput),
            "inference_rps": _round(server_info.inference_rps),
            "forward_rps": _round(server_info.forward_rps),
            "network_rps": _round(server_info.network_rps),
            "torch_dtype": server_info.torch_dtype,
            "quant_type": server_info.quant_type,
            "using_relay": server_info.using_relay,
            "cache_tokens_left": server_info.cache_tokens_left,
            "adapters": list(server_info.adapters or ()),
            "next_pings_ms": {_short(k): round(v * 1000, 1) for k, v in pings.items()},
            "reachable": None,
            "rtt_ms": None,
            "models": {},
        }


def _model_name(dht_prefix: str, model_info: ModelInfo) -> str:
    repo = model_info.repository or ""
    prefix = "https://huggingface.co/"
    if repo.startswith(prefix):
        return repo[len(prefix) :]
    return dht_prefix


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 2)


def _to_spans(indices: List[int]) -> List[List[int]]:
    """[0, 1, 2, 5, 6] -> [[0, 3], [5, 7]] (half-open ranges)."""
    spans: List[List[int]] = []
    for index in sorted(indices):
        if spans and spans[-1][1] == index:
            spans[-1][1] = index + 1
        else:
            spans.append([index, index + 1])
    return spans

"""Input schema of the fast-chain layer planner.

The profile collector is expected to produce the ``model``, ``gpu_profiles``,
``cluster`` and ``network`` sections.  ``workload`` and ``policy`` are user /
request policy, normally supplied by the CLI (or by a case file for
simulations).  Everything here is stdlib-only so the planner also runs on a
laptop or a bootstrap host.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

MIB = 1024 * 1024
GIB = 1024 ** 3


class ConfigError(ValueError):
    """Malformed or inconsistent planner input."""


@dataclass(frozen=True)
class LayerSpec:
    index: int
    kind: str
    weight_bytes: int
    kv_bytes_per_token: int

    def validate(self) -> None:
        if self.index < 0:
            raise ConfigError("layer index must be >= 0")
        if not self.kind:
            raise ConfigError(f"layer {self.index}: kind must not be empty")
        if self.weight_bytes < 0:
            raise ConfigError(f"layer {self.index}: weight_bytes must be >= 0")
        if self.kv_bytes_per_token < 0:
            raise ConfigError(f"layer {self.index}: kv_bytes_per_token must be >= 0")

    @classmethod
    def from_dict(cls, index: int, data: Mapping[str, Any]) -> "LayerSpec":
        try:
            layer = cls(
                index=index,
                kind=str(data["kind"]),
                weight_bytes=int(data["weight_bytes"]),
                kv_bytes_per_token=int(data["kv_bytes_per_token"]),
            )
        except KeyError as exc:
            raise ConfigError(f"layers[{index}] is missing {exc.args[0]!r}") from None
        layer.validate()
        return layer


@dataclass(frozen=True)
class ModelSpec:
    name: str
    dtype: str
    hidden_size: int
    activation_bytes_per_token: int
    layers: tuple[LayerSpec, ...]
    embed_weight_bytes: int
    head_weight_bytes: int
    tied_embeddings: bool

    @property
    def layer_count(self) -> int:
        return len(self.layers)

    @property
    def layer_kinds(self) -> tuple[str, ...]:
        return tuple(sorted({layer.kind for layer in self.layers}))

    def validate(self) -> None:
        if not self.name:
            raise ConfigError("model.name must not be empty")
        if self.hidden_size <= 0:
            raise ConfigError("model.hidden_size must be positive")
        if self.activation_bytes_per_token <= 0:
            raise ConfigError("model.activation_bytes_per_token must be positive")
        if not self.layers:
            raise ConfigError("model.layers must not be empty")
        if tuple(layer.index for layer in self.layers) != tuple(range(len(self.layers))):
            raise ConfigError("model.layers must be indexed 0..L-1 in order")
        for layer in self.layers:
            layer.validate()
        if self.embed_weight_bytes < 0 or self.head_weight_bytes < 0:
            raise ConfigError("embed/head weight sizes must be >= 0")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelSpec":
        try:
            hidden_size = int(data["hidden_size"])
            layers = tuple(
                LayerSpec.from_dict(index, layer)
                for index, layer in enumerate(data["layers"])
            )
            model = cls(
                name=str(data.get("name", "model")),
                dtype=str(data.get("dtype", "float16")),
                hidden_size=hidden_size,
                # The current decode_chain casts hidden states to float32 before
                # sending them.  The collector should copy this value into the
                # profile; the default is therefore hidden_size * 4, not * 2.
                activation_bytes_per_token=int(
                    data.get("activation_bytes_per_token", hidden_size * 4)
                ),
                layers=layers,
                embed_weight_bytes=int(data.get("embed_weight_bytes", 0)),
                head_weight_bytes=int(data.get("head_weight_bytes", 0)),
                tied_embeddings=bool(data.get("tied_embeddings", False)),
            )
        except KeyError as exc:
            raise ConfigError(f"model is missing {exc.args[0]!r}") from None
        model.validate()
        return model


@dataclass(frozen=True)
class GPUProfile:
    name: str
    layer_ms: Mapping[str, float]
    embed_ms: float
    head_ms: float
    source: str = "unknown"
    context_length: int | None = None
    stage_overhead_ms: float = 0.0

    def validate(self, kinds: tuple[str, ...]) -> None:
        if self.context_length is not None and self.context_length <= 0:
            raise ConfigError(
                f"gpu profile {self.name!r}: context_length must be positive or null"
            )
        if self.stage_overhead_ms < 0:
            raise ConfigError(
                f"gpu profile {self.name!r}: stage_overhead_ms must be >= 0"
            )
        for kind in kinds:
            if kind not in self.layer_ms:
                raise ConfigError(
                    f"gpu profile {self.name!r} has no layer_ms entry for kind {kind!r}"
                )
        for kind, value in self.layer_ms.items():
            if value < 0:
                raise ConfigError(
                    f"gpu profile {self.name!r}: layer_ms[{kind!r}] must be >= 0"
                )
        if self.embed_ms < 0 or self.head_ms < 0:
            raise ConfigError(f"gpu profile {self.name!r}: embed/head time must be >= 0")

    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> "GPUProfile":
        try:
            layer_raw = data["layer_ms"]
            profile = cls(
                name=name,
                layer_ms={str(kind): float(value) for kind, value in layer_raw.items()},
                embed_ms=float(data.get("embed_ms", 0.0)),
                head_ms=float(data.get("head_ms", 0.0)),
                source=str(data.get("source", "unknown")),
                context_length=(
                    None
                    if data.get("context_length") is None
                    else int(data["context_length"])
                ),
                stage_overhead_ms=float(data.get("stage_overhead_ms", 0.0)),
            )
        except KeyError as exc:
            raise ConfigError(f"gpu_profiles[{name!r}] is missing {exc.args[0]!r}") from None
        return profile

    def time_for_layer(self, layer: LayerSpec) -> float:
        return self.layer_ms[layer.kind]

    def signature(self) -> tuple[Any, ...]:
        return (
            tuple(sorted(self.layer_ms.items())),
            self.embed_ms,
            self.head_ms,
            self.source,
            self.context_length,
            self.stage_overhead_ms,
        )


@dataclass(frozen=True)
class NodeSpec:
    id: str
    ip: str
    vram_mb: int
    gpu_profile: str
    reserve_mb: int
    workspace_mb: int
    chain_port: int
    dht_port: int
    identity_path: str | None = None

    @property
    def usable_vram_bytes(self) -> int:
        return self.vram_mb * MIB - self.reserve_mb * MIB

    @property
    def workspace_bytes(self) -> int:
        return self.workspace_mb * MIB

    def validate(self) -> None:
        if not self.id or not self.ip:
            raise ConfigError("node id and ip must not be empty")
        if self.vram_mb <= 0:
            raise ConfigError(f"node {self.id}: vram_mb must be positive")
        if self.usable_vram_bytes <= 0:
            raise ConfigError(f"node {self.id}: reserve_mb leaves no usable VRAM")
        if self.reserve_mb < 0 or self.workspace_mb < 0:
            raise ConfigError(f"node {self.id}: reserve/workspace must be >= 0")
        if self.chain_port <= 0 or self.chain_port > 65535:
            raise ConfigError(f"node {self.id}: invalid chain_port")
        if self.dht_port <= 0 or self.dht_port > 65535:
            raise ConfigError(f"node {self.id}: invalid dht_port")

    def signature(self) -> tuple[Any, ...]:
        return (
            self.vram_mb,
            self.reserve_mb,
            self.workspace_mb,
            self.gpu_profile,
            self.chain_port,
            self.dht_port,
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        default_chain_port: int,
        default_dht_port: int,
    ) -> "NodeSpec":
        try:
            ip = str(data["ip"])
            node = cls(
                id=str(data.get("id", ip)),
                ip=ip,
                vram_mb=int(data["vram_mb"]),
                gpu_profile=str(data["gpu_profile"]),
                reserve_mb=int(data.get("reserve_mb", 0)),
                workspace_mb=int(data.get("workspace_mb", 0)),
                chain_port=int(data.get("chain_port", default_chain_port)),
                dht_port=int(data.get("dht_port", default_dht_port)),
                identity_path=(
                    None
                    if data.get("identity_path") is None
                    else str(data["identity_path"])
                ),
            )
        except KeyError as exc:
            raise ConfigError(f"node is missing {exc.args[0]!r}") from None
        node.validate()
        return node


@dataclass(frozen=True)
class NetworkSpec:
    default_rtt_ms: float = 0.5
    default_bandwidth_bps: float = 1_000_000_000.0
    rtt_ms: Mapping[str, float] = field(default_factory=dict)
    bandwidth_bps: Mapping[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        if self.default_rtt_ms < 0:
            raise ConfigError("network.default_rtt_ms must be >= 0")
        if self.default_bandwidth_bps <= 0:
            raise ConfigError("network.default_bandwidth_bps must be > 0")
        for name, value in self.rtt_ms.items():
            if value < 0:
                raise ConfigError(f"network.rtt_ms[{name!r}] must be >= 0")
        for name, value in self.bandwidth_bps.items():
            if value <= 0:
                raise ConfigError(f"network.bandwidth_bps[{name!r}] must be > 0")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "NetworkSpec":
        data = dict(data or {})
        return cls(
            default_rtt_ms=float(data.get("default_rtt_ms", 0.5)),
            default_bandwidth_bps=float(data.get("default_bandwidth_bps", 1_000_000_000.0)),
            rtt_ms={str(k): float(v) for k, v in dict(data.get("rtt_ms", {})).items()},
            bandwidth_bps={
                str(k): float(v) for k, v in dict(data.get("bandwidth_bps", {})).items()
            },
        )

    @staticmethod
    def _key(a: str, b: str) -> str:
        return f"{a}->{b}"

    def rtt(self, a: str, b: str) -> tuple[float, bool]:
        direct = self.rtt_ms.get(self._key(a, b))
        if direct is not None:
            return direct, True
        reverse = self.rtt_ms.get(self._key(b, a))
        if reverse is not None:
            return reverse, True
        return self.default_rtt_ms, False

    def bandwidth(self, a: str, b: str) -> tuple[float, bool]:
        direct = self.bandwidth_bps.get(self._key(a, b))
        if direct is not None:
            return direct, True
        reverse = self.bandwidth_bps.get(self._key(b, a))
        if reverse is not None:
            return reverse, True
        return self.default_bandwidth_bps, False

    def hop(
        self,
        a: str,
        b: str,
        *,
        forward_bytes: int,
        backward_bytes: int,
    ) -> tuple[float, float, bool]:
        """Return (hop_ms, aggregate_network_capacity_tokens_per_s, measured)."""

        rtt_ms, rtt_known = self.rtt(a, b)
        fwd_bps, fwd_known = self.bandwidth(a, b)
        bwd_bps, bwd_known = self.bandwidth(b, a)
        transfer_ms = 1000.0 * (
            forward_bytes * 8.0 / fwd_bps + backward_bytes * 8.0 / bwd_bps
        )
        capacity = min(
            fwd_bps / (forward_bytes * 8.0) if forward_bytes else float("inf"),
            bwd_bps / (backward_bytes * 8.0) if backward_bytes else float("inf"),
        )
        return rtt_ms + transfer_ms, capacity, bool(rtt_known and fwd_known and bwd_known)

    def signature(self) -> tuple[Any, ...]:
        return (
            self.default_rtt_ms,
            self.default_bandwidth_bps,
            tuple(sorted(self.rtt_ms.items())),
            tuple(sorted(self.bandwidth_bps.items())),
        )


@dataclass(frozen=True)
class Workload:
    context_length: int = 2048
    sessions: int = 1

    def validate(self) -> None:
        if self.context_length <= 0:
            raise ConfigError("workload.context_length must be positive")
        if self.sessions <= 0:
            raise ConfigError("workload.sessions must be positive")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "Workload":
        data = dict(data or {})
        workload = cls(
            context_length=int(data.get("context_length", 2048)),
            sessions=int(data.get("sessions", 1)),
        )
        workload.validate()
        return workload


@dataclass(frozen=True)
class Policy:
    objective: str = "latency"
    require_one_fault: bool = False
    min_gpu_utilization: float = 0.0
    recovery_min_throughput_ratio: float = 0.0

    def validate(self) -> None:
        if self.objective not in {"latency", "throughput"}:
            raise ConfigError("policy.objective must be 'latency' or 'throughput'")
        if not 0.0 <= self.min_gpu_utilization <= 1.0:
            raise ConfigError("policy.min_gpu_utilization must be in [0, 1]")
        if self.recovery_min_throughput_ratio < 0:
            raise ConfigError("policy.recovery_min_throughput_ratio must be >= 0")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "Policy":
        data = dict(data or {})
        policy = cls(
            objective=str(data.get("objective", "latency")),
            require_one_fault=bool(data.get("require_one_fault", False)),
            min_gpu_utilization=float(data.get("min_gpu_utilization", 0.0)),
            recovery_min_throughput_ratio=float(
                data.get("recovery_min_throughput_ratio", 0.0)
            ),
        )
        policy.validate()
        return policy


@dataclass(frozen=True)
class RuntimeOptions:
    min_replicas: int = 2
    main_order_evaluations: int = 80
    recovery_order_evaluations: int = 30
    exhaustive_order_limit: int = 5
    random_seed: int = 0

    def validate(self) -> None:
        if self.min_replicas < 1:
            raise ConfigError("runtime.min_replicas must be >= 1")
        if self.main_order_evaluations < 1 or self.recovery_order_evaluations < 1:
            raise ConfigError("order evaluation budgets must be >= 1")
        if self.exhaustive_order_limit < 1:
            raise ConfigError("runtime.exhaustive_order_limit must be >= 1")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "RuntimeOptions":
        data = dict(data or {})
        runtime = cls(
            min_replicas=int(data.get("min_replicas", 2)),
            main_order_evaluations=int(data.get("main_order_evaluations", 80)),
            recovery_order_evaluations=int(data.get("recovery_order_evaluations", 30)),
            exhaustive_order_limit=int(data.get("exhaustive_order_limit", 5)),
            random_seed=int(data.get("random_seed", 0)),
        )
        runtime.validate()
        return runtime


@dataclass(frozen=True)
class ClusterSpec:
    nodes: tuple[NodeSpec, ...]
    bootstrap: str | None
    dht_prefix: str
    chain_port: int
    dht_port: int

    def validate(self) -> None:
        ids = [node.id for node in self.nodes]
        if len(set(ids)) != len(ids):
            raise ConfigError("node ids must be unique")
        if not self.nodes:
            raise ConfigError("cluster.nodes must not be empty")
        if self.chain_port <= 0 or self.chain_port > 65535:
            raise ConfigError("cluster.chain_port is invalid")
        if self.dht_port <= 0 or self.dht_port > 65535:
            raise ConfigError("cluster.dht_port is invalid")
        if not self.dht_prefix:
            raise ConfigError("cluster.dht_prefix must not be empty")

    def node_by_id(self) -> dict[str, NodeSpec]:
        return {node.id: node for node in self.nodes}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ClusterSpec":
        try:
            default_chain_port = int(data.get("chain_port", 32801))
            default_dht_port = int(data.get("dht_port", 31341))
            nodes = tuple(
                NodeSpec.from_dict(
                    node,
                    default_chain_port=default_chain_port,
                    default_dht_port=default_dht_port,
                )
                for node in data["nodes"]
            )
            cluster = cls(
                nodes=nodes,
                bootstrap=(
                    None if data.get("bootstrap") is None else str(data["bootstrap"])
                ),
                dht_prefix=str(data.get("dht_prefix", "bb")),
                chain_port=default_chain_port,
                dht_port=default_dht_port,
            )
        except KeyError as exc:
            raise ConfigError(f"cluster is missing {exc.args[0]!r}") from None
        cluster.validate()
        return cluster


@dataclass(frozen=True)
class PlannerConfig:
    model: ModelSpec
    gpu_profiles: Mapping[str, GPUProfile]
    cluster: ClusterSpec
    network: NetworkSpec
    workload: Workload
    policy: Policy
    runtime: RuntimeOptions

    def validate(self) -> None:
        self.model.validate()
        self.cluster.validate()
        self.network.validate()
        self.workload.validate()
        self.policy.validate()
        self.runtime.validate()
        if not self.gpu_profiles:
            raise ConfigError("gpu_profiles must not be empty")
        kinds = self.model.layer_kinds
        for name, profile in self.gpu_profiles.items():
            profile.validate(kinds)
            if (
                profile.context_length is not None
                and profile.context_length != self.workload.context_length
            ):
                raise ConfigError(
                    f"gpu profile {name!r} was profiled at context "
                    f"{profile.context_length}, but workload.context_length is "
                    f"{self.workload.context_length}"
                )
        for node in self.cluster.nodes:
            if node.gpu_profile not in self.gpu_profiles:
                raise ConfigError(
                    f"node {node.id}: unknown gpu_profile {node.gpu_profile!r}"
                )
        if len(self.cluster.nodes) > self.model.layer_count:
            raise ConfigError(
                "one non-empty contiguous range per node is required: "
                f"{len(self.cluster.nodes)} nodes > {self.model.layer_count} layers"
            )

    @property
    def replicas(self) -> int:
        return max(self.workload.sessions, self.runtime.min_replicas)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, validate: bool = True) -> "PlannerConfig":
        try:
            model = ModelSpec.from_dict(data["model"])
            gpu_profiles = {
                str(name): GPUProfile.from_dict(str(name), profile)
                for name, profile in dict(data["gpu_profiles"]).items()
            }
            cluster = ClusterSpec.from_dict(data["cluster"])
            network = NetworkSpec.from_dict(data.get("network"))
            workload = Workload.from_dict(data.get("workload"))
            policy = Policy.from_dict(data.get("policy"))
            runtime = RuntimeOptions.from_dict(data.get("runtime"))
        except KeyError as exc:
            raise ConfigError(f"configuration is missing {exc.args[0]!r}") from None
        config = cls(
            model=model,
            gpu_profiles=gpu_profiles,
            cluster=cluster,
            network=network,
            workload=workload,
            policy=policy,
            runtime=runtime,
        )
        if validate:
            config.validate()
        return config

    @classmethod
    def from_path(cls, path: str | Path, *, validate: bool = True) -> "PlannerConfig":
        with Path(path).open("r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh), validate=validate)


def local_memory_bytes(mb: int) -> int:
    return mb * MIB


__all__ = [
    "ClusterSpec",
    "ConfigError",
    "GPUProfile",
    "GIB",
    "LayerSpec",
    "MIB",
    "ModelSpec",
    "NetworkSpec",
    "NodeSpec",
    "PlannerConfig",
    "Policy",
    "RuntimeOptions",
    "Workload",
    "local_memory_bytes",
]

"""DP placement for BloomBee's synchronous decode chain.

Scope: B=1 fast path, direct TCP chain, no offload/TP/adapters.  Each worker
owns one non-empty contiguous layer range.  The first worker always owns the
input embedding; the output head is placed either on the last worker (the
linear chain) or on the first worker (HEAD_ON_EDGE).  Every session has its
own KV cache; weights are shared between the executor replicas.
"""

from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .model import GPUProfile, PlannerConfig

INF = float("inf")
TOKEN_FRAME_BYTES = 8  # int64 token id, as used by decode_chain


@dataclass(frozen=True)
class Segment:
    node_id: str
    start: int
    end: int
    layer_weight_bytes: int
    kv_bytes: int
    workspace_bytes: int
    decode_ms: float

    @property
    def base_memory_bytes(self) -> int:
        return self.layer_weight_bytes + self.kv_bytes + self.workspace_bytes


@dataclass(frozen=True)
class Stage:
    node_id: str
    ip: str
    start: int
    end: int
    layer_weight_bytes: int
    kv_bytes: int
    workspace_bytes: int
    extras_bytes: int
    gpu_used_bytes: int
    gpu_utilization: float
    vram_bytes: int
    gpu_utilization_of_total: float
    decode_ms: float
    comp_ms: float
    stage_overhead_ms: float
    hop_ms: float
    hop_capacity_tps: float | None
    hop_measured: bool
    owns_embed: bool
    owns_head: bool

    @property
    def num_layers(self) -> int:
        return self.end - self.start

    @property
    def block_indices(self) -> str:
        return f"{self.start}:{self.end}"

    @property
    def stage_ms(self) -> float:
        return self.comp_ms

    @property
    def latency_ms(self) -> float:
        return self.comp_ms + self.hop_ms


@dataclass(frozen=True)
class Plan:
    objective: str
    head_on_edge: bool
    context_length: int
    sessions: int
    replicas: int
    stages: tuple[Stage, ...]

    @property
    def latency_ms(self) -> float:
        return sum(stage.latency_ms for stage in self.stages)

    @property
    def bottleneck_ms(self) -> float:
        return max((stage.stage_ms for stage in self.stages), default=0.0)

    @property
    def network_capacity_tps(self) -> float | None:
        capacities = [
            stage.hop_capacity_tps
            for stage in self.stages[1:]
            if stage.hop_capacity_tps is not None
        ]
        return min(capacities) if capacities else None

    @property
    def throughput_est_tps(self) -> float:
        """Idealized aggregate throughput.

        With S sessions the pipeline can keep S tokens in flight.  The
        idealised aggregate is S / isolated_latency, bounded by the slowest
        GPU stage and by link capacity.  Queueing and admission are not
        modelled (that needs a runtime benchmark).
        """

        if self.latency_ms <= 0:
            return INF
        candidates = [
            self.sessions * 1000.0 / self.latency_ms,
            1000.0 / self.bottleneck_ms if self.bottleneck_ms > 0 else INF,
        ]
        if self.network_capacity_tps is not None:
            candidates.append(self.network_capacity_tps)
        return min(candidates)

    @property
    def min_gpu_utilization(self) -> float:
        return min((stage.gpu_utilization for stage in self.stages), default=0.0)

    @property
    def max_gpu_utilization(self) -> float:
        return max((stage.gpu_utilization for stage in self.stages), default=0.0)

    @property
    def min_gpu_utilization_of_total(self) -> float:
        return min((stage.gpu_utilization_of_total for stage in self.stages), default=0.0)

    @property
    def max_gpu_utilization_of_total(self) -> float:
        return max((stage.gpu_utilization_of_total for stage in self.stages), default=0.0)

    @property
    def network_measured(self) -> bool:
        return all(stage.hop_measured for stage in self.stages[1:])

    def stage_by_node(self) -> dict[str, Stage]:
        return {stage.node_id: stage for stage in self.stages}

    def to_dict(self, config: PlannerConfig) -> dict[str, Any]:
        return plan_to_dict(config, self)


@dataclass(frozen=True)
class PlanningResult:
    config: PlannerConfig
    feasible: bool
    primary: Plan | None
    recoveries: Mapping[str, Plan]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    solve_time_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "feasible": self.feasible,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "model": {"name": self.config.model.name, "layers": self.config.model.layer_count},
            "policy": {
                "objective": self.config.policy.objective,
                "require_one_fault": self.config.policy.require_one_fault,
                "min_gpu_utilization": self.config.policy.min_gpu_utilization,
                "recovery_min_throughput_ratio": self.config.policy.recovery_min_throughput_ratio,
            },
            "primary": None if self.primary is None else self.primary.to_dict(self.config),
            "recovery": {
                node_id: plan.to_dict(self.config)
                for node_id, plan in sorted(self.recoveries.items())
            },
            "solve_time_s": self.solve_time_s,
        }


def _prefix(values: Sequence[float]) -> list[float]:
    result = [0.0]
    total = 0.0
    for value in values:
        total += value
        result.append(total)
    return result


def _memory_extras(
    config: PlannerConfig,
    node: NodeSpec,
    *,
    first: bool,
    last: bool,
    head_on_edge: bool,
) -> tuple[int, bool, bool]:
    """Return (extra_bytes, owns_embed, owns_head)."""

    model = config.model
    owns_embed = first
    owns_head = first if head_on_edge else last
    if owns_embed and owns_head:
        if model.tied_embeddings:
            return model.head_weight_bytes, True, True
        return model.embed_weight_bytes + model.head_weight_bytes, True, True
    extra = 0
    if owns_embed:
        extra += model.embed_weight_bytes
    if owns_head:
        extra += model.head_weight_bytes
    return extra, owns_embed, owns_head


def _time_extras(
    profile: GPUProfile,
    *,
    owns_embed: bool,
    owns_head: bool,
) -> float:
    return (profile.embed_ms if owns_embed else 0.0) + (
        profile.head_ms if owns_head else 0.0
    )


def segment_tables(config: PlannerConfig) -> dict[str, tuple[tuple[Segment, ...], ...]]:
    """Precompute the base (layers + KV + workspace) table for each node."""

    model = config.model
    replicas = config.replicas
    context = config.workload.context_length
    tables: dict[str, tuple[tuple[Segment, ...], ...]] = {}
    cache: dict[tuple[str, int], tuple[tuple[Segment, ...], ...]] = {}
    for node in config.cluster.nodes:
        profile = config.gpu_profiles[node.gpu_profile]
        key = (node.gpu_profile, node.workspace_mb)
        if key in cache:
            tables[node.id] = cache[key]
            continue
        prefix_w = _prefix([float(layer.weight_bytes) for layer in model.layers])
        prefix_k = _prefix(
            [float(replicas * context * layer.kv_bytes_per_token) for layer in model.layers]
        )
        prefix_t = _prefix([profile.time_for_layer(layer) for layer in model.layers])
        layer_count = model.layer_count
        table: list[list[Segment | None]] = [
            [None] * (layer_count + 1) for _ in range(layer_count + 1)
        ]
        for start in range(layer_count):
            for end in range(start + 1, layer_count + 1):
                table[start][end] = Segment(
                    node_id=node.id,
                    start=start,
                    end=end,
                    layer_weight_bytes=int(prefix_w[end] - prefix_w[start]),
                    kv_bytes=int(prefix_k[end] - prefix_k[start]),
                    workspace_bytes=node.workspace_bytes,
                    decode_ms=prefix_t[end] - prefix_t[start],
                )
        frozen = tuple(tuple(row) for row in table)
        tables[node.id] = frozen
        cache[key] = frozen
    return tables


State = tuple[float, float, float]  # (max_stage_ms, sum_stage_ms, sum_hop_ms)


def _state_key(state: State, mode: str) -> tuple[float, float]:
    max_stage, sum_stage, sum_hop = state
    latency = sum_stage + sum_hop
    if mode == "latency":
        return (latency, max_stage)
    if mode == "bottleneck":
        return (max_stage, latency)
    raise ValueError(mode)


def _plan_key(plan: Plan, objective: str) -> tuple[float, ...]:
    if objective == "latency":
        return (plan.latency_ms, plan.bottleneck_ms, -plan.throughput_est_tps)
    if objective == "throughput":
        return (-plan.throughput_est_tps, plan.latency_ms, plan.bottleneck_ms)
    raise ValueError(objective)


def solve_fixed_order(
    config: PlannerConfig,
    tables: Mapping[str, tuple[tuple[Segment, ...], ...]],
    order: Sequence[str],
    *,
    head_on_edge: bool,
    dp_mode: str,
    min_gpu_utilization: float,
) -> tuple[Plan, State] | None:
    """Exact interval DP for one fixed node order and one DP criterion."""

    nodes = config.cluster.node_by_id()
    layer_count = config.model.layer_count
    node_count = len(order)
    if node_count == 0 or node_count > layer_count:
        return None

    node_extras: list[tuple[int, bool, bool, float, float]] = []
    for index, node_id in enumerate(order):
        node = nodes[node_id]
        first = index == 0
        last = index == node_count - 1
        extra_bytes, owns_embed, owns_head = _memory_extras(
            config, node, first=first, last=last, head_on_edge=head_on_edge
        )
        profile = config.gpu_profiles[node.gpu_profile]
        extra_ms = _time_extras(profile, owns_embed=owns_embed, owns_head=owns_head)
        hop_ms = 0.0
        hop_capacity: float | None = None
        if index > 0:
            prev = nodes[order[index - 1]]
            backward_bytes = (
                config.model.activation_bytes_per_token
                if head_on_edge
                else TOKEN_FRAME_BYTES
            )
            hop_ms, hop_capacity, _ = config.network.hop(
                prev.id,
                node.id,
                forward_bytes=config.model.activation_bytes_per_token,
                backward_bytes=backward_bytes,
            )
        node_extras.append((extra_bytes, owns_embed, owns_head, extra_ms, hop_ms))

    dp: list[list[State | None]] = [
        [None] * (layer_count + 1) for _ in range(node_count + 1)
    ]
    parent: list[list[int]] = [[-1] * (layer_count + 1) for _ in range(node_count + 1)]
    dp[0][0] = (0.0, 0.0, 0.0)

    for i in range(1, node_count + 1):
        node_id = order[i - 1]
        node = nodes[node_id]
        table = tables[node_id]
        extra_bytes, _, _, extra_ms, hop_ms = node_extras[i - 1]
        usable = node.usable_vram_bytes
        for k in range(i, layer_count - (node_count - i) + 1):
            best_state: State | None = None
            best_key: tuple[float, float] | None = None
            best_prev = -1
            for j in range(i - 1, k):
                prev = dp[i - 1][j]
                if prev is None:
                    continue
                segment = table[j][k]
                if segment is None:
                    continue
                used = segment.base_memory_bytes + extra_bytes
                if used > usable:
                    continue
                utilization = used / usable
                if utilization + 1e-12 < min_gpu_utilization:
                    continue
                stage_ms = (
                    segment.decode_ms
                    + extra_ms
                    + config.gpu_profiles[node.gpu_profile].stage_overhead_ms
                )
                state: State = (
                    max(prev[0], stage_ms),
                    prev[1] + stage_ms,
                    prev[2] + hop_ms,
                )
                key = _state_key(state, dp_mode)
                if best_key is None or key < best_key:
                    best_key = key
                    best_state = state
                    best_prev = j
            dp[i][k] = best_state
            parent[i][k] = best_prev

    final = dp[node_count][layer_count]
    if final is None:
        return None

    stages_reversed: list[Stage] = []
    i, k = node_count, layer_count
    while i > 0:
        j = parent[i][k]
        if j < 0:
            return None
        node_id = order[i - 1]
        node = nodes[node_id]
        table = tables[node_id]
        segment = table[j][k]
        assert segment is not None
        extra_bytes, owns_embed, owns_head, extra_ms, hop_ms = node_extras[i - 1]
        hop_capacity: float | None = None
        hop_measured = True
        if i > 1:
            prev = nodes[order[i - 2]]
            backward_bytes = (
                config.model.activation_bytes_per_token
                if head_on_edge
                else TOKEN_FRAME_BYTES
            )
            hop_ms, hop_capacity, hop_measured = config.network.hop(
                prev.id,
                node.id,
                forward_bytes=config.model.activation_bytes_per_token,
                backward_bytes=backward_bytes,
            )
        else:
            hop_ms = 0.0
        used = segment.base_memory_bytes + extra_bytes
        stages_reversed.append(
            Stage(
                node_id=node_id,
                ip=node.ip,
                start=j,
                end=k,
                layer_weight_bytes=segment.layer_weight_bytes,
                kv_bytes=segment.kv_bytes,
                workspace_bytes=segment.workspace_bytes,
                extras_bytes=extra_bytes,
                gpu_used_bytes=used,
                gpu_utilization=used / node.usable_vram_bytes,
                vram_bytes=node.vram_mb * 1024 * 1024,
                gpu_utilization_of_total=used / (node.vram_mb * 1024 * 1024),
                decode_ms=segment.decode_ms,
                comp_ms=(
                    segment.decode_ms
                    + extra_ms
                    + config.gpu_profiles[node.gpu_profile].stage_overhead_ms
                ),
                stage_overhead_ms=config.gpu_profiles[
                    node.gpu_profile
                ].stage_overhead_ms,
                hop_ms=hop_ms,
                hop_capacity_tps=hop_capacity,
                hop_measured=hop_measured,
                owns_embed=owns_embed,
                owns_head=owns_head,
            )
        )
        i, k = i - 1, j
    stages = tuple(reversed(stages_reversed))
    plan = Plan(
        objective=config.policy.objective,
        head_on_edge=head_on_edge,
        context_length=config.workload.context_length,
        sessions=config.workload.sessions,
        replicas=config.replicas,
        stages=stages,
    )
    return plan, final


def _node_speed_key(config: PlannerConfig, node: NodeSpec) -> tuple[float, ...]:
    profile = config.gpu_profiles[node.gpu_profile]
    return tuple(sorted(profile.layer_ms.values()))


def _orders(
    config: PlannerConfig,
    node_ids: Sequence[str],
    seed: int,
) -> list[tuple[str, ...]]:
    ids = tuple(node_ids)
    nodes = [config.cluster.node_by_id()[node_id] for node_id in ids]
    candidates: list[tuple[str, ...]] = [ids, tuple(reversed(ids))]
    candidates.append(tuple(node.id for node in sorted(nodes, key=lambda n: _node_speed_key(config, n))))
    candidates.append(tuple(node.id for node in sorted(nodes, key=lambda n: _node_speed_key(config, n), reverse=True)))
    candidates.append(tuple(node.id for node in sorted(nodes, key=lambda n: n.vram_mb)))
    candidates.append(tuple(node.id for node in sorted(nodes, key=lambda n: n.vram_mb, reverse=True)))
    rng = random.Random(seed)
    for _ in range(2):
        shuffled = list(nodes)
        rng.shuffle(shuffled)
        candidates.append(tuple(node.id for node in shuffled))
    seen: set[tuple[str, ...]] = set()
    unique: list[tuple[str, ...]] = []
    for order in candidates:
        if order not in seen:
            seen.add(order)
            unique.append(order)
    return unique


def _equivalent(
    config: PlannerConfig,
    node_ids: Sequence[str],
) -> bool:
    nodes = config.cluster.node_by_id()
    signatures = {nodes[node_id].signature() for node_id in node_ids}
    if len(signatures) != 1:
        return False
    # If all nodes are identical and every directed link has the default cost,
    # swapping them cannot change any objective value.
    default_rtt = config.network.default_rtt_ms
    default_bw = config.network.default_bandwidth_bps
    for key, value in config.network.rtt_ms.items():
        if abs(value - default_rtt) > 1e-12:
            return False
    for value in config.network.bandwidth_bps.values():
        if abs(value - default_bw) > 1e-12:
            return False
    return True


def optimize_order(
    config: PlannerConfig,
    tables: Mapping[str, tuple[tuple[Segment, ...], ...]],
    node_ids: Sequence[str],
    *,
    objective: str,
    min_gpu_utilization: float,
    max_evaluations: int,
    exhaustive_limit: int,
    seed: int,
) -> Plan | None:
    node_by_id = config.cluster.node_by_id()
    ids = tuple(node_ids)
    cache: dict[tuple[str, ...], Plan | None] = {}
    evaluations = 0

    def evaluate(order: tuple[str, ...]) -> Plan | None:
        nonlocal evaluations
        if order in cache:
            return cache[order]
        if evaluations >= max_evaluations:
            return None
        evaluations += 1
        head_modes = (False, True) if len(order) > 1 else (False,)
        best: Plan | None = None
        for head_on_edge in head_modes:
            if objective == "latency":
                dp_modes = ("latency",)
            else:
                # Throughput is min(S/L, 1/T_max).  Both extrema are useful;
                # evaluate the latency-optimal and bottleneck-optimal DPs.
                dp_modes = ("latency", "bottleneck") if len(order) > 1 else ("latency",)
            for dp_mode in dp_modes:
                solved = solve_fixed_order(
                    config,
                    tables,
                    order,
                    head_on_edge=head_on_edge,
                    dp_mode=dp_mode,
                    min_gpu_utilization=min_gpu_utilization,
                )
                if solved is None:
                    continue
                plan = solved[0]
                if best is None or _plan_key(plan, objective) < _plan_key(best, objective):
                    best = plan
        cache[order] = best
        return best

    if len(ids) <= 1 or _equivalent(config, ids):
        return evaluate(ids)

    best_plan: Plan | None = None
    best_order: tuple[str, ...] | None = None
    if len(ids) <= exhaustive_limit and math.factorial(len(ids)) <= max_evaluations:
        for permutation in itertools.permutations(ids):
            plan = evaluate(tuple(permutation))
            if plan is not None and (
                best_plan is None or _plan_key(plan, objective) < _plan_key(best_plan, objective)
            ):
                best_plan = plan
                best_order = tuple(permutation)
    else:
        for order in _orders(config, ids, seed):
            if evaluations >= max_evaluations:
                break
            plan = evaluate(order)
            if plan is not None and (
                best_plan is None or _plan_key(plan, objective) < _plan_key(best_plan, objective)
            ):
                best_plan = plan
                best_order = order
        if best_plan is not None and best_order is not None:
            while evaluations < max_evaluations:
                current = best_order
                improved_plan: Plan | None = None
                improved_order: tuple[str, ...] | None = None
                for left in range(len(ids) - 1):
                    if evaluations >= max_evaluations:
                        break
                    for right in range(left + 1, len(ids)):
                        if evaluations >= max_evaluations:
                            break
                        candidate = list(current)
                        candidate[left], candidate[right] = candidate[right], candidate[left]
                        candidate_tuple = tuple(candidate)
                        plan = evaluate(candidate_tuple)
                        if plan is not None and (
                            improved_plan is None
                            or _plan_key(plan, objective) < _plan_key(improved_plan, objective)
                        ):
                            improved_plan = plan
                            improved_order = candidate_tuple
                if (
                    improved_plan is None
                    or improved_order is None
                    or _plan_key(improved_plan, objective) >= _plan_key(best_plan, objective)
                ):
                    break
                best_plan = improved_plan
                best_order = improved_order
    return best_plan


def _warnings(config: PlannerConfig, main: Plan) -> list[str]:
    warnings: list[str] = []
    estimated = sorted(
        name
        for name, profile in config.gpu_profiles.items()
        if profile.source != "measured"
    )
    if estimated:
        warnings.append(
            "GPU layer times are roofline estimates (GPU bandwidth/TFLOPS may "
            "have been measured separately): " + ", ".join(estimated)
        )
    if not main.network_measured:
        warnings.append(
            "At least one chain hop used the default network value; "
            "RTT/bandwidth matrix is incomplete."
        )
    if not config.cluster.bootstrap:
        warnings.append("cluster.bootstrap is not set; worker --initial_peers is omitted.")
    if config.model.tied_embeddings and not main.head_on_edge and len(main.stages) > 1:
        warnings.append(
            "Embedding and output head are tied but live on different workers; "
            "two copies of the embedding matrix are accounted for."
        )
    return warnings


def solve(config: PlannerConfig) -> PlanningResult:
    started = time.perf_counter()
    config.validate()
    tables = segment_tables(config)
    all_ids = [node.id for node in config.cluster.nodes]
    objective = config.policy.objective
    errors: list[str] = []

    main = optimize_order(
        config,
        tables,
        all_ids,
        objective=objective,
        min_gpu_utilization=config.policy.min_gpu_utilization,
        max_evaluations=config.runtime.main_order_evaluations,
        exhaustive_limit=config.runtime.exhaustive_order_limit,
        seed=config.runtime.random_seed,
    )
    if main is None:
        return PlanningResult(
            config=config,
            feasible=False,
            primary=None,
            recoveries={},
            errors=("No feasible primary placement for the requested policy.",),
            warnings=(),
            solve_time_s=time.perf_counter() - started,
        )

    recoveries: dict[str, Plan] = {}
    if config.policy.require_one_fault:
        for failed in config.cluster.nodes:
            survivors = [node_id for node_id in all_ids if node_id != failed.id]
            recovery = optimize_order(
                config,
                tables,
                survivors,
                objective=objective,
                min_gpu_utilization=0.0,
                max_evaluations=config.runtime.recovery_order_evaluations,
                exhaustive_limit=config.runtime.exhaustive_order_limit,
                seed=config.runtime.random_seed,
            )
            if recovery is None:
                errors.append(
                    f"No recovery placement after failure of {failed.id} "
                    f"({len(survivors)} surviving nodes)."
                )
                continue
            ratio = config.policy.recovery_min_throughput_ratio
            if (
                ratio > 0
                and recovery.throughput_est_tps + 1e-9
                < ratio * main.throughput_est_tps
            ):
                errors.append(
                    f"Recovery after {failed.id} has throughput "
                    f"{recovery.throughput_est_tps:.2f} < {ratio:.0%} of primary."
                )
                continue
            recoveries[failed.id] = recovery

    feasible = not errors
    warnings = tuple(_warnings(config, main)) if feasible else ()
    return PlanningResult(
        config=config,
        feasible=feasible,
        primary=main if feasible else None,
        recoveries=recoveries if feasible else {},
        errors=tuple(errors),
        warnings=warnings,
        solve_time_s=time.perf_counter() - started,
    )


def _chain_next(config: PlannerConfig, plan: Plan, index: int) -> tuple[str, int] | None:
    if index + 1 >= len(plan.stages):
        return None
    next_stage = plan.stages[index + 1]
    next_node = config.cluster.node_by_id()[next_stage.node_id]
    return next_node.ip, next_node.chain_port


def _worker_args(
    config: PlannerConfig,
    plan: Plan,
    stage: Stage,
) -> list[str]:
    node = config.cluster.node_by_id()[stage.node_id]
    args = [
        "--block_indices",
        stage.block_indices,
        "--batch_size",
        "1",
        "--inference_max_length",
        str(plan.context_length),
        "--torch_dtype",
        config.model.dtype,
        "--dht_prefix",
        config.cluster.dht_prefix,
        "--host_maddrs",
        f"/ip4/0.0.0.0/tcp/{node.dht_port}",
        "--announce_maddrs",
        f"/ip4/{node.ip}/tcp/{node.dht_port}",
    ]
    if config.cluster.bootstrap:
        args.extend(["--initial_peers", config.cluster.bootstrap])
    if node.identity_path:
        args.extend(["--identity_path", node.identity_path])
    return args


def _stage_env(
    config: PlannerConfig,
    plan: Plan,
    stage: Stage,
    *,
    next_addr: tuple[str, int] | None,
) -> dict[str, str]:
    node = config.cluster.node_by_id()[stage.node_id]
    env = {
        "BLOOMBEE_MONOLITHIC": "1",
        "BLOOMBEE_FAST_ONLY": "1",
        "BLOOMBEE_CHAIN_LISTEN": f"0.0.0.0:{node.chain_port}",
        "BLOOMBEE_CHAIN_BATCH": "1",
        "BLOOMBEE_MONO_SESSIONS": str(plan.replicas),
        "BLOOMBEE_HEAD_ON_EDGE": "1" if plan.head_on_edge else "0",
    }
    if next_addr is not None:
        env["BLOOMBEE_CHAIN_NEXT"] = f"{next_addr[0]}:{next_addr[1]}"
    return env


def plan_to_dict(config: PlannerConfig, plan: Plan) -> dict[str, Any]:
    stages: list[dict[str, Any]] = []
    for index, stage in enumerate(plan.stages):
        node = config.cluster.node_by_id()[stage.node_id]
        next_addr = _chain_next(config, plan, index)
        stages.append(
            {
                "node_id": stage.node_id,
                "ip": stage.ip,
                "block_indices": stage.block_indices,
                "start": stage.start,
                "end": stage.end,
                "num_layers": stage.num_layers,
                "owns_embed": stage.owns_embed,
                "owns_head": stage.owns_head,
                "memory": {
                    "layer_weights_bytes": stage.layer_weight_bytes,
                    "kv_bytes": stage.kv_bytes,
                    "workspace_bytes": stage.workspace_bytes,
                    "extras_bytes": stage.extras_bytes,
                    "gpu_used_bytes": stage.gpu_used_bytes,
                    "vram_bytes": stage.vram_bytes,
                    "usable_vram_bytes": node.usable_vram_bytes,
                    "gpu_utilization": stage.gpu_utilization,
                    "gpu_utilization_of_total": stage.gpu_utilization_of_total,
                },
                "timing_ms": {
                    "decode": stage.decode_ms,
                    "stage_overhead": stage.stage_overhead_ms,
                    "comp": stage.comp_ms,
                    "hop": stage.hop_ms,
                    "latency": stage.latency_ms,
                },
                "chain": {
                    "listen": f"0.0.0.0:{node.chain_port}",
                    "next": None if next_addr is None else f"{next_addr[0]}:{next_addr[1]}",
                },
                "worker_args": _worker_args(config, plan, stage),
                "env": _stage_env(config, plan, stage, next_addr=next_addr),
            }
        )
    return {
        "objective": plan.objective,
        "head_on_edge": plan.head_on_edge,
        "sessions": plan.sessions,
        "replicas": plan.replicas,
        "context_length": plan.context_length,
        "latency_ms": plan.latency_ms,
        "bottleneck_ms": plan.bottleneck_ms,
        "throughput_est_tps": plan.throughput_est_tps,
        "network_capacity_tps": plan.network_capacity_tps,
        "min_gpu_utilization": plan.min_gpu_utilization,
        "max_gpu_utilization": plan.max_gpu_utilization,
        "min_gpu_utilization_of_total": plan.min_gpu_utilization_of_total,
        "max_gpu_utilization_of_total": plan.max_gpu_utilization_of_total,
        "network_measured": plan.network_measured,
        "model": config.model.name,
        "stages": stages,
    }


__all__ = [
    "Plan",
    "PlanningResult",
    "Segment",
    "Stage",
    "optimize_order",
    "plan_to_dict",
    "segment_tables",
    "solve",
    "solve_fixed_order",
]

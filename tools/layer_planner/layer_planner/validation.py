"""Independent post-solve validation of the fast-chain placement."""

from __future__ import annotations

from dataclasses import dataclass, field

from .model import PlannerConfig
from .planner import (
    TOKEN_FRAME_BYTES,
    Plan,
    PlanningResult,
    _memory_extras,
    _time_extras,
)


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    checks: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors

    def check(self, condition: bool, message: str) -> None:
        self.checks += 1
        if not condition:
            self.errors.append(message)

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "checks": self.checks, "errors": list(self.errors)}


def _validate_plan(
    config: PlannerConfig,
    plan: Plan,
    *,
    label: str,
    expected_nodes: set[str],
    min_gpu_utilization: float,
    report: ValidationReport,
) -> None:
    stage_nodes = [stage.node_id for stage in plan.stages]
    report.check(len(stage_nodes) == len(set(stage_nodes)), f"{label}: duplicate node")
    report.check(set(stage_nodes) == expected_nodes, f"{label}: unexpected node set")
    report.check(
        plan.context_length == config.workload.context_length,
        f"{label}: context mismatch",
    )
    report.check(
        plan.sessions == config.workload.sessions,
        f"{label}: sessions mismatch",
    )
    report.check(
        plan.replicas == config.replicas,
        f"{label}: replicas mismatch",
    )

    covered = sorted(
        layer
        for stage in plan.stages
        for layer in range(stage.start, stage.end)
    )
    report.check(
        covered == list(range(config.model.layer_count)),
        f"{label}: layers are not covered exactly once",
    )
    report.check(
        all(0 <= stage.start < stage.end <= config.model.layer_count for stage in plan.stages),
        f"{label}: empty or out-of-range layer interval",
    )

    nodes = config.cluster.node_by_id()
    total_latency = 0.0
    max_stage = 0.0

    for index, stage in enumerate(plan.stages):
        node = nodes[stage.node_id]
        layers = config.model.layers[stage.start : stage.end]
        layer_weight = sum(layer.weight_bytes for layer in layers)
        kv_bytes = plan.replicas * plan.context_length * sum(
            layer.kv_bytes_per_token for layer in layers
        )
        first = index == 0
        last = index == len(plan.stages) - 1
        extra_bytes, owns_embed, owns_head = _memory_extras(
            config, node, first=first, last=last, head_on_edge=plan.head_on_edge
        )
        profile = config.gpu_profiles[node.gpu_profile]
        decode_ms = sum(profile.time_for_layer(layer) for layer in layers)
        stage_ms = (
            decode_ms
            + _time_extras(profile, owns_embed=owns_embed, owns_head=owns_head)
            + profile.stage_overhead_ms
        )

        report.check(stage.owns_embed == owns_embed, f"{label}/{node.id}: embed ownership")
        report.check(stage.owns_head == owns_head, f"{label}/{node.id}: head ownership")
        report.check(
            stage.layer_weight_bytes == layer_weight,
            f"{label}/{node.id}: layer weight bytes mismatch",
        )
        report.check(
            stage.kv_bytes == kv_bytes,
            f"{label}/{node.id}: KV bytes mismatch",
        )
        report.check(
            stage.extras_bytes == extra_bytes,
            f"{label}/{node.id}: extras bytes mismatch",
        )
        expected_used = layer_weight + kv_bytes + node.workspace_bytes + extra_bytes
        report.check(
            stage.gpu_used_bytes == expected_used,
            f"{label}/{node.id}: GPU used bytes mismatch",
        )
        report.check(
            expected_used <= node.usable_vram_bytes,
            f"{label}/{node.id}: VRAM overflow",
        )
        utilization = expected_used / node.usable_vram_bytes
        report.check(
            abs(utilization - stage.gpu_utilization) < 1e-12,
            f"{label}/{node.id}: utilization mismatch",
        )
        report.check(
            utilization + 1e-12 >= min_gpu_utilization,
            f"{label}/{node.id}: utilization below policy target",
        )
        utilization_of_total = expected_used / (node.vram_mb * 1024 * 1024)
        report.check(
            abs(utilization_of_total - stage.gpu_utilization_of_total) < 1e-12,
            f"{label}/{node.id}: total-VRAM utilization mismatch",
        )
        report.check(
            abs(stage.decode_ms - decode_ms) < 1e-9,
            f"{label}/{node.id}: decode time mismatch",
        )
        report.check(
            abs(stage.comp_ms - stage_ms) < 1e-9,
            f"{label}/{node.id}: stage time mismatch",
        )
        report.check(
            abs(stage.stage_overhead_ms - profile.stage_overhead_ms) < 1e-9,
            f"{label}/{node.id}: stage overhead mismatch",
        )

        hop_ms = 0.0
        if index > 0:
            previous = nodes[plan.stages[index - 1].node_id]
            backward_bytes = (
                config.model.activation_bytes_per_token
                if plan.head_on_edge
                else TOKEN_FRAME_BYTES
            )
            hop_ms, cap, _ = config.network.hop(
                previous.id,
                node.id,
                forward_bytes=config.model.activation_bytes_per_token,
                backward_bytes=backward_bytes,
            )
            report.check(
                abs(stage.hop_ms - hop_ms) < 1e-9,
                f"{label}/{node.id}: hop latency mismatch",
            )
            report.check(
                stage.hop_capacity_tps is not None
                and abs(stage.hop_capacity_tps - cap) < 1e-9,
                f"{label}/{node.id}: network capacity mismatch",
            )
        else:
            report.check(stage.hop_ms == 0.0, f"{label}/{node.id}: first hop must be 0")

        stage_latency = stage_ms + hop_ms
        total_latency += stage_latency
        max_stage = max(max_stage, stage_ms)

    report.check(
        abs(total_latency - plan.latency_ms) < 1e-6,
        f"{label}: latency mismatch",
    )
    report.check(
        abs(max_stage - plan.bottleneck_ms) < 1e-6,
        f"{label}: bottleneck mismatch",
    )
    if len(plan.stages) > 1:
        caps = [
            config.network.hop(
                nodes[plan.stages[i - 1].node_id].id,
                nodes[plan.stages[i].node_id].id,
                forward_bytes=config.model.activation_bytes_per_token,
                backward_bytes=(
                    config.model.activation_bytes_per_token
                    if plan.head_on_edge
                    else TOKEN_FRAME_BYTES
                ),
            )[1]
            for i in range(1, len(plan.stages))
        ]
        report.check(
            plan.network_capacity_tps is not None
            and abs(plan.network_capacity_tps - min(caps)) < 1e-9,
            f"{label}: network capacity mismatch",
        )
    else:
        report.check(plan.network_capacity_tps is None, f"{label}: expected no hop")

    expected_throughput = min(
        [
            plan.sessions * 1000.0 / total_latency,
            1000.0 / max_stage,
        ]
        + ([plan.network_capacity_tps] if plan.network_capacity_tps is not None else [])
    )
    report.check(
        abs(expected_throughput - plan.throughput_est_tps) < 1e-6,
        f"{label}: throughput estimate mismatch",
    )

    report.check(
        (len(plan.stages) == 1) or (plan.stages[0].owns_embed),
        f"{label}: first stage must own embedding",
    )
    if plan.head_on_edge:
        report.check(plan.stages[0].owns_head, f"{label}: head must be on edge")
    else:
        report.check(plan.stages[-1].owns_head, f"{label}: head must be on tail")


def validate_result(result: PlanningResult) -> ValidationReport:
    report = ValidationReport()
    if not result.feasible or result.primary is None:
        report.check(False, "result is infeasible (no primary plan)")
        return report

    config = result.config
    all_nodes = {node.id for node in config.cluster.nodes}
    _validate_plan(
        config,
        result.primary,
        label="primary",
        expected_nodes=all_nodes,
        min_gpu_utilization=config.policy.min_gpu_utilization,
        report=report,
    )
    if config.policy.require_one_fault:
        report.check(
            len(result.recoveries) == len(all_nodes),
            "one recovery plan per failure is required",
        )
    else:
        report.check(not result.recoveries, "recovery plans present but 1-fault policy is off")
    for failed_id, plan in result.recoveries.items():
        report.check(failed_id in all_nodes, f"recovery/{failed_id}: unknown failed node")
        expected = all_nodes - {failed_id}
        _validate_plan(
            config,
            plan,
            label=f"recovery/{failed_id}",
            expected_nodes=expected,
            min_gpu_utilization=0.0,
            report=report,
        )
        report.check(
            failed_id not in {stage.node_id for stage in plan.stages},
            f"recovery/{failed_id}: failed node still present",
        )
        if config.policy.recovery_min_throughput_ratio > 0:
            required = (
                config.policy.recovery_min_throughput_ratio
                * result.primary.throughput_est_tps
            )
            report.check(
                plan.throughput_est_tps + 1e-9 >= required,
                f"recovery/{failed_id}: throughput below policy ratio",
            )
    return report


__all__ = ["ValidationReport", "validate_result"]

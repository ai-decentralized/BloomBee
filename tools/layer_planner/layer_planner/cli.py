"""CLI for the fast-chain layer planner."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

from .model import PlannerConfig
from .planner import PlanningResult, solve
from .validation import validate_result


def apply_overrides(config: PlannerConfig, args: argparse.Namespace) -> PlannerConfig:
    workload = config.workload
    if args.context is not None:
        workload = dataclasses.replace(workload, context_length=args.context)
    if args.sessions is not None:
        workload = dataclasses.replace(workload, sessions=args.sessions)
    policy = config.policy
    if args.objective is not None:
        policy = dataclasses.replace(policy, objective=args.objective)
    if args.one_fault is not None:
        policy = dataclasses.replace(policy, require_one_fault=args.one_fault)
    if args.min_gpu_utilization is not None:
        policy = dataclasses.replace(
            policy, min_gpu_utilization=args.min_gpu_utilization
        )
    if args.recovery_min_throughput_ratio is not None:
        policy = dataclasses.replace(
            policy,
            recovery_min_throughput_ratio=args.recovery_min_throughput_ratio,
        )
    return dataclasses.replace(config, workload=workload, policy=policy)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plan layer ranges and direct-TCP chain wiring for BloomBee's "
            "batch-1 fast decode path."
        )
    )
    parser.add_argument("--input", "--profile", dest="input", required=True)
    parser.add_argument("--output")
    parser.add_argument("--objective", choices=["latency", "throughput"])
    parser.add_argument("--context", type=int)
    parser.add_argument("--sessions", type=int)
    parser.add_argument(
        "--one-fault",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="require a recovery placement after each single-node failure",
    )
    parser.add_argument("--min-gpu-utilization", type=float)
    parser.add_argument("--recovery-min-throughput-ratio", type=float)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def summary(result: PlanningResult, validation_errors: list[str]) -> str:
    lines: list[str] = []
    if not result.feasible or result.primary is None:
        lines.append("План не найден.")
        for error in result.errors:
            lines.append(f"  {error}")
        lines.append(f"Время решения: {result.solve_time_s:.3f} s")
        return "\n".join(lines)
    plan = result.primary
    lines.append(
        f"План: objective={plan.objective}, head_on_edge={plan.head_on_edge}, "
        f"sessions={plan.sessions}, replicas={plan.replicas}"
    )
    lines.append(
        f"latency={plan.latency_ms:.2f} ms, bottleneck={plan.bottleneck_ms:.2f} ms, "
        f"throughput≈{plan.throughput_est_tps:.2f} tok/s, "
        f"network_capacity={plan.network_capacity_tps}"
    )
    lines.append(
        f"GPU utilization: min={plan.min_gpu_utilization:.1%}, "
        f"max={plan.max_gpu_utilization:.1%}"
    )
    for stage in plan.stages:
        lines.append(
            f"  {stage.node_id} ({stage.ip}): {stage.block_indices}, "
            f"comp={stage.comp_ms:.2f} ms, hop={stage.hop_ms:.3f} ms, "
            f"gpu={stage.gpu_utilization:.1%}, "
            f"embed={stage.owns_embed}, head={stage.owns_head}"
        )
    if result.recoveries:
        lines.append(f"Recovery plans: {len(result.recoveries)}")
    for warning in result.warnings:
        lines.append(f"WARNING: {warning}")
    for error in validation_errors:
        lines.append(f"VALIDATION ERROR: {error}")
    lines.append(f"Время решения: {result.solve_time_s:.3f} s")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        # The profiler emits no workload/policy.  Parse first, apply CLI
        # overrides, then run cross-section validation (including the GPU
        # profile's context_length check).
        config = PlannerConfig.from_path(args.input, validate=False)
        config = apply_overrides(config, args)
        config.validate()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Ошибка чтения/проверки профиля: {exc}", file=sys.stderr)
        return 2

    try:
        result = solve(config)
    except Exception as exc:  # planning should return infeasibility, not crash
        print(f"Ошибка планирования: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    payload: dict[str, Any] = result.to_dict()
    validation_errors: list[str] = []
    if args.validate:
        report = validate_result(result)
        payload["validation"] = report.to_dict()
        validation_errors = report.errors

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)

    if not args.quiet:
        print(summary(result, validation_errors), file=sys.stderr)

    if not result.feasible:
        return 2
    if validation_errors:
        return 3
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

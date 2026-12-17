#!/usr/bin/env python3
"""Run all illustrative cases and write JSON, a table and readable notes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from layer_planner import PlannerConfig, solve, validate_result  # noqa: E402


def stage_ranges(plan: dict[str, Any]) -> str:
    return " ".join(stage["block_indices"] for stage in plan["stages"])


def stage_nodes(plan: dict[str, Any]) -> str:
    return " ".join(stage["node_id"] for stage in plan["stages"])


def case_details(case: str, payload: dict[str, Any], config: PlannerConfig) -> list[str]:
    lines = [f"### {case}", ""]
    lines.append(
        f"policy: objective={config.policy.objective}, "
        f"one_fault={config.policy.require_one_fault}, "
        f"min_utilization={config.policy.min_gpu_utilization}, "
        f"S={config.workload.sessions}, replicas={config.replicas}"
    )
    if not payload["feasible"]:
        lines.append("")
        lines.append("infeasible:")
        lines.extend(f"- {error}" for error in payload["errors"])
        lines.append("")
        return lines
    primary = payload["primary"]
    lines.append(
        f"primary: head_on_edge={primary['head_on_edge']}, "
        f"latency={primary['latency_ms']:.2f} ms, "
        f"bottleneck={primary['bottleneck_ms']:.2f} ms, "
        f"throughput≈{primary['throughput_est_tps']:.2f} tok/s, "
        f"usable-VRAM utilization={primary['min_gpu_utilization']:.1%}..{primary['max_gpu_utilization']:.1%}, "
        f"total-VRAM utilization={primary['min_gpu_utilization_of_total']:.1%}..{primary['max_gpu_utilization_of_total']:.1%}"
    )
    lines.append("")
    lines.append("| stage | node | layers | comp ms | hop ms | GPU util | embed | head |")
    lines.append("|---:|---|---:|---:|---:|---:|---|---|")
    for index, stage in enumerate(primary["stages"], start=1):
        lines.append(
            f"| {index} | {stage['node_id']} ({stage['ip']}) | {stage['block_indices']} | "
            f"{stage['timing_ms']['comp']:.2f} | {stage['timing_ms']['hop']:.2f} | "
            f"{stage['memory']['gpu_utilization']:.1%} | "
            f"{stage['owns_embed']} | {stage['owns_head']} |"
        )
    lines.append("")
    if payload["recovery"]:
        recoveries = list(payload["recovery"].values())
        worst = min(plan["throughput_est_tps"] for plan in recoveries)
        max_head_edges = sum(1 for plan in recoveries if plan["head_on_edge"])
        lines.append(
            f"recovery: {len(recoveries)} scenarios, worst throughput≈{worst:.2f} tok/s, "
            f"head_on_edge in {max_head_edges} of them"
        )
        lines.append("")
    if payload["warnings"]:
        lines.append("warnings:")
        lines.extend(f"- {warning}" for warning in payload["warnings"])
        lines.append("")
    return lines


def main() -> int:
    examples = ROOT / "examples"
    rows: list[dict[str, Any]] = []
    details: list[str] = ["# Layer planner case results", ""]
    for path in sorted(examples.glob("*.json")):
        if path.name.endswith(".plan.json") or path.name == "cases_summary.json":
            continue
        config = PlannerConfig.from_path(path)
        result = solve(config)
        validation = validate_result(result).to_dict()
        payload = result.to_dict()
        payload["validation"] = validation
        (examples / f"{path.stem}.plan.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        primary = payload.get("primary")
        recoveries = list(payload["recovery"].values())
        row = {
            "case": path.stem,
            "feasible": payload["feasible"],
            "objective": config.policy.objective,
            "sessions": config.workload.sessions,
            "head_on_edge": None if primary is None else primary["head_on_edge"],
            "latency_ms": None if primary is None else round(primary["latency_ms"], 2),
            "bottleneck_ms": None if primary is None else round(primary["bottleneck_ms"], 2),
            "throughput_est_tps": None
            if primary is None
            else round(primary["throughput_est_tps"], 2),
            "min_gpu_utilization": None
            if primary is None
            else round(primary["min_gpu_utilization"], 4),
            "max_gpu_utilization": None
            if primary is None
            else round(primary["max_gpu_utilization"], 4),
            "min_gpu_utilization_of_total": None
            if primary is None
            else round(primary["min_gpu_utilization_of_total"], 4),
            "max_gpu_utilization_of_total": None
            if primary is None
            else round(primary["max_gpu_utilization_of_total"], 4),
            "stage_nodes": None if primary is None else stage_nodes(primary),
            "stage_ranges": None if primary is None else stage_ranges(primary),
            "recovery_count": len(recoveries),
            "worst_recovery_throughput": (
                None if not recoveries else round(min(p["throughput_est_tps"] for p in recoveries), 2)
            ),
            "solve_time_s": round(payload["solve_time_s"], 3),
            "validation_ok": validation["ok"],
            "errors": payload["errors"],
        }
        rows.append(row)
        print(
            f"{row['case']}: feasible={row['feasible']} "
            f"objective={row['objective']} "
            f"head_on_edge={row['head_on_edge']} "
            f"latency={row['latency_ms']} "
            f"throughput={row['throughput_est_tps']} "
            f"recovery={row['recovery_count']} "
            f"validation={row['validation_ok']}"
        )
        if payload["errors"]:
            print("  errors:", "; ".join(payload["errors"]))
        details.extend(case_details(path.stem, payload, config))

    (examples / "cases_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "| case | feasible | objective | S | head_on_edge | latency ms | bottleneck ms | throughput est. | min util (usable) | max util (usable) | min util (total) | max util (total) | recovery | worst recovery | solve s |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {case} | {feasible} | {objective} | {sessions} | {head_on_edge} | "
            "{latency_ms} | {bottleneck_ms} | {throughput_est_tps} | {min_gpu_utilization} | "
            "{max_gpu_utilization} | {min_gpu_utilization_of_total} | "
            "{max_gpu_utilization_of_total} | {recovery_count} | "
            "{worst_recovery_throughput} | {solve_time_s} |".format(
                **row
            )
        )
    (examples / "cases_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (examples / "cases_details.md").write_text(
        "\n".join(details).rstrip() + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

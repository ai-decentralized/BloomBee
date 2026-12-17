from __future__ import annotations

import itertools
import json
import tempfile
import unittest
from pathlib import Path

from layer_planner import PlannerConfig, solve, validate_result
from layer_planner.planner import (
    segment_tables,
    solve_fixed_order,
)


def node_dict(node_id: str, ip: str, *, vram_mb: int = 100_000, profile: str = "g"):
    return {
        "id": node_id,
        "ip": ip,
        "vram_mb": vram_mb,
        "gpu_profile": profile,
        "workspace_mb": 0,
        "reserve_mb": 0,
    }


def make_config(
    *,
    layers: int = 4,
    node_count: int = 2,
    kinds: list[str] | None = None,
    weights: list[int] | None = None,
    kv: int = 10,
    vram_mb: int = 100_000,
    batch_sessions: int = 1,
    context: int = 4,
    objective: str = "latency",
    min_gpu_utilization: float = 0.0,
    require_one_fault: bool = False,
    tied: bool = False,
    embed_bytes: int = 100,
    head_bytes: int = 120,
    profile_times: dict[str, float] | None = None,
    stage_overhead_ms: float = 0.0,
    network: dict | None = None,
):
    if kinds is None:
        kinds = ["a"] * layers
    if weights is None:
        weights = [100] * layers
    if profile_times is None:
        profile_times = {"a": 1.0}
    node_ids = [f"n{i}" for i in range(1, node_count + 1)]
    data = {
        "model": {
            "name": "toy",
            "dtype": "float16",
            "hidden_size": 16,
            "activation_bytes_per_token": 64,
            "embed_weight_bytes": embed_bytes,
            "head_weight_bytes": head_bytes,
            "tied_embeddings": tied,
            "layers": [
                {"kind": kind, "weight_bytes": weight, "kv_bytes_per_token": kv}
                for kind, weight in zip(kinds, weights)
            ],
        },
        "gpu_profiles": {
            "g": {
                "source": "measured",
                "layer_ms": profile_times,
                "embed_ms": 0.1,
                "head_ms": 0.2,
                "stage_overhead_ms": stage_overhead_ms,
            }
        },
        "cluster": {
            "bootstrap": "/ip4/10.0.0.1/tcp/31340/p2p/example",
            "dht_prefix": "bb",
            "chain_port": 32801,
            "dht_port": 31341,
            "nodes": [
                node_dict(node_id, f"10.0.0.{i + 10}", vram_mb=vram_mb)
                for i, node_id in enumerate(node_ids)
            ],
        },
        "network": network
        or {
            "default_rtt_ms": 0.5,
            "default_bandwidth_bps": 1_000_000_000,
            "rtt_ms": {
                f"{a}->{b}": 0.5
                for a in node_ids
                for b in node_ids
                if a != b
            },
            "bandwidth_bps": {
                f"{a}->{b}": 1_000_000_000
                for a in node_ids
                for b in node_ids
                if a != b
            },
        },
        "workload": {"context_length": context, "sessions": batch_sessions},
        "policy": {
            "objective": objective,
            "require_one_fault": require_one_fault,
            "min_gpu_utilization": min_gpu_utilization,
        },
        "runtime": {"min_replicas": 2, "main_order_evaluations": 120,
                    "recovery_order_evaluations": 40, "exhaustive_order_limit": 5},
    }
    return PlannerConfig.from_dict(data)


class PlannerTests(unittest.TestCase):
    def test_plan_covers_layers_and_validates(self) -> None:
        config = make_config(layers=4, node_count=2)
        result = solve(config)
        self.assertTrue(result.feasible)
        self.assertTrue(validate_result(result).ok)
        assert result.primary is not None
        self.assertEqual(set(result.primary.stage_by_node()), {"n1", "n2"})
        covered = [
            layer
            for stage in result.primary.stages
            for layer in range(stage.start, stage.end)
        ]
        self.assertEqual(covered, [0, 1, 2, 3])
        self.assertEqual(result.primary.replicas, 2)  # runtime minimum

    def test_fixed_order_dp_matches_bruteforce(self) -> None:
        config = make_config(
            layers=5,
            node_count=3,
            kinds=["a", "b", "a", "b", "a"],
            weights=[100, 200, 100, 200, 100],
            vram_mb=100_000,
            profile_times={"a": 1.0, "b": 2.0},
        )
        tables = segment_tables(config)
        order = ("n1", "n2", "n3")
        for objective in ("latency", "throughput"):
            dp_modes = ("latency",) if objective == "latency" else ("latency", "bottleneck")
            best_brute = None
            for lengths in itertools.product(range(1, 6), repeat=3):
                if sum(lengths) != 5:
                    continue
                starts = [0]
                for length in lengths[:-1]:
                    starts.append(starts[-1] + length)
                # The best fixed-order DP result is compared against the
                # brute-force optimum under the same extra/head assumptions.
                # Use the public planner with a fixed order and extract metrics.
                # For brute force we recompute comp from the segment table.
                stage_times = []
                for index, (length, start) in enumerate(zip(lengths, starts)):
                    segment = tables[order[index]][start][start + length]
                    assert segment is not None
                    node = config.cluster.node_by_id()[order[index]]
                    profile = config.gpu_profiles[node.gpu_profile]
                    extra = 0.0
                    if index == 0:
                        extra += profile.embed_ms
                    if index == 2:  # head on last for head_on_edge=False
                        extra += profile.head_ms
                    stage_times.append(segment.decode_ms + extra)
                max_stage = max(stage_times)
                total = sum(stage_times)
                # All model/link defaults are uniform, so every hop has the
                # same cost.  The exact hop count is 2 for 3 nodes.
                hop = 0.0
                for index in range(1, 3):
                    prev = config.cluster.node_by_id()[order[index - 1]]
                    cur = config.cluster.node_by_id()[order[index]]
                    hop += config.network.hop(
                        prev.id, cur.id,
                        forward_bytes=config.model.activation_bytes_per_token,
                        backward_bytes=8,
                    )[0]
                key = (total + hop, max_stage) if objective == "latency" else (max_stage, total + hop)
                if best_brute is None or key < best_brute:
                    best_brute = key
            mode = "latency" if objective == "latency" else "bottleneck"
            solved = solve_fixed_order(
                config, tables, order,
                head_on_edge=False,
                dp_mode=mode,
                min_gpu_utilization=0.0,
            )
            self.assertIsNotNone(solved)
            plan = solved[0]
            key = (
                (plan.latency_ms, plan.bottleneck_ms)
                if objective == "latency"
                else (plan.bottleneck_ms, plan.latency_ms)
            )
            self.assertAlmostEqual(key[0], best_brute[0], places=6)
            self.assertAlmostEqual(key[1], best_brute[1], places=6)

    def test_tied_embeddings_force_head_on_edge(self) -> None:
        # Two 1 MiB nodes.  The tied embedding/head is 600 kB; the 6 layers
        # are 200 kB each.  Head-on-last needs two 600 kB copies and cannot
        # fit in 2 MiB total; head-on-edge shares one copy on the first node.
        config = make_config(
            layers=6,
            node_count=2,
            weights=[200_000] * 6,
            vram_mb=1,
            tied=True,
            embed_bytes=600_000,
            head_bytes=600_064,
            profile_times={"a": 1.0},
        )
        result = solve(config)
        self.assertTrue(result.feasible)
        assert result.primary is not None
        self.assertTrue(result.primary.head_on_edge)
        self.assertTrue(result.primary.stages[0].owns_embed)
        self.assertTrue(result.primary.stages[0].owns_head)

    def test_stage_overhead_is_part_of_stage_time(self) -> None:
        config = make_config(layers=4, node_count=2, stage_overhead_ms=2.5)
        result = solve(config)
        self.assertTrue(result.feasible)
        assert result.primary is not None
        for stage in result.primary.stages:
            self.assertAlmostEqual(stage.stage_overhead_ms, 2.5)
            self.assertAlmostEqual(
                stage.comp_ms,
                stage.decode_ms + 2.5 + (0.1 if stage.owns_embed else 0.0)
                + (0.2 if stage.owns_head else 0.0),
            )

    def test_network_latency_changes_order(self) -> None:
        ids = ["a1", "b1", "a2", "b2"]
        net = {
            "default_rtt_ms": 0.2,
            "default_bandwidth_bps": 1_000_000_000,
            "rtt_ms": {},
            "bandwidth_bps": {},
        }
        group_a = {"a1", "a2"}
        for a in ids:
            for b in ids:
                if a == b:
                    continue
                same = (a in group_a) == (b in group_a)
                net["rtt_ms"][f"{a}->{b}"] = 0.2 if same else 5.0
                net["bandwidth_bps"][f"{a}->{b}"] = 1_000_000_000
        # Build the config with the group node ids; the default factory uses
        # n1..nN and would not match the matrix keys.
        data = {
            "model": {
                "name": "toy",
                "hidden_size": 16,
                "activation_bytes_per_token": 64,
                "embed_weight_bytes": 10,
                "head_weight_bytes": 12,
                "tied_embeddings": False,
                "layers": [
                    {"kind": "a", "weight_bytes": 100, "kv_bytes_per_token": 1}
                    for _ in range(8)
                ],
            },
            "gpu_profiles": {
                "g": {"source": "measured", "layer_ms": {"a": 1.0},
                      "embed_ms": 0.1, "head_ms": 0.2}
            },
            "cluster": {
                "bootstrap": "/ip4/10.0.0.1/tcp/31340/p2p/example",
                "nodes": [node_dict(ids[i], f"10.0.0.{i + 20}") for i in range(4)],
            },
            "network": net,
            "workload": {"context_length": 4, "sessions": 1},
            "policy": {"objective": "latency"},
            "runtime": {"min_replicas": 2, "main_order_evaluations": 120,
                        "exhaustive_order_limit": 5},
        }
        result = solve(PlannerConfig.from_dict(data))
        self.assertTrue(result.feasible)
        assert result.primary is not None
        ordered = [stage.node_id for stage in result.primary.stages]
        cross = sum(
            1
            for left, right in zip(ordered, ordered[1:])
            if (left in group_a) != (right in group_a)
        )
        self.assertEqual(cross, 1)

    def test_one_fault_and_validation(self) -> None:
        config = make_config(
            layers=4,
            node_count=2,
            require_one_fault=True,
        )
        result = solve(config)
        self.assertTrue(result.feasible)
        self.assertEqual(set(result.recoveries), {"n1", "n2"})
        self.assertTrue(validate_result(result).ok)
        for failed, plan in result.recoveries.items():
            self.assertNotIn(failed, {stage.node_id for stage in plan.stages})
            self.assertTrue(
                all(0 <= stage.start < stage.end <= 4 for stage in plan.stages)
            )

    def test_hard_min_utilization(self) -> None:
        # Two 1 MiB nodes, four 480 kB layers, no embed/head.  The only
        # feasible split is 2/2 layers, giving ~91.5% usable-VRAM utilization.
        feasible = make_config(
            layers=4,
            node_count=2,
            weights=[480_000] * 4,
            vram_mb=1,
            embed_bytes=0,
            head_bytes=0,
            min_gpu_utilization=0.9,
        )
        result = solve(feasible)
        self.assertTrue(result.feasible)
        assert result.primary is not None
        self.assertGreaterEqual(result.primary.min_gpu_utilization, 0.9)
        high = make_config(
            layers=4,
            node_count=2,
            weights=[480_000] * 4,
            vram_mb=1,
            embed_bytes=0,
            head_bytes=0,
            min_gpu_utilization=0.99,
        )
        self.assertFalse(solve(high).feasible)

    def test_gpu_profile_context_must_match_workload(self) -> None:
        data = {
            "model": {
                "name": "toy",
                "hidden_size": 16,
                "activation_bytes_per_token": 64,
                "embed_weight_bytes": 10,
                "head_weight_bytes": 12,
                "tied_embeddings": False,
                "layers": [
                    {"kind": "a", "weight_bytes": 100, "kv_bytes_per_token": 1}
                    for _ in range(2)
                ],
            },
            "gpu_profiles": {
                "g": {"source": "measured", "context_length": 4,
                      "layer_ms": {"a": 1.0}, "embed_ms": 0.1, "head_ms": 0.2}
            },
            "cluster": {"nodes": [node_dict("n1", "10.0.0.11")]},
            "workload": {"context_length": 8},
        }
        with self.assertRaises(ValueError):
            PlannerConfig.from_dict(data)

    def test_cli_writes_json_and_worker_env(self) -> None:
        from layer_planner.cli import main

        data = {
            "model": {
                "name": "toy",
                "hidden_size": 16,
                "activation_bytes_per_token": 64,
                "embed_weight_bytes": 100,
                "head_weight_bytes": 120,
                "tied_embeddings": False,
                "layers": [
                    {"kind": "a", "weight_bytes": 100, "kv_bytes_per_token": 10}
                    for _ in range(4)
                ],
            },
            "gpu_profiles": {
                "g": {"source": "measured", "layer_ms": {"a": 1.0},
                      "embed_ms": 0.1, "head_ms": 0.2}
            },
            "cluster": {
                "bootstrap": "/ip4/10.0.0.1/tcp/31340/p2p/example",
                "nodes": [node_dict("n1", "10.0.0.11"), node_dict("n2", "10.0.0.12")],
            },
            "workload": {"context_length": 4, "sessions": 1},
            "policy": {"objective": "latency"},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            output_path = root / "plan.json"
            config_path.write_text(json.dumps(data), encoding="utf-8")
            code = main(
                ["--input", str(config_path), "--output", str(output_path),
                 "--validate", "--quiet"]
            )
            self.assertEqual(code, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertTrue(report["feasible"])
            self.assertTrue(report["validation"]["ok"])
            first = report["primary"]["stages"][0]
            self.assertIn("BLOOMBEE_CHAIN_NEXT", first["env"])
            self.assertEqual(first["env"]["BLOOMBEE_CHAIN_NEXT"], "10.0.0.12:32801")
            self.assertNotIn("--num_blocks", first["worker_args"])


if __name__ == "__main__":
    unittest.main()

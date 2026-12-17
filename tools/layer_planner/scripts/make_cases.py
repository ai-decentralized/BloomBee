#!/usr/bin/env python3
"""Generate the illustrative planner cases.

These are deliberately *fixed profiles*, not measurements from the 15-node
lab.  They exist to show that the solver changes its placement when the memory,
GPU speed, layer structure or network changes.
"""

from __future__ import annotations

import json
from pathlib import Path

GIB = 1024 ** 3

GEMMA_LAYERS = 60
FULL_LAYERS = {5 + 6 * i for i in range(10)}
SLIDING_WEIGHT_BYTES = 914_000_000
FULL_WEIGHT_BYTES = 1_068_000_000
# BloomBee's Gemma allocation uses query-head count (32), not KV-head count.
SLIDING_KV_BYTES_PER_TOKEN = 32 * 256 * 2 * 2
FULL_KV_BYTES_PER_TOKEN = 32 * 512 * 2 * 2
GEMMA_EMBED_BYTES = 262144 * 5376 * 2
GEMMA_HEAD_BYTES = GEMMA_EMBED_BYTES + 2 * 5376 * 2  # matrix + final norm


def gemma_model() -> dict:
    layers = []
    for index in range(GEMMA_LAYERS):
        is_full = index in FULL_LAYERS
        layers.append(
            {
                "kind": "full" if is_full else "sliding",
                "weight_bytes": FULL_WEIGHT_BYTES if is_full else SLIDING_WEIGHT_BYTES,
                "kv_bytes_per_token": (
                    FULL_KV_BYTES_PER_TOKEN if is_full else SLIDING_KV_BYTES_PER_TOKEN
                ),
            }
        )
    return {
        "name": "google/gemma-4-31B-it",
        "dtype": "float16",
        "hidden_size": 5376,
        "activation_bytes_per_token": 5376 * 4,  # decode_chain sends fp32 hidden states
        "embed_weight_bytes": GEMMA_EMBED_BYTES,
        "head_weight_bytes": GEMMA_HEAD_BYTES,
        "tied_embeddings": True,
        "layers": layers,
    }


def gemma_profiles() -> dict:
    return {
        "rtx4060ti_8gb": {
            "source": "estimated",
            "layer_ms": {"sliding": 4.2, "full": 4.9},
            "embed_ms": 0.05,
            "head_ms": 1.2,
        },
        "rtx4090_24gb": {
            "source": "estimated",
            "layer_ms": {"sliding": 1.5, "full": 1.8},
            "embed_ms": 0.02,
            "head_ms": 0.45,
        },
        "rtx4070_12gb": {
            "source": "estimated",
            "layer_ms": {"sliding": 2.8, "full": 3.2},
            "embed_ms": 0.04,
            "head_ms": 0.8,
        },
        "rtx3060_12gb": {
            "source": "estimated",
            "layer_ms": {"sliding": 7.0, "full": 8.0},
            "embed_ms": 0.08,
            "head_ms": 2.0,
        },
    }


def uniform_model(kind: str, layers: int, weight: int, kv: int, hidden: int = 4096) -> dict:
    return {
        "name": f"synthetic-{kind}-{layers}",
        "dtype": "float16",
        "hidden_size": hidden,
        "activation_bytes_per_token": hidden * 4,
        "embed_weight_bytes": weight,
        "head_weight_bytes": weight + 2 * hidden * 2,
        "tied_embeddings": True,
        "layers": [
            {"kind": kind, "weight_bytes": weight, "kv_bytes_per_token": kv}
            for _ in range(layers)
        ],
    }


def uneven_model() -> dict:
    # 6 heavy MoE blocks and 18 lighter dense blocks.  Total weights ~14 GiB.
    layers = []
    for index in range(24):
        heavy = index in {0, 1, 2, 8, 9, 16}
        layers.append(
            {
                "kind": "moe" if heavy else "dense",
                "weight_bytes": 2_500_000_000 if heavy else 500_000_000,
                "kv_bytes_per_token": 65536 if heavy else 16384,
            }
        )
    return {
        "name": "synthetic-moe-heavy-light-24",
        "dtype": "float16",
        "hidden_size": 4096,
        "activation_bytes_per_token": 4096 * 4,
        "embed_weight_bytes": 1_100_000_000,
        "head_weight_bytes": 1_100_000_000 + 2 * 4096 * 2,
        "tied_embeddings": True,
        "layers": layers,
    }


def uniform_network(node_ids: list[str], rtt: float = 0.42, bw: float = 940_000_000) -> dict:
    return {
        "default_rtt_ms": rtt,
        "default_bandwidth_bps": bw,
        "rtt_ms": {
            f"{a}->{b}": rtt
            for a in node_ids
            for b in node_ids
            if a != b
        },
        "bandwidth_bps": {
            f"{a}->{b}": bw
            for a in node_ids
            for b in node_ids
            if a != b
        },
    }


def nodes_for(
    count: int,
    vram_mb: int | list[int],
    gpu_profile: str | list[str],
    *,
    reserve_mb: int = 256,
    workspace_mb: int = 614,
    prefix: str = "n",
    ip_prefix: str = "10.0.0.",
) -> list[dict]:
    if isinstance(vram_mb, int):
        vram_mb = [vram_mb] * count
    if isinstance(gpu_profile, str):
        gpu_profile = [gpu_profile] * count
    return [
        {
            "id": f"{prefix}{index + 1:02d}",
            "ip": f"{ip_prefix}{10 + index}",
            "vram_mb": vram_mb[index],
            "gpu_profile": gpu_profile[index],
            "reserve_mb": reserve_mb,
            "workspace_mb": workspace_mb,
        }
        for index in range(count)
    ]


def make_case(
    *,
    name: str,
    model: dict,
    profiles: dict,
    nodes: list[dict],
    network: dict | None = None,
    context_length: int = 2048,
    sessions: int = 1,
    objective: str = "latency",
    one_fault: bool = False,
    min_gpu_utilization: float = 0.0,
    recovery_ratio: float = 0.0,
    main_order_evaluations: int = 120,
    recovery_order_evaluations: int = 30,
    exhaustive_order_limit: int = 5,
) -> dict:
    ids = [node["id"] for node in nodes]
    return {
        "schema_version": 2,
        "model": model,
        "gpu_profiles": profiles,
        "cluster": {
            "bootstrap": "/ip4/10.0.0.1/tcp/31340/p2p/REPLACE_ME",
            "dht_prefix": "bb",
            "chain_port": 32801,
            "dht_port": 31341,
            "nodes": nodes,
        },
        "network": network or uniform_network(ids),
        "workload": {"context_length": context_length, "sessions": sessions},
        "policy": {
            "objective": objective,
            "require_one_fault": one_fault,
            "min_gpu_utilization": min_gpu_utilization,
            "recovery_min_throughput_ratio": recovery_ratio,
        },
        "runtime": {
            "min_replicas": 2,
            "main_order_evaluations": main_order_evaluations,
            "recovery_order_evaluations": recovery_order_evaluations,
            "exhaustive_order_limit": exhaustive_order_limit,
            "random_seed": 0,
        },
    }


def build_cases() -> dict[str, dict]:
    gemma = gemma_model()
    profiles = gemma_profiles()
    cases: dict[str, dict] = {}

    hom_nodes = nodes_for(15, 8192, "rtx4060ti_8gb")
    cases["gemma_homogeneous_s1"] = make_case(
        name="gemma_homogeneous_s1",
        model=gemma,
        profiles=profiles,
        nodes=hom_nodes,
        sessions=1,
        objective="latency",
    )
    cases["gemma_homogeneous_s4"] = make_case(
        name="gemma_homogeneous_s4",
        model=gemma,
        profiles=profiles,
        nodes=hom_nodes,
        sessions=4,
        objective="throughput",
    )
    cases["gemma_homogeneous_s7"] = make_case(
        name="gemma_homogeneous_s7",
        model=gemma,
        profiles=profiles,
        nodes=hom_nodes,
        sessions=7,
        objective="throughput",
    )
    cases["gemma_homogeneous_s8_infeasible"] = make_case(
        name="gemma_homogeneous_s8_infeasible",
        model=gemma,
        profiles=profiles,
        nodes=hom_nodes,
        sessions=8,
        objective="throughput",
    )
    cases["gemma_1fault_s1"] = make_case(
        name="gemma_1fault_s1",
        model=gemma,
        profiles=profiles,
        nodes=hom_nodes,
        sessions=1,
        objective="latency",
        one_fault=True,
    )

    # Heterogeneous VRAM, same GPU speed.
    hetero_vram = nodes_for(
        8,
        [8192, 8192, 8192, 8192, 12288, 16384, 24576, 49152],
        ["rtx4060ti_8gb"] * 4 + ["rtx4070_12gb"] * 2 + ["rtx4090_24gb"] * 2,
    )
    # The profiles above are intentionally paired with larger cards; set a
    # realistic-capacity speed profile for the 24/48 GiB cards.
    for node in hetero_vram[6:]:
        node["gpu_profile"] = "rtx4090_24gb"
    cases["hetero_vram"] = make_case(
        name="hetero_vram",
        model=gemma,
        profiles=profiles,
        nodes=hetero_vram,
        sessions=4,
        objective="throughput",
    )

    # Same VRAM, different GPU speeds.
    speed_profiles = ["rtx3060_12gb", "rtx3060_12gb", "rtx4070_12gb", "rtx4070_12gb",
                      "rtx4060ti_8gb", "rtx4060ti_8gb", "rtx4090_24gb", "rtx4090_24gb"]
    speed_nodes = nodes_for(8, 12 * 1024, speed_profiles)
    cases["hetero_gpu_speed"] = make_case(
        name="hetero_gpu_speed",
        model=gemma,
        profiles=profiles,
        nodes=speed_nodes,
        sessions=2,
        objective="throughput",
    )

    # Heavy/light layers: boundaries should not be equal layer counts.
    uneven_profiles = {
        "mixed_gpu": {
            "source": "estimated",
            "layer_ms": {"dense": 2.0, "moe": 5.0},
            "embed_ms": 0.1,
            "head_ms": 1.0,
        }
    }
    uneven_nodes = nodes_for(8, 8192, "mixed_gpu", workspace_mb=512)
    cases["uneven_layers"] = make_case(
        name="uneven_layers",
        model=uneven_model(),
        profiles=uneven_profiles,
        nodes=uneven_nodes,
        sessions=2,
        objective="throughput",
    )

    # Network topology: two LAN groups; input order alternates the groups.
    net_nodes = nodes_for(5, 16384, "rtx4070_12gb", workspace_mb=512, prefix="net")
    net_nodes[0]["id"], net_nodes[0]["ip"] = "a1", "10.0.0.21"
    net_nodes[1]["id"], net_nodes[1]["ip"] = "b1", "10.0.0.31"
    net_nodes[2]["id"], net_nodes[2]["ip"] = "a2", "10.0.0.22"
    net_nodes[3]["id"], net_nodes[3]["ip"] = "b2", "10.0.0.32"
    net_nodes[4]["id"], net_nodes[4]["ip"] = "a3", "10.0.0.23"
    group_a = {"a1", "a2", "a3"}
    group_b = {"b1", "b2"}
    net_rtt = {}
    net_bw = {}
    for a in (n["id"] for n in net_nodes):
        for b in (n["id"] for n in net_nodes):
            if a == b:
                continue
            same = (a in group_a and b in group_a) or (a in group_b and b in group_b)
            net_rtt[f"{a}->{b}"] = 0.35 if same else 3.0
            net_bw[f"{a}->{b}"] = 940_000_000
    cases["network_topology"] = make_case(
        name="network_topology",
        model=gemma,
        profiles=profiles,
        nodes=net_nodes,
        sessions=1,
        objective="latency",
        network={
            "default_rtt_ms": 0.35,
            "default_bandwidth_bps": 940_000_000,
            "rtt_ms": net_rtt,
            "bandwidth_bps": net_bw,
        },
        main_order_evaluations=120,
        exhaustive_order_limit=5,
    )

    # Tied embedding/head: putting them on different workers needs two
    # copies of the 6 GiB matrix; putting the head on the edge shares it.
    big_embed_model = {
        "name": "synthetic-tied-6gib",
        "dtype": "float16",
        "hidden_size": 4096,
        "activation_bytes_per_token": 4096 * 4,
        "embed_weight_bytes": 6 * GIB,
        "head_weight_bytes": 6 * GIB + 2 * 4096 * 2,
        "tied_embeddings": True,
        "layers": [
            {"kind": "dense", "weight_bytes": GIB, "kv_bytes_per_token": 1024}
            for _ in range(6)
        ],
    }
    big_embed_profiles = {
        "dense_gpu": {
            "source": "estimated",
            "layer_ms": {"dense": 1.0},
            "embed_ms": 0.1,
            "head_ms": 0.3,
        }
    }
    cases["tied_embed_head_on_edge"] = make_case(
        name="tied_embed_head_on_edge",
        model=big_embed_model,
        profiles=big_embed_profiles,
        nodes=nodes_for(2, 8192, "dense_gpu", reserve_mb=256, workspace_mb=512),
        sessions=1,
        objective="latency",
        exhaustive_order_limit=5,
    )

    # Policy conflict demonstration: hard 90% memory target at S=4.
    cases["gemma_min_utilization_90"] = make_case(
        name="gemma_min_utilization_90",
        model=gemma,
        profiles=profiles,
        nodes=hom_nodes,
        sessions=4,
        objective="throughput",
        min_gpu_utilization=0.9,
        one_fault=True,
    )
    cases["gemma_min_utilization_90_s7"] = make_case(
        name="gemma_min_utilization_90_s7",
        model=gemma,
        profiles=profiles,
        nodes=hom_nodes,
        sessions=7,
        objective="throughput",
        min_gpu_utilization=0.9,
        one_fault=False,
    )
    return cases


def main() -> None:
    output_dir = Path(__file__).resolve().parent.parent / "examples"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, case in build_cases().items():
        (output_dir / f"{name}.json").write_text(
            json.dumps(case, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

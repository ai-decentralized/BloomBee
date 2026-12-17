"""CLI for collecting a BloomBee planner profile."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .collector import CollectorError, collect_profile
from .model_profile import ModelProfileError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Collect model, GPU, cluster and network data for the BloomBee "
            "layer planner.  Human input is reduced to model path, node list "
            "and context length."
        )
    )
    parser.add_argument("--model", required=True, help="local Hugging Face model directory")
    nodes = parser.add_mutually_exclusive_group(required=True)
    nodes.add_argument("--nodes", help="file with one SSH target (IP or user@host) per line")
    nodes.add_argument("--local", action="store_true", help="profile the current WSL machine only")
    parser.add_argument("--output", required=True, help="output profile JSON")
    parser.add_argument("--context", type=int, default=2048, help="target decode context")
    parser.add_argument("--dtype", default="float16", help="runtime dtype (default: float16)")
    parser.add_argument("--model-name", help="display name stored in the profile")
    parser.add_argument("--bootstrap", help="DHT bootstrap multiaddress for the planner output")
    parser.add_argument("--dht-prefix", default="bb")
    parser.add_argument("--chain-port", type=int, default=32801)
    parser.add_argument("--dht-port", type=int, default=31341)
    parser.add_argument("--reserve-mb", type=int, default=256)
    parser.add_argument("--workspace-mb", type=int, default=614)
    parser.add_argument("--ssh-user")
    parser.add_argument("--ssh-port", type=int, default=22)
    parser.add_argument("--ssh-key")
    parser.add_argument("--ssh-timeout", type=float, default=20.0)
    parser.add_argument("--python", default="python3")
    parser.add_argument(
        "--gpu-bench-mode",
        choices=["auto", "python", "docker", "none"],
        default="auto",
        help="prefer a benchmark inside the node Python, then in Docker",
    )
    parser.add_argument(
        "--docker-image",
        default="bloombee:0.1.0-cu128",
        help="image used for the optional GPU microbenchmark",
    )
    parser.add_argument("--network-port", type=int, default=32900)
    parser.add_argument("--skip-network", action="store_true")
    parser.add_argument("--network-startup-sleep", type=float, default=1.0)
    parser.add_argument(
        "--calibrate-speed",
        choices=["auto", "off"],
        default="auto",
        help="measure per-layer fast-chain times on temporary workers (default: auto)",
    )
    parser.add_argument("--worker-model", help="model argument inside the worker image")
    parser.add_argument(
        "--source-dir",
        help="host path of src/bloombee to mount into calibration workers",
    )
    parser.add_argument(
        "--model-cache-mount",
        default="/srv/hf",
        help="host path mounted at --model-cache-target",
    )
    parser.add_argument("--model-cache-target", default="/opt/hf")
    parser.add_argument("--calibration-chain-port", type=int, default=32911)
    parser.add_argument("--calibration-dht-port", type=int, default=31361)
    parser.add_argument("--calibration-steps", type=int, default=12)
    parser.add_argument("--calibration-warmup", type=int, default=4)
    parser.add_argument("--calibration-repeats", type=int, default=2)
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        profile = collect_profile(
            model_path=args.model,
            nodes_path=args.nodes,
            local=args.local,
            context_length=args.context,
            dtype=args.dtype,
            model_name=args.model_name,
            bootstrap=args.bootstrap,
            dht_prefix=args.dht_prefix,
            chain_port=args.chain_port,
            dht_port=args.dht_port,
            reserve_mb=args.reserve_mb,
            workspace_mb=args.workspace_mb,
            ssh_user=args.ssh_user,
            ssh_port=args.ssh_port,
            ssh_key=args.ssh_key,
            ssh_timeout=args.ssh_timeout,
            python=args.python,
            gpu_bench_mode=args.gpu_bench_mode,
            docker_image=args.docker_image,
            network_port=args.network_port,
            skip_network=args.skip_network,
            network_startup_sleep=args.network_startup_sleep,
            calibrate_speed=args.calibrate_speed,
            worker_model=args.worker_model,
            source_dir=args.source_dir,
            model_cache_mount=args.model_cache_mount,
            model_cache_target=args.model_cache_target,
            calibration_chain_port=args.calibration_chain_port,
            calibration_dht_port=args.calibration_dht_port,
            calibration_steps=args.calibration_steps,
            calibration_warmup=args.calibration_warmup,
            calibration_repeats=args.calibration_repeats,
        )
    except (CollectorError, ModelProfileError, OSError, ValueError) as exc:
        print(f"Ошибка профилирования: {exc}", file=sys.stderr)
        return 2

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2 if args.pretty else None) + "\n",
        encoding="utf-8",
    )
    if not args.quiet:
        cluster = profile["cluster"]
        model = profile["model"]
        print(
            f"Профиль: {len(cluster['nodes'])} узлов, {model['metadata']['num_hidden_layers']} слоёв, "
            f"{len(profile['gpu_profiles'])} GPU-профилей, "
            f"{len(profile['network']['rtt_ms'])} сетевых пар"
        )
        for warning in profile["profile_metadata"]["warnings"]:
            print(f"WARNING: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Web dashboard for a BloomBee swarm: node status, node management and a chat with timing stats.

    python -m bloombee.cli.run_dashboard --initial_peers /ip4/127.0.0.1/tcp/31340/p2p/Qm... --port 8080

Requires the ``dashboard`` extra: ``pip install -e ".[dashboard]"``.
"""

from __future__ import annotations

import argparse
import os

from bloombee.utils.hivemind_compat import DHT, get_logger

logger = get_logger(__name__)


def _parse_model_paths(items):
    result = {}
    for item in items or []:
        prefix, sep, path = item.partition("=")
        if not sep or not prefix or not path:
            raise SystemExit(f"--model_path expects DHT_PREFIX=PATH_OR_REPO, got {item!r}")
        result[prefix] = path
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--initial_peers",
        nargs="+",
        default=os.environ.get("BOOTSTRAP_ADDR", "").split() or None,
        help="Multiaddrs of bootstrap peers (default: $BOOTSTRAP_ADDR)",
    )
    parser.add_argument("--host", default=os.environ.get("DASHBOARD_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DASHBOARD_PORT", "8080")))
    parser.add_argument(
        "--model_path",
        action="append",
        default=[f"{os.environ['DHT_PREFIX']}={os.environ['MODEL']}"]
        if os.environ.get("DHT_PREFIX") and os.environ.get("MODEL")
        else [],
        metavar="DHT_PREFIX=PATH",
        help="Where the chat client loads a model from (HF repo id or local dir). "
        "Models registered in the DHT with a Hugging Face repository are found automatically.",
    )
    parser.add_argument("--refresh_period", type=float, default=5.0, help="Seconds between DHT polls")
    parser.add_argument("--client_dtype", default=os.environ.get("CLIENT_DTYPE", "float32"))
    parser.add_argument("--client_device", default=os.environ.get("CLIENT_DEVICE", "cpu"))
    parser.add_argument(
        "--admin_token",
        default=os.environ.get("DASHBOARD_ADMIN_TOKEN") or None,
        help="If set, node management requires this token (default: $DASHBOARD_ADMIN_TOKEN)",
    )
    parser.add_argument(
        "--no_docker",
        action="store_true",
        default=os.environ.get("DASHBOARD_NO_DOCKER") == "1",
        help="Disable node management through Docker (or $DASHBOARD_NO_DOCKER=1)",
    )
    parser.add_argument("--docker_url", default=None, help="Docker daemon URL (default: from DOCKER_HOST / socket)")
    args = parser.parse_args()

    if not args.initial_peers:
        parser.error("--initial_peers (or $BOOTSTRAP_ADDR) is required")

    import uvicorn

    from bloombee.dashboard.app import create_app
    from bloombee.dashboard.chat import ChatEngine
    from bloombee.dashboard.nodes import DockerNodeManager
    from bloombee.dashboard.swarm import SwarmMonitor
    from bloombee.data_structures import ModelInfo

    model_paths = _parse_model_paths(args.model_path)
    dht = DHT(initial_peers=args.initial_peers, client_mode=True, start=True)
    logger.info(f"Dashboard DHT client started as {dht.peer_id}")

    monitor = SwarmMonitor(dht, refresh_period=args.refresh_period)
    # Private swarms ("_"-prefixed) never appear in the registry; show configured ones anyway
    # once we know their size from the model config.
    for prefix, path in model_paths.items():
        if prefix.startswith("_"):
            try:
                from transformers import AutoConfig

                monitor.extra_models[prefix] = ModelInfo(num_blocks=AutoConfig.from_pretrained(path).num_hidden_layers)
            except Exception as exc:
                logger.warning(f"Cannot read config for {prefix} ({path}): {exc!r}")
    monitor.start()

    def resolve_name(dht_prefix):
        model = monitor.model_registry().get(dht_prefix)
        if model and model.get("repository"):
            return model["name"]
        return None

    chat = ChatEngine(
        args.initial_peers,
        model_paths=model_paths,
        resolve_name=resolve_name,
        torch_dtype=args.client_dtype,
        device=args.client_device,
    )
    nodes = None if args.no_docker else DockerNodeManager(args.docker_url, bootstrap_addr=args.initial_peers[0])
    if not args.admin_token:
        logger.warning("No --admin_token: anyone who can open the dashboard can manage nodes")

    app = create_app(
        monitor=monitor, chat=chat, nodes=nodes, admin_token=args.admin_token, initial_peers=args.initial_peers
    )
    logger.info(f"Dashboard: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

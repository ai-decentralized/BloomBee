"""Unit tests for the web dashboard helpers (no swarm, no Docker daemon needed)."""

import pytest

pytest.importorskip("fastapi")

from bloombee.dashboard.chat import _timing_stats
from bloombee.dashboard.nodes import _drop_flag, _replace_flag, _rewrite_maddr_port, describe_container
from bloombee.dashboard.swarm import _maddr_host, _to_spans


def test_to_spans_merges_contiguous_blocks():
    assert _to_spans([5, 0, 1, 2, 6]) == [[0, 3], [5, 7]]
    assert _to_spans([]) == []


def test_maddr_host_picks_tcp_address():
    assert _maddr_host(["/p2p-circuit", "/ip4/10.0.0.5/tcp/31340"]) == "10.0.0.5:31340"
    assert _maddr_host([]) is None


def _attrs(env=(), cmd=(), name="/c", running=True, labels=None):
    return {
        "Id": "0123456789abcdef",
        "Name": name,
        "Config": {"Env": list(env), "Cmd": list(cmd), "Image": "img", "Labels": labels or {}},
        "State": {"Status": "running" if running else "exited", "Running": running},
        "HostConfig": {"NetworkMode": "simnet"},
        "NetworkSettings": {"Networks": {"simnet": {"IPAddress": "172.31.50.11"}}},
    }


def test_describe_sim_container_env_role_wins_over_cmd():
    # sim/docker/entrypoint.sh: ROLE env takes precedence over the image's default CMD ["server"]
    info = describe_container(_attrs(env=["ROLE=bootstrap", "DHT_PREFIX=x"], cmd=["server"], name="/boot"))
    assert info["role"] == "bootstrap"
    info = describe_container(
        _attrs(env=["ROLE=server", "DHT_PREFIX=x", "BLOCKS=0:14", "NODE_INDEX=0"], cmd=["server"])
    )
    assert (info["role"], info["blocks"], info["env_node_index"], info["ips"]) == (
        "server",
        "0:14",
        "0",
        ["172.31.50.11"],
    )


def test_describe_deploy_container_from_command():
    cmd = ["python", "-m", "bloombee.cli.run_server", "Qwen/Qwen3-0.6B", "--block_indices", "0:28"]
    info = describe_container(_attrs(cmd=cmd))
    assert (info["role"], info["model"], info["blocks"]) == ("server", "Qwen/Qwen3-0.6B", "0:28")


def test_describe_ignores_unrelated_containers():
    assert describe_container(_attrs(env=["ROLE=server"], cmd=["nginx"])) is None
    assert describe_container(_attrs(cmd=["python", "-m", "bloombee.cli.run_dashboard"])) is None


def test_command_rewriting():
    cmd = ["--block_indices", "0:14", "--identity_path", "/x.id", "--host_maddrs", "/ip4/0.0.0.0/tcp/31341"]
    cmd = _replace_flag(cmd, "--block_indices", "14:28")
    cmd = _drop_flag(cmd, "--identity_path")
    cmd = _rewrite_maddr_port(cmd, "--host_maddrs", 31342)
    assert cmd == ["--block_indices", "14:28", "--host_maddrs", "/ip4/0.0.0.0/tcp/31342"]


def test_timing_stats():
    stats = _timing_stats(2.0, 0.0, 0.5, [0.1, 0.1, 0.2, 0.1], 5)
    assert stats["ttft_s"] == 0.5
    assert stats["decode_tokens_per_s"] == 8.0
    assert stats["step_ms_p50"] == 100.0
    assert stats["e2e_tokens_per_s"] == 2.5

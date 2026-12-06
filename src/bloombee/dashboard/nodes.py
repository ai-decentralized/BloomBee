"""Manage BloomBee node containers on the local Docker host.

The dashboard can only see the swarm through the DHT, which is read-only. To start,
stop or add nodes it talks to the Docker daemon (``/var/run/docker.sock``) of the
machine it runs on. Remote nodes stay visible in the swarm view but are not managed.

Two container styles are recognised:

* env-driven containers from ``sim/docker`` (``ROLE``/``BLOCKS``/``NODE_INDEX`` env vars);
* command-driven containers from ``deploy/docker`` (``python -m bloombee.cli.run_server ...``).

"Add worker" clones an existing worker container and changes only what must differ:
the block range, the node index / identity, the announced IP or port and the name.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Any, Dict, List, Optional

from bloombee.utils.hivemind_compat import get_logger

logger = get_logger(__name__)

CREATED_LABEL = "org.bloombee.dashboard.created"
_BLOCKS_RE = re.compile(r"^\d+:\d+$")
_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,62}$")


class NodeManagerUnavailable(RuntimeError):
    pass


class DockerNodeManager:
    def __init__(self, docker_url: Optional[str] = None, bootstrap_addr: Optional[str] = None):
        self.docker_url = docker_url
        # The swarm the dashboard is attached to. Workers added from the dashboard are re-pointed
        # to it if the swarm was recreated while they were stopped.
        self.bootstrap_addr = bootstrap_addr
        self._client = None
        self.error: Optional[str] = None

    # ------------------------------------------------------------------ connection

    @property
    def client(self):
        if self._client is None:
            try:
                import docker  # optional dependency
            except ImportError as exc:
                raise NodeManagerUnavailable("Python package 'docker' is not installed") from exc
            try:
                client = docker.DockerClient(base_url=self.docker_url) if self.docker_url else docker.from_env()
                client.ping()
            except Exception as exc:
                raise NodeManagerUnavailable(f"Docker daemon is not reachable: {exc}") from exc
            self._client = client
        return self._client

    def available(self) -> Dict[str, Any]:
        try:
            self.client
            return {"available": True, "error": None}
        except NodeManagerUnavailable as exc:
            return {"available": False, "error": str(exc)}

    # ------------------------------------------------------------------ listing

    def list_nodes(self) -> List[Dict[str, Any]]:
        nodes = []
        for container in self.client.containers.list(all=True):
            info = describe_container(container.attrs)
            if info is not None:
                nodes.append(info)
        role_order = {"bootstrap": 0, "server": 1, "client": 2}
        return sorted(nodes, key=lambda n: (role_order.get(n["role"], 9), n["name"]))

    def _get(self, name_or_id: str):
        container = self.client.containers.get(name_or_id)
        if describe_container(container.attrs) is None:
            raise PermissionError(f"{container.name} is not a BloomBee container")
        return container

    # ------------------------------------------------------------------ actions

    def start(self, name: str) -> None:
        container = self._repair_if_stale(self._get(name))
        container.start()

    def stop(self, name: str, timeout: int = 10) -> None:
        self._get(name).stop(timeout=timeout)

    def restart(self, name: str, timeout: int = 10) -> None:
        container = self._get(name)
        if self._stale_reason(container) is not None:
            container.stop(timeout=timeout)
            self._repair_if_stale(container).start()
        else:
            container.restart(timeout=timeout)

    def remove(self, name: str) -> None:
        container = self._get(name)
        if container.labels.get(CREATED_LABEL) != "1":
            raise PermissionError("Only workers added from the dashboard can be removed here")
        container.remove(force=True)

    def logs(self, name: str, tail: int = 200) -> str:
        raw = self._get(name).logs(tail=max(1, min(int(tail), 5000)), timestamps=False)
        return raw.decode("utf-8", errors="replace")

    def add_worker(self, template: str, blocks: str, name: Optional[str] = None) -> Dict[str, Any]:
        if not _BLOCKS_RE.match(blocks or ""):
            raise ValueError("blocks must look like START:END, e.g. 0:14")
        start, end = (int(x) for x in blocks.split(":"))
        if start >= end:
            raise ValueError("blocks: START must be less than END")
        if name is not None and not _NAME_RE.match(name):
            raise ValueError("invalid container name")

        source = self._get(template)
        attrs = source.attrs
        info = describe_container(attrs)
        if info["role"] != "server":
            raise ValueError("Choose a worker (server) container as the template")

        existing = self.list_nodes()
        used_names = {node["name"] for node in existing}
        config = attrs["Config"]
        host_config = attrs["HostConfig"]
        env = _env_dict(config.get("Env") or [])
        command = list(config.get("Cmd") or [])
        labels = dict(config.get("Labels") or {})
        networks = attrs.get("NetworkSettings", {}).get("Networks", {}) or {}
        network_mode = host_config.get("NetworkMode") or "default"

        if "BLOCKS" in env:  # sim/docker style
            indices = [int(n["env_node_index"]) for n in existing if n.get("env_node_index") is not None]
            node_index = max(indices, default=-1) + 1
            env["BLOCKS"] = blocks
            env["NODE_INDEX"] = str(node_index)
            default_name = re.sub(r"node-\d+$", f"node-{node_index}", source.name)
            if default_name == source.name:
                default_name = f"{source.name}-{node_index}"
        else:  # deploy/docker style: everything is on the command line
            if "--block_indices" not in command:
                raise ValueError("Template command has no --block_indices; cannot clone it")
            command = _replace_flag(command, "--block_indices", blocks)
            command = _drop_flag(command, "--identity_path")  # a fresh identity -> a new peer id
            used_ports = _used_ports(existing)
            port = max(used_ports, default=31340) + 1
            for flag in ("--host_maddrs", "--announce_maddrs"):
                command = _rewrite_maddr_port(command, flag, port)
            default_name = f"{source.name}-{start}-{end}"
        name = name or default_name
        if name in used_names:
            raise ValueError(f"Container {name!r} already exists")

        static_ip = None
        endpoint_network = None
        if networks and network_mode not in ("host", "none"):
            endpoint_network, endpoint = next(iter(networks.items()))
            if (endpoint.get("IPAMConfig") or {}).get("IPv4Address"):
                static_ip = self._free_ip(endpoint_network)
                if "ANNOUNCE_IP" in env:
                    env["ANNOUNCE_IP"] = static_ip

        if "com.docker.compose.service" in labels:
            labels["com.docker.compose.service"] = name
            labels.pop("com.docker.compose.container-number", None)
            labels.pop("com.docker.compose.config-hash", None)
        labels[CREATED_LABEL] = "1"
        labels["org.bloombee.dashboard.template"] = source.name

        container = self._create(
            attrs,
            name=name,
            env=env,
            command=command,
            labels=labels,
            network_name=endpoint_network,
            static_ip=static_ip,
            host_network=network_mode == "host",
        )
        container.start()
        container.reload()
        logger.info(f"Started worker {name} (blocks {blocks}) cloned from {source.name}")
        return describe_container(container.attrs)

    def _create(self, attrs, *, name, env, command, labels, network_name, static_ip, host_network):
        """Create (not start) a container with the image, mounts and limits of ``attrs``."""
        config = attrs["Config"]
        host_config = attrs["HostConfig"]
        create_kwargs: Dict[str, Any] = dict(
            image=config["Image"],
            command=command or None,
            entrypoint=config.get("Entrypoint"),
            environment=env,
            labels=labels,
            name=name,
            working_dir=config.get("WorkingDir") or None,
            detach=True,
            volumes=host_config.get("Binds") or None,
            cap_add=host_config.get("CapAdd") or None,
            shm_size=host_config.get("ShmSize") or None,
            ipc_mode=host_config.get("IpcMode") or None,
            mem_limit=host_config.get("Memory") or None,
            nano_cpus=host_config.get("NanoCpus") or None,
            device_requests=_device_requests(host_config.get("DeviceRequests")),
        )
        if host_network:
            create_kwargs["network_mode"] = "host"
        elif network_name and not static_ip:
            create_kwargs["network"] = network_name
        create_kwargs = {k: v for k, v in create_kwargs.items() if v is not None}

        if network_name and static_ip and not host_network:
            # The IP must be set at connect time, so create detached from the network first.
            network = self.client.networks.get(network_name)
            create_kwargs["network_mode"] = "none"
            container = self.client.containers.create(**create_kwargs)
            self.client.api.disconnect_container_from_network(container.id, "none")
            network.connect(container, ipv4_address=static_ip)
            return container
        return self.client.containers.create(**create_kwargs)

    def _stale_reason(self, container) -> Optional[str]:
        """Why a dashboard-added worker cannot start as is, or None.

        ``./sim/docker/run.sh up`` recreates the swarm network (new id) and ``down --clean`` gives the
        bootstrap a new peer id. Compose recreates its own services, but the workers added from the
        dashboard keep pointing at the old network / bootstrap and fail with "network ... not found".
        """
        if container.labels.get(CREATED_LABEL) != "1":
            return None
        import docker.errors

        for net_name, endpoint in (container.attrs.get("NetworkSettings", {}).get("Networks") or {}).items():
            if net_name in ("none", "host", "bridge"):
                continue
            try:
                current = self.client.networks.get(net_name)
            except docker.errors.NotFound:
                raise ValueError(f"Network {net_name} does not exist. Start the swarm first: ./sim/docker/run.sh up")
            if endpoint.get("NetworkID") and current.id != endpoint["NetworkID"]:
                return f"network {net_name} was recreated"
        env = _env_dict(container.attrs["Config"].get("Env") or [])
        if self.bootstrap_addr and "BOOTSTRAP_ADDR" in env and env["BOOTSTRAP_ADDR"] != self.bootstrap_addr:
            return "bootstrap address changed"
        return None

    def _repair_if_stale(self, container):
        reason = self._stale_reason(container)
        if reason is None:
            return container
        attrs = container.attrs
        config = attrs["Config"]
        env = _env_dict(config.get("Env") or [])
        if self.bootstrap_addr and "BOOTSTRAP_ADDR" in env:
            env["BOOTSTRAP_ADDR"] = self.bootstrap_addr
        networks = attrs.get("NetworkSettings", {}).get("Networks") or {}
        network_name, static_ip = None, None
        for net_name, endpoint in networks.items():
            if net_name not in ("none", "host", "bridge"):
                network_name = net_name
                static_ip = (endpoint.get("IPAMConfig") or {}).get("IPv4Address")
                break
        name = container.name
        logger.info(f"Recreating {name}: {reason}")
        container.remove(force=True)
        if network_name and static_ip:
            # Keep the old address if nobody took it in the new network.
            if static_ip in self._used_ips():
                static_ip = self._free_ip(network_name)
            if "ANNOUNCE_IP" in env:
                env["ANNOUNCE_IP"] = static_ip
        return self._create(
            attrs,
            name=name,
            env=env,
            command=list(config.get("Cmd") or []),
            labels=dict(config.get("Labels") or {}),
            network_name=network_name,
            static_ip=static_ip,
            host_network=attrs["HostConfig"].get("NetworkMode") == "host",
        )

    def _used_ips(self) -> set:
        used = set()
        for container in self.client.containers.list(all=True):
            for net in (container.attrs.get("NetworkSettings", {}).get("Networks") or {}).values():
                if net.get("IPAddress"):
                    used.add(net["IPAddress"])
                ipam = net.get("IPAMConfig") or {}
                if ipam.get("IPv4Address"):
                    used.add(ipam["IPv4Address"])
        return used

    def _free_ip(self, network_name: str) -> str:
        network = self.client.networks.get(network_name)
        configs = network.attrs.get("IPAM", {}).get("Config") or []
        subnet = next((c["Subnet"] for c in configs if ":" not in c.get("Subnet", "")), None)
        if subnet is None:
            raise ValueError(f"Network {network_name} has no IPv4 subnet")
        used = self._used_ips()
        gateways = {c.get("Gateway") for c in configs}
        for host in list(ipaddress.ip_network(subnet).hosts())[10:]:
            if str(host) not in used and str(host) not in gateways:
                return str(host)
        raise ValueError(f"No free IP addresses left in {subnet}")


# ---------------------------------------------------------------------- helpers


def describe_container(attrs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Returns a JSON-ready description or ``None`` if the container is not a BloomBee node."""
    config = attrs.get("Config") or {}
    env = _env_dict(config.get("Env") or [])
    command = list(config.get("Cmd") or [])
    joined = " ".join(command)

    role = None
    if env.get("ROLE") in ("bootstrap", "server", "client") and (
        "BLOOMBEE_SIM_MODEL" in env or "DHT_PREFIX" in env or "BLOOMBEE_CACHE" in env
    ):
        role = env["ROLE"]  # sim/docker/entrypoint.sh: $ROLE wins over the first argument
    elif "bloombee.cli.run_server" in joined:
        role = "server"
    elif "bloombee.cli.run_dht" in joined:
        role = "bootstrap"
    elif "bloombee.cli.run_dashboard" in joined:
        return None
    if role is None:
        return None

    blocks = env.get("BLOCKS") or _flag_value(command, "--block_indices")
    model = env.get("MODEL")
    if model is None and "bloombee.cli.run_server" in joined:
        idx = command.index("bloombee.cli.run_server") if "bloombee.cli.run_server" in command else -1
        if 0 <= idx < len(command) - 1 and not command[idx + 1].startswith("-"):
            model = command[idx + 1]
    state = attrs.get("State") or {}
    networks = (attrs.get("NetworkSettings") or {}).get("Networks") or {}
    ips = [net.get("IPAddress") for net in networks.values() if net.get("IPAddress")]
    labels = config.get("Labels") or {}
    name = (attrs.get("Name") or "").lstrip("/")
    return {
        "id": (attrs.get("Id") or "")[:12],
        "name": name,
        "role": role,
        "status": state.get("Status"),
        "running": bool(state.get("Running")),
        "started_at": state.get("StartedAt"),
        "exit_code": state.get("ExitCode"),
        "image": config.get("Image"),
        "model": model,
        "blocks": blocks,
        "public_name": _flag_value(command, "--public_name"),
        "env_node_index": env.get("NODE_INDEX"),
        "ips": ips,
        "announce": env.get("ANNOUNCE_IP") or _flag_value(command, "--announce_maddrs"),
        "network_mode": (attrs.get("HostConfig") or {}).get("NetworkMode"),
        "compose_project": labels.get("com.docker.compose.project"),
        "created_by_dashboard": labels.get(CREATED_LABEL) == "1",
        "gpu": bool((attrs.get("HostConfig") or {}).get("DeviceRequests")),
    }


def _env_dict(env: List[str]) -> Dict[str, str]:
    result = {}
    for item in env:
        key, _, value = item.partition("=")
        result[key] = value
    return result


def _flag_value(command: List[str], flag: str) -> Optional[str]:
    for i, arg in enumerate(command):
        if arg == flag and i + 1 < len(command):
            return command[i + 1]
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


def _replace_flag(command: List[str], flag: str, value: str) -> List[str]:
    result = list(command)
    for i, arg in enumerate(result):
        if arg == flag and i + 1 < len(result):
            result[i + 1] = value
        elif arg.startswith(flag + "="):
            result[i] = f"{flag}={value}"
    return result


def _drop_flag(command: List[str], flag: str) -> List[str]:
    result, skip = [], False
    for arg in command:
        if skip:
            skip = False
            continue
        if arg == flag:
            skip = True
            continue
        if arg.startswith(flag + "="):
            continue
        result.append(arg)
    return result


def _rewrite_maddr_port(command: List[str], flag: str, port: int) -> List[str]:
    value = _flag_value(command, flag)
    if value is None:
        return command
    return _replace_flag(command, flag, re.sub(r"/tcp/\d+", f"/tcp/{port}", value))


def _used_ports(nodes: List[Dict[str, Any]]) -> List[int]:
    ports = []
    for node in nodes:
        match = re.search(r"/tcp/(\d+)", node.get("announce") or "")
        if match:
            ports.append(int(match.group(1)))
    return ports


def _device_requests(raw: Optional[List[Dict[str, Any]]]):
    if not raw:
        return None
    from docker.types import DeviceRequest

    return [
        DeviceRequest(
            driver=item.get("Driver") or "",
            count=item.get("Count") or 0,
            device_ids=item.get("DeviceIDs") or None,
            capabilities=item.get("Capabilities") or None,
            options=item.get("Options") or None,
        )
        for item in raw
    ]

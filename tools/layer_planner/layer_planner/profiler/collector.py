"""Collect a complete planner profile from a local or SSH-reachable cluster.

Human input is intentionally small: the model directory, a list of node IPs
(or ``--local``), and the context length.  Everything else is discovered.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .calibration import CalibrationOptions, LayerCalibrator
from .gpu_specs import lookup_gpu_spec
from .model_profile import ModelProfileError, profile_model
from .node_probe import MARK_BEGIN, MARK_END
from .speed_profile import build_gpu_profiles

NODE_ID_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


class CollectorError(RuntimeError):
    pass


@dataclass(frozen=True)
class NodeTarget:
    id: str
    host: str
    user: str | None = None
    port: int = 22
    local: bool = False

    @property
    def ssh_destination(self) -> str:
        return f"{self.user}@{self.host}" if self.user else self.host


@dataclass
class _NodeRuntime:
    target: NodeTarget
    gpu_name: str = ""
    vram_mb: int = 0
    gpu_count: int = 0
    driver: str | None = None
    gpu_profile: str = ""
    remote_probe: str = ""
    network_pid: int | None = None
    local_process: subprocess.Popen | None = None


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


class Executor:
    def __init__(
        self,
        *,
        ssh_user: str | None = None,
        ssh_port: int = 22,
        ssh_key: str | None = None,
        ssh_timeout: float = 20.0,
        python: str = "python3",
        probe_path: Path | None = None,
    ) -> None:
        self.ssh_user = ssh_user
        self.ssh_port = ssh_port
        self.ssh_key = ssh_key
        self.ssh_timeout = ssh_timeout
        self.python = python
        self.probe_path = probe_path or Path(__file__).with_name("node_probe.py")

    def _ssh_base(self, target: NodeTarget) -> list[str]:
        destination = (
            f"{self.ssh_user}@{target.host}"
            if self.ssh_user and not target.user
            else target.ssh_destination
        )
        args = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"ConnectTimeout={int(self.ssh_timeout)}",
            "-p",
            str(target.port),
        ]
        if self.ssh_key:
            args.extend(["-i", self.ssh_key])
        args.append(destination)
        return args

    def run(
        self,
        target: NodeTarget,
        command: str,
        *,
        timeout: float = 120.0,
        input_text: str | None = None,
    ) -> CommandResult:
        if target.local:
            args = ["bash", "-lc", command]
        else:
            args = self._ssh_base(target) + [command]
        try:
            completed = subprocess.run(
                args,
                input=input_text,
                text=True,
                capture_output=True,
                timeout=timeout,
            )
            return CommandResult(completed.returncode, completed.stdout, completed.stderr)
        except subprocess.TimeoutExpired as exc:
            return CommandResult(124, str(exc.stdout or ""), str(exc.stderr or "timeout"))
        except OSError as exc:
            return CommandResult(127, "", f"{type(exc).__name__}: {exc}")

    def upload_probe(self, target: NodeTarget, remote_path: str) -> str:
        if target.local:
            return str(self.probe_path)
        content = self.probe_path.read_text(encoding="utf-8")
        result = self.run(
            target,
            f"cat > {shlex.quote(remote_path)}",
            timeout=60.0,
            input_text=content,
        )
        if result.returncode != 0:
            raise CollectorError(
                f"cannot upload probe to {target.host}: {result.stderr.strip()}"
            )
        return remote_path


def parse_marked_json(text: str) -> dict[str, Any]:
    start = text.rfind(MARK_BEGIN)
    if start < 0:
        raise CollectorError("probe output has no JSON begin marker")
    end = text.find(MARK_END, start + len(MARK_BEGIN))
    if end < 0:
        raise CollectorError("probe output has no JSON end marker")
    raw = text[start + len(MARK_BEGIN) : end].strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CollectorError(f"cannot parse probe JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise CollectorError("probe JSON is not an object")
    return value


def normalize_profile_name(gpu_name: str, vram_mb: int) -> str:
    slug = NODE_ID_RE.sub("_", gpu_name.lower()).strip("_")
    return f"{slug}_{vram_mb}mb"


def read_node_targets(
    path: str | Path,
    *,
    ssh_user: str | None,
    ssh_port: int,
) -> list[NodeTarget]:
    targets: list[NodeTarget] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        user = None
        destination = line
        if "@" in destination:
            user, destination = destination.split("@", 1)
        if ":" in destination and destination.count(":") == 1:
            host, maybe_port = destination.rsplit(":", 1)
            try:
                port = int(maybe_port)
            except ValueError:
                port = ssh_port
            if port > 0:
                destination = host
            else:
                port = ssh_port
        else:
            port = ssh_port
        host = destination
        node_id = host
        if not host:
            continue
        if any(existing.id == node_id for existing in targets):
            raise CollectorError(f"duplicate node id in {path}: {node_id}")
        targets.append(
            NodeTarget(
                id=node_id,
                host=host,
                user=user or ssh_user,
                port=port,
                local=False,
            )
        )
    if not targets:
        raise CollectorError(f"no nodes found in {path}")
    return targets


def _parse_gpu_bench(result: Mapping[str, Any]) -> dict[str, Any] | None:
    if not result.get("ok"):
        return None
    try:
        bandwidth = float(result["bandwidth_gbps"])
        tflops = float(result["fp16_tflops"])
    except (KeyError, TypeError, ValueError):
        return None
    if bandwidth <= 0 or tflops <= 0:
        return None
    return {
        "bandwidth_gbps": bandwidth,
        "fp16_tflops": tflops,
        "measured": True,
        "benchmark": dict(result),
    }


class Collector:
    def __init__(
        self,
        *,
        model_path: str | Path,
        targets: list[NodeTarget],
        context_length: int,
        dtype: str | None,
        model_name: str | None,
        bootstrap: str | None,
        dht_prefix: str,
        chain_port: int,
        dht_port: int,
        reserve_mb: int,
        workspace_mb: int,
        executor: Executor,
        gpu_bench_mode: str = "auto",
        docker_image: str | None = "bloombee:0.1.0-cu128",
        network_port: int = 32900,
        skip_network: bool = False,
        network_startup_sleep: float = 1.0,
        calibrate_speed: str = "auto",
        worker_model: str | None = None,
        source_dir: str | None = None,
        model_cache_mount: str | None = None,
        model_cache_target: str = "/opt/hf",
        calibration_chain_port: int = 32911,
        calibration_dht_port: int = 31361,
        calibration_steps: int = 12,
        calibration_warmup: int = 4,
        calibration_repeats: int = 2,
    ) -> None:
        self.model_path = Path(model_path)
        self.targets = targets
        self.context_length = context_length
        self.dtype = dtype
        self.model_name = model_name
        self.bootstrap = bootstrap
        self.dht_prefix = dht_prefix
        self.chain_port = chain_port
        self.dht_port = dht_port
        self.reserve_mb = reserve_mb
        self.workspace_mb = workspace_mb
        self.executor = executor
        self.gpu_bench_mode = gpu_bench_mode
        self.docker_image = docker_image
        self.network_port = network_port
        self.skip_network = skip_network
        self.network_startup_sleep = network_startup_sleep
        self.calibrate_speed = calibrate_speed
        self.worker_model = worker_model
        self.source_dir = source_dir
        self.model_cache_mount = model_cache_mount
        self.model_cache_target = model_cache_target
        self.calibration_chain_port = calibration_chain_port
        self.calibration_dht_port = calibration_dht_port
        self.calibration_steps = calibration_steps
        self.calibration_warmup = calibration_warmup
        self.calibration_repeats = calibration_repeats
        self.warnings: list[str] = []

    def _probe_command(self, target: NodeTarget, subcommand: str) -> str:
        remote = self._runtimes[target.id].remote_probe
        python = shlex.quote(self.executor.python)
        return f"{python} {shlex.quote(remote)} {subcommand}"

    def _gpu_bench_command(self, target: NodeTarget, mode: str) -> str | None:
        remote = self._runtimes[target.id].remote_probe
        python = shlex.quote(self.executor.python)
        if mode == "python":
            return f"{python} {shlex.quote(remote)} gpu-bench"
        if mode == "docker":
            if not self.docker_image:
                return None
            remote_q = shlex.quote(remote)
            image_q = shlex.quote(self.docker_image)
            return (
                f"docker run --rm --gpus all -v {remote_q}:/probe.py:ro "
                f"{image_q} python3 /probe.py gpu-bench"
            )
        return None

    def _collect_hardware(self) -> None:
        self._runtimes: dict[str, _NodeRuntime] = {
            target.id: _NodeRuntime(target=target) for target in self.targets
        }
        for target in self.targets:
            remote = f"/tmp/layer_planner_probe_{target.port}.py"
            try:
                self._runtimes[target.id].remote_probe = self.executor.upload_probe(
                    target, remote
                )
            except CollectorError as exc:
                raise CollectorError(str(exc)) from exc

        def collect_one(target: NodeTarget) -> tuple[NodeTarget, dict[str, Any]]:
            command = self._probe_command(target, "hardware")
            result = self.executor.run(target, command, timeout=60.0)
            if result.returncode != 0:
                raise CollectorError(
                    f"hardware probe failed on {target.host}: {result.stderr.strip() or result.stdout.strip()}"
                )
            return target, parse_marked_json(result.stdout)

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(self.targets))) as pool:
            futures = [pool.submit(collect_one, target) for target in self.targets]
            for future in concurrent.futures.as_completed(futures):
                target, payload = future.result()
                if not payload.get("ok"):
                    raise CollectorError(
                        f"hardware probe on {target.host}: {payload.get('error', 'unknown error')}"
                    )
                gpus = payload.get("gpus") or []
                if not isinstance(gpus, list) or not gpus:
                    raise CollectorError(f"no GPU reported by {target.host}")
                if len(gpus) > 1:
                    self.warnings.append(
                        f"{target.host} reports {len(gpus)} GPUs; planner uses the first one"
                    )
                gpu = gpus[0]
                runtime = self._runtimes[target.id]
                runtime.gpu_name = str(gpu["name"])
                runtime.vram_mb = int(gpu["vram_mb"])
                runtime.gpu_count = len(gpus)
                runtime.driver = payload.get("driver")
                runtime.gpu_profile = normalize_profile_name(
                    runtime.gpu_name, runtime.vram_mb
                )

    def _gpu_hardware(self) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[_NodeRuntime]] = {}
        for runtime in self._runtimes.values():
            groups.setdefault(runtime.gpu_profile, []).append(runtime)

        hardware: dict[str, dict[str, Any]] = {}
        for profile_name, runtimes in sorted(groups.items()):
            representative = runtimes[0]
            measured: dict[str, Any] | None = None
            if self.gpu_bench_mode != "none":
                modes = (
                    ["python", "docker"]
                    if self.gpu_bench_mode == "auto"
                    else [self.gpu_bench_mode]
                )
                for mode in modes:
                    command = self._gpu_bench_command(representative.target, mode)
                    if not command:
                        continue
                    result = self.executor.run(
                        representative.target, command, timeout=300.0
                    )
                    if result.returncode != 0:
                        continue
                    try:
                        payload = parse_marked_json(result.stdout)
                    except CollectorError:
                        continue
                    measured = _parse_gpu_bench(payload)
                    if measured is not None:
                        break
            if measured is None:
                spec = lookup_gpu_spec(representative.gpu_name)
                if spec is None:
                    raise CollectorError(
                        f"cannot determine bandwidth/TFLOPS for GPU "
                        f"{representative.gpu_name!r}; run gpu-bench or add it to gpu_specs.py"
                    )
                measured = {
                    "bandwidth_gbps": spec.bandwidth_gbps,
                    "fp16_tflops": spec.fp16_tflops,
                    "measured": False,
                    "fallback": spec.note,
                }
                self.warnings.append(
                    f"GPU benchmark unavailable for {representative.gpu_name}; "
                    "using spec-table bandwidth/TFLOPS"
                )
            hardware[profile_name] = {
                "name": representative.gpu_name,
                "bandwidth_gbps": measured["bandwidth_gbps"],
                "fp16_tflops": measured["fp16_tflops"],
                "measured": bool(measured["measured"]),
                "details": measured,
            }
        return hardware

    def _network(self) -> dict[str, Any]:
        if self.skip_network or len(self.targets) <= 1:
            return {
                "default_rtt_ms": 0.5,
                "default_bandwidth_bps": 1.0e9,
                "rtt_ms": {},
                "bandwidth_bps": {},
            }

        # Start the echo server on every node.
        for target in self.targets:
            runtime = self._runtimes[target.id]
            command = (
                f"nohup {self._probe_command(target, 'net-server')} "
                f"--host 0.0.0.0 --port {self.network_port} "
                f">/tmp/layer_planner_net_{self.network_port}.log 2>&1 < /dev/null & echo $!"
            )
            if target.local:
                runtime.local_process = subprocess.Popen(
                    [
                        self.executor.python,
                        runtime.remote_probe,
                        "net-server",
                        "--host",
                        "0.0.0.0",
                        "--port",
                        str(self.network_port),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                result = self.executor.run(target, command, timeout=30.0)
                if result.returncode != 0:
                    self.warnings.append(
                        f"cannot start network probe on {target.host}: {result.stderr.strip()}"
                    )
                    continue
                try:
                    runtime.network_pid = int(result.stdout.strip().splitlines()[-1])
                except (ValueError, IndexError):
                    self.warnings.append(
                        f"cannot capture network probe pid on {target.host}"
                    )
        time.sleep(self.network_startup_sleep)

        rtt: dict[str, float] = {}
        bandwidth: dict[str, float] = {}
        host_to_id = {target.host: target.id for target in self.targets}

        # One client per source node; targets are measured sequentially to
        # avoid turning the bandwidth measurement into an all-to-all storm.
        for source in self.targets:
            targets = [
                f"{target.host}:{self.network_port}"
                for target in self.targets
                if target.id != source.id
            ]
            if not targets:
                continue
            if source.local:
                command = " ".join(
                    [
                        shlex.quote(self.executor.python),
                        shlex.quote(self._runtimes[source.id].remote_probe),
                        "net-client",
                        "--targets",
                        *(shlex.quote(target) for target in targets),
                    ]
                )
            else:
                command = " ".join(
                    [
                        shlex.quote(self.executor.python),
                        shlex.quote(self._runtimes[source.id].remote_probe),
                        "net-client",
                        "--targets",
                        *(shlex.quote(target) for target in targets),
                    ]
                )
            result = self.executor.run(source, command, timeout=300.0)
            if result.returncode != 0:
                self.warnings.append(
                    f"network client failed on {source.host}: {result.stderr.strip()}"
                )
                continue
            try:
                payload = parse_marked_json(result.stdout)
            except CollectorError as exc:
                self.warnings.append(f"network client output on {source.host}: {exc}")
                continue
            for item in payload.get("results", []):
                target = str(item.get("target", ""))
                host = target.rpartition(":")[0]
                destination = host_to_id.get(host)
                if destination is None:
                    continue
                if item.get("ok"):
                    rtt[f"{source.id}->{destination}"] = float(item["rtt_ms"])
                    bandwidth[f"{source.id}->{destination}"] = float(
                        item["bandwidth_bps"]
                    )
                else:
                    self.warnings.append(
                        f"network probe {source.id}->{destination} failed: {item.get('error')}"
                    )

        # Stop the servers.
        for target in self.targets:
            runtime = self._runtimes[target.id]
            if runtime.local_process is not None:
                runtime.local_process.terminate()
                try:
                    runtime.local_process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    runtime.local_process.kill()
            elif runtime.network_pid is not None:
                self.executor.run(
                    target,
                    f"kill {runtime.network_pid} 2>/dev/null || true",
                    timeout=10.0,
                )

        return {
            "default_rtt_ms": 0.5,
            "default_bandwidth_bps": 1.0e9,
            "rtt_ms": rtt,
            "bandwidth_bps": bandwidth,
        }

    def _calibrate_speeds(
        self,
        gpu_profiles: dict[str, dict[str, Any]],
        model: Mapping[str, Any],
        hardware: Mapping[str, Mapping[str, Any]],
    ) -> None:
        if not self.docker_image:
            self.warnings.append("speed calibration skipped: no docker image configured")
            return
        groups: dict[str, list[_NodeRuntime]] = {}
        for runtime in self._runtimes.values():
            groups.setdefault(runtime.gpu_profile, []).append(runtime)
        for profile_name, runtimes in groups.items():
            representative = runtimes[0]
            worker_model = self.worker_model or str(model["name"])
            options = CalibrationOptions(
                image=self.docker_image,
                worker_model=worker_model,
                source_dir=self.source_dir,
                model_cache_mount=self.model_cache_mount,
                model_cache_target=self.model_cache_target,
                chain_port=self.calibration_chain_port,
                dht_port=self.calibration_dht_port,
                steps=self.calibration_steps,
                warmup=self.calibration_warmup,
                repeats=self.calibration_repeats,
            )
            try:
                calibrator = LayerCalibrator(
                    executor=self.executor,
                    probe_client_path=Path(__file__).with_name("chain_probe.py"),
                    target=representative.target,
                    model=model,
                    context_length=self.context_length,
                    options=options,
                )
                measured = calibrator.measure()
            except Exception as exc:
                self.warnings.append(
                    f"layer calibration failed for {representative.gpu_name}: "
                    f"{type(exc).__name__}: {exc}; using roofline"
                )
                continue
            profile = gpu_profiles[profile_name]
            profile["layer_ms"] = measured["layer_ms"]
            profile["stage_overhead_ms"] = measured["stage_overhead_ms"]
            profile["head_ms"] = measured["head_ms"]
            profile["source"] = "measured"
            profile["details"]["calibration"] = measured
            profile["details"]["head_source"] = "measured"
            # The current chain protocol only exercises embed on a token-input
            # first stage, which needs a downstream span. Keep the tiny embed
            # value as the roofline estimate; it is negligible versus a layer.
            profile["details"]["embed_source"] = "roofline"
            profile["details"]["weighted_bandwidth_gbps"] = hardware[
                profile_name
            ]["bandwidth_gbps"]
            profile["details"]["weighted_fp16_tflops"] = hardware[
                profile_name
            ]["fp16_tflops"]

    def collect(self) -> dict[str, Any]:
        self._collect_hardware()
        hardware = self._gpu_hardware()
        network = self._network()

        model = profile_model(
            self.model_path, dtype=self.dtype, model_name=self.model_name
        )
        gpu_profiles = build_gpu_profiles(
            model, hardware, context_length=self.context_length
        )
        if self.calibrate_speed != "off":
            self._calibrate_speeds(gpu_profiles, model, hardware)
        nodes = []
        for runtime in self._runtimes.values():
            nodes.append(
                {
                    "id": runtime.target.id,
                    "ip": runtime.target.host,
                    "vram_mb": runtime.vram_mb,
                    "gpu_profile": runtime.gpu_profile,
                    "reserve_mb": self.reserve_mb,
                    "workspace_mb": self.workspace_mb,
                    "chain_port": self.chain_port,
                    "dht_port": self.dht_port,
                }
            )
        return {
            "schema_version": 2,
            "model": model,
            "gpu_profiles": gpu_profiles,
            "cluster": {
                "bootstrap": self.bootstrap,
                "dht_prefix": self.dht_prefix,
                "chain_port": self.chain_port,
                "dht_port": self.dht_port,
                "nodes": nodes,
            },
            "network": network,
            # Context is workload data, but it is required to interpret the
            # measured layer times.  The planner may override sessions policy.
            "workload": {"context_length": self.context_length},
            "profile_metadata": {
                "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "model_path": str(self.model_path),
                "model_name": model["name"],
                "context_length": self.context_length,
                "dtype": self.dtype,
                "warnings": list(self.warnings),
                "gpu_hardware": hardware,
                "network_measured": bool(network["rtt_ms"]),
            },
        }


def collect_profile(
    *,
    model_path: str | Path,
    nodes_path: str | Path | None,
    local: bool,
    context_length: int,
    dtype: str | None,
    model_name: str | None,
    bootstrap: str | None,
    dht_prefix: str,
    chain_port: int,
    dht_port: int,
    reserve_mb: int,
    workspace_mb: int,
    ssh_user: str | None,
    ssh_port: int,
    ssh_key: str | None,
    ssh_timeout: float,
    python: str,
    gpu_bench_mode: str,
    docker_image: str | None,
    network_port: int,
    skip_network: bool,
    network_startup_sleep: float,
    calibrate_speed: str = "auto",
    worker_model: str | None = None,
    source_dir: str | None = None,
    model_cache_mount: str | None = "/srv/hf",
    model_cache_target: str = "/opt/hf",
    calibration_chain_port: int = 32911,
    calibration_dht_port: int = 31361,
    calibration_steps: int = 12,
    calibration_warmup: int = 4,
    calibration_repeats: int = 2,
) -> dict[str, Any]:
    probe_path = Path(__file__).with_name("node_probe.py")
    executor = Executor(
        ssh_user=ssh_user,
        ssh_port=ssh_port,
        ssh_key=ssh_key,
        ssh_timeout=ssh_timeout,
        python=python,
        probe_path=probe_path,
    )
    if local:
        if nodes_path:
            raise CollectorError("use either --nodes or --local, not both")
        targets = [NodeTarget(id="local", host="127.0.0.1", local=True)]
    else:
        if not nodes_path:
            raise CollectorError("either --nodes FILE or --local is required")
        targets = read_node_targets(
            nodes_path, ssh_user=ssh_user, ssh_port=ssh_port
        )
    collector = Collector(
        model_path=model_path,
        targets=targets,
        context_length=context_length,
        dtype=dtype,
        model_name=model_name,
        bootstrap=bootstrap,
        dht_prefix=dht_prefix,
        chain_port=chain_port,
        dht_port=dht_port,
        reserve_mb=reserve_mb,
        workspace_mb=workspace_mb,
        executor=executor,
        gpu_bench_mode=gpu_bench_mode,
        docker_image=docker_image,
        network_port=network_port,
        skip_network=skip_network,
        network_startup_sleep=network_startup_sleep,
        calibrate_speed=calibrate_speed,
        worker_model=worker_model,
        source_dir=source_dir,
        model_cache_mount=model_cache_mount,
        model_cache_target=model_cache_target,
        calibration_chain_port=calibration_chain_port,
        calibration_dht_port=calibration_dht_port,
        calibration_steps=calibration_steps,
        calibration_warmup=calibration_warmup,
        calibration_repeats=calibration_repeats,
    )
    return collector.collect()


__all__ = [
    "Collector",
    "CollectorError",
    "NodeTarget",
    "collect_profile",
    "normalize_profile_name",
    "parse_marked_json",
    "read_node_targets",
]

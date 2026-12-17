"""Optional fast-chain layer calibration.

Starts temporary one/two-layer workers in the BloomBee image and measures the
hidden-state round trip through the chain protocol.  The fixed per-stage cost
and marginal per-layer cost are recovered from one-layer and two-layer spans;
no roofline is used for the layer itself.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from .node_probe import MARK_BEGIN, MARK_END

if TYPE_CHECKING:
    from .collector import Executor, NodeTarget

DOCKER_NAME_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


class CalibrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class CalibrationOptions:
    image: str
    worker_model: str
    source_dir: str | None
    model_cache_mount: str | None
    model_cache_target: str
    chain_port: int
    dht_port: int
    steps: int = 12
    warmup: int = 4
    repeats: int = 2
    startup_timeout: float = 180.0


def _clean_name(value: str) -> str:
    return DOCKER_NAME_RE.sub("_", value)[:80]


def _marked_json(text: str) -> dict[str, Any]:
    start = text.rfind(MARK_BEGIN)
    if start < 0:
        raise CalibrationError("probe output has no JSON begin marker")
    end = text.find(MARK_END, start + len(MARK_BEGIN))
    if end < 0:
        raise CalibrationError("probe output has no JSON end marker")
    try:
        value = json.loads(text[start + len(MARK_BEGIN) : end].strip())
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"bad probe JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise CalibrationError("probe JSON is not an object")
    return value


def _internal_run(kinds: Sequence[str], kind: str, length: int) -> int | None:
    for index in range(1, len(kinds) - length):
        if all(value == kind for value in kinds[index : index + length]):
            return index
    return None


def _span_plan(layers: Sequence[Mapping[str, Any]]) -> tuple[str, int, list[tuple[int, int]], dict[str, Any]]:
    """Choose internal spans.

    Preferred: four/five-layer spans matching a real multi-layer stage.  This
    measures the marginal cost in a graph close to the production stage, not
    in a one-layer toy graph.  Small models without a five-layer run fall back
    to the one/two-layer pair.
    """

    if len(layers) < 4:
        raise CalibrationError("calibration needs at least four layers")
    kinds = [str(layer["kind"]) for layer in layers]
    unique = sorted(set(kinds))
    if len(unique) > 2:
        raise CalibrationError(
            f"calibration supports at most two layer kinds, got {unique}"
        )

    if len(unique) == 1:
        kind = unique[0]
        run = _internal_run(kinds, kind, 5)
        if run is not None:
            return "one_long", run, [(run, run + 4), (run, run +5)], {"kind_a": kind}
        run = _internal_run(kinds, kind, 2)
        if run is not None:
            return "one_short", run, [(run, run + 1), (run, run + 2)], {"kind_a": kind}
        raise CalibrationError("no suitable internal same-kind span")

    # Two kinds: a five-layer run of one kind plus a five-layer span with
    # exactly one layer of the other kind.  This gives fixed, t_a, t_b.
    for kind_a in unique:
        kind_b = next(kind for kind in unique if kind != kind_a)
        run = _internal_run(kinds, kind_a, 5)
        if run is None:
            continue
        for index in range(1, len(kinds) - 5):
            window = kinds[index : index + 5]
            if window.count(kind_b) == 1 and window.count(kind_a) == 4:
                return (
                    "two_long",
                    index,
                    [(run, run + 4), (run, run + 5), (index, index + 5)],
                    {"kind_a": kind_a, "kind_b": kind_b},
                )
    # Fallback to the smallest valid cross-kind pair.
    for index in range(1, len(layers) - 2):
        a = kinds[index]
        b = kinds[index + 1]
        if a != b:
            return (
                "two_short",
                index,
                [(index, index + 1), (index + 1, index + 2), (index, index + 2)],
                {"kind_a": a, "kind_b": b},
            )
    raise CalibrationError("could not find a suitable internal layer pair")


class LayerCalibrator:
    def __init__(
        self,
        *,
        executor: Executor,
        probe_client_path: Path,
        target: NodeTarget,
        model: Mapping[str, Any],
        context_length: int,
        options: CalibrationOptions,
    ) -> None:
        self.executor = executor
        self.probe_client_path = probe_client_path
        self.target = target
        self.model = model
        self.context_length = context_length
        self.options = options
        self.container_counter = 0

    def _start_worker(
        self,
        start: int,
        end: int,
        name: str,
        *,
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        opts = self.options
        max_len = self.context_length + opts.warmup + opts.steps + 16
        env = [
            "-e", "BLOOMBEE_SKIP_VERSION_CHECK=1",
            "-e", "BLOOMBEE_MONOLITHIC=1",
            "-e", "BLOOMBEE_FAST_ONLY=1",
            "-e", f"BLOOMBEE_CHAIN_LISTEN=0.0.0.0:{opts.chain_port}",
            "-e", "BLOOMBEE_CHAIN_BATCH=1",
            "-e", "BLOOMBEE_MONO_SESSIONS=2",
            "-e", "BLOOMBEE_SAMPLING=0",
        ]
        for key, value in (extra_env or {}).items():
            env.extend(["-e", f"{key}={value}"])
        mounts = [
            "-v", f"{self.probe_client_path}:/probe_client.py:ro",
        ]
        if opts.source_dir:
            mounts.extend(
                ["-v", f"{opts.source_dir}:/usr/local/lib/python3.11/site-packages/bloombee:ro"]
            )
        if opts.model_cache_mount:
            mounts.extend(["-v", f"{opts.model_cache_mount}:{opts.model_cache_target}"])
        command = [
            "docker", "run", "-d", "--name", name,
            "--gpus", "all", "--network", "host", "--ipc=host",
            *env, *mounts, opts.image,
            "python", "-m", "bloombee.cli.run_server", opts.worker_model,
            "--new_swarm",
            "--dht_prefix", name.replace("-", ""),
            "--block_indices", f"{start}:{end}",
            "--identity_path", f"{opts.model_cache_target}/{name}.id",
            "--host_maddrs", f"/ip4/0.0.0.0/tcp/{opts.dht_port}",
            "--announce_maddrs", f"/ip4/127.0.0.1/tcp/{opts.dht_port}",
            "--cache_dir", f"{opts.model_cache_target}/bloombee",
            "--torch_dtype", "float16",
            "--batch_size", "1",
            "--num_handlers", "2",
            "--inference_max_length", str(max_len),
        ]
        result = self.executor.run(
            self.target, " ".join(_shell_quote(part) for part in command), timeout=60.0
        )
        if result.returncode != 0:
            raise CalibrationError(
                f"cannot start calibration worker on {self.target.host}: "
                f"{result.stderr.strip() or result.stdout.strip()}"
            )

    def _wait_listening(self, name: str) -> None:
        deadline = time.monotonic() + self.options.startup_timeout
        while time.monotonic() < deadline:
            result = self.executor.run(
                self.target, f"docker logs {name} 2>&1 | tail -120", timeout=20.0
            )
            text = result.stdout + result.stderr
            if "[CHAIN] listening" in text:
                return
            if "Traceback (most recent call last)" in text or "ERROR" in text:
                # Keep polling: some warnings are harmless, but if the container
                # exits we fail on the next status check.
                pass
            status = self.executor.run(
                self.target,
                f"docker inspect -f '{{{{.State.Running}}}}' {name} 2>/dev/null",
                timeout=10.0,
            )
            if status.returncode != 0 or status.stdout.strip() != "true":
                raise CalibrationError(f"calibration worker {name} exited before listening")
            time.sleep(1.0)
        raise CalibrationError(f"calibration worker {name} did not start listening")

    def _measure_span(
        self,
        start: int,
        end: int,
        *,
        step_kind: str = "H",
        extra_env: Mapping[str, str] | None = None,
    ) -> float:
        self.container_counter += 1
        name = _clean_name(f"lpcal-{self.target.id}-{start}-{end}-{self.container_counter}")
        try:
            self._start_worker(start, end, name, extra_env=extra_env)
            self._wait_listening(name)
            prefill = max(0, self.context_length - 1)
            command = [
                "docker", "exec", name,
                "python3", "/probe_client.py",
                "--host", "127.0.0.1",
                "--port", str(self.options.chain_port),
                "--hidden", str(self.model["hidden_size"]),
                "--prefill", str(prefill),
                "--warmup", str(self.options.warmup),
                "--steps", str(self.options.steps),
                "--step-kind", step_kind,
            ]
            medians = []
            for _ in range(max(1, self.options.repeats)):
                result = self.executor.run(
                    self.target,
                    " ".join(_shell_quote(part) for part in command),
                    timeout=600.0,
                )
                if result.returncode != 0:
                    raise CalibrationError(
                        f"chain probe failed on {self.target.host}: "
                        f"{result.stderr.strip() or result.stdout.strip()}"
                    )
                payload = _marked_json(result.stdout)
                if not payload.get("ok"):
                    raise CalibrationError(
                        f"chain probe on {self.target.host}: {payload.get('error', 'unknown error')}"
                    )
                medians.append(float(payload["median_ms"]))
            return float(sorted(medians)[len(medians) // 2])
        finally:
            self.executor.run(self.target, f"docker rm -f {name} 2>/dev/null || true", timeout=30.0)

    def measure(self) -> dict[str, Any]:
        layers = list(self.model["layers"])
        method, index, spans, kinds = _span_plan(layers)
        values = {}
        for start, end in spans:
            values[(start, end)] = self._measure_span(start, end)
        if method == "one_long":
            a4 = values[spans[0]]
            a5 = values[spans[1]]
            fixed = 5.0 * a4 - 4.0 * a5
            kind_ms = {kinds["kind_a"]: a5 - a4}
        elif method == "one_short":
            t1 = values[spans[0]]
            t2 = values[spans[1]]
            fixed = 2.0 * t1 - t2
            kind_ms = {kinds["kind_a"]: t2 - t1}
        elif method == "two_long":
            a4 = values[spans[0]]
            a5 = values[spans[1]]
            b5 = values[spans[2]]
            fixed = 5.0 * a4 - 4.0 * a5
            kind_ms = {
                kinds["kind_a"]: a5 - a4,
                kinds["kind_b"]: b5 - a4,
            }
        else:
            ta = values[spans[0]]
            tb = values[spans[1]]
            tab = values[spans[2]]
            fixed = ta + tb - tab
            kind_ms = {
                kinds["kind_a"]: ta - fixed,
                kinds["kind_b"]: tb - fixed,
            }
        if fixed < 0 or any(value <= 0 for value in kind_ms.values()):
            raise CalibrationError(
                f"unstable layer calibration (fixed={fixed}, layer_ms={kind_ms})"
            )
        last = len(layers) - 1
        head_ms = self._measure_span(last, last + 1, step_kind="H")
        no_head_ms = self._measure_span(
            last,
            last + 1,
            step_kind="H",
            extra_env={"BLOOMBEE_HEAD_ON_EDGE": "1"},
        )
        head_compute_ms = head_ms - no_head_ms
        if head_compute_ms <= 0:
            raise CalibrationError(
                f"unstable head calibration (head={head_compute_ms})"
            )
        return {
            "layer_ms": kind_ms,
            "stage_overhead_ms": max(0.0, fixed),
            "head_ms": head_compute_ms,
            "index": index,
            "spans_ms": {
                **{f"{a}:{b}": value for (a, b), value in values.items()},
                "head": head_ms,
                "headless": no_head_ms,
            },
        }


def _shell_quote(value: str) -> str:
    import shlex

    return shlex.quote(value)

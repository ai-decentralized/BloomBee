"""Build planner GPU speed profiles from model structure and GPU measurements."""

from __future__ import annotations

from typing import Any, Mapping


def _average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_gpu_profiles(
    model: Mapping[str, Any],
    hardware_by_profile: Mapping[str, Mapping[str, Any]],
    *,
    context_length: int,
) -> dict[str, dict[str, Any]]:
    """Return ``gpu_profiles`` in the planner's input schema.

    The layer time is a memory-bandwidth roofline at B=1: reading the layer
    weights plus the KV tokens it attends to.  Sliding layers use the smaller
    window.  The output/projection is treated as a max(read, compute) matmul.
    This is deliberately labelled as a roofline, not as a measured per-layer
    kernel time.
    """

    dtype_bytes = float(model.get("dtype_bytes", 2))
    hidden = int(model["hidden_size"])
    layers = list(model["layers"])
    metadata = dict(model.get("metadata", {}))
    head_matrix_bytes = float(metadata.get("head_matrix_bytes", model.get("head_weight_bytes", 0)))
    head_params = head_matrix_bytes / dtype_bytes
    # Maybe one head matrix per token.  This is the compute part of the head.
    head_flops = 2.0 * head_params

    result: dict[str, dict[str, Any]] = {}
    for profile_name, hardware in hardware_by_profile.items():
        bandwidth_gbps = float(hardware["bandwidth_gbps"])
        fp16_tflops = float(hardware["fp16_tflops"])
        if bandwidth_gbps <= 0 or fp16_tflops <= 0:
            raise ValueError(f"invalid GPU hardware numbers for {profile_name!r}")
        bandwidth_bps = bandwidth_gbps * 1e9

        by_kind: dict[str, list[Mapping[str, Any]]] = {}
        for layer in layers:
            by_kind.setdefault(str(layer["kind"]), []).append(layer)

        layer_ms: dict[str, float] = {}
        for kind, kind_layers in sorted(by_kind.items()):
            times = []
            for layer in kind_layers:
                kv = int(layer["kv_bytes_per_token"])
                window = layer.get("sliding_window")
                if window is None:
                    read_tokens = context_length
                else:
                    read_tokens = min(context_length, int(window))
                # Decode at B=1 reads the weights and the visible KV.
                byt = float(layer["weight_bytes"]) + float(kv) * read_tokens
                times.append(1000.0 * byt / bandwidth_bps)
            layer_ms[kind] = _average(times)

        embed_read = hidden * dtype_bytes
        embed_ms = 1000.0 * embed_read / bandwidth_bps
        compute_head_ms = 1000.0 * head_flops / (fp16_tflops * 1e12)
        memory_head_ms = 1000.0 * head_matrix_bytes / bandwidth_bps
        head_ms = max(compute_head_ms, memory_head_ms)

        result[profile_name] = {
            "context_length": context_length,
            "source": (
                "roofline_gpu_measured"
                if hardware.get("measured")
                else "roofline_gpu_spec"
            ),
            "layer_ms": layer_ms,
            "embed_ms": embed_ms,
            "head_ms": head_ms,
            "stage_overhead_ms": 0.0,
            "details": {
                "gpu_name": hardware.get("name"),
                "memory_bandwidth_gbps": bandwidth_gbps,
                "fp16_tflops": fp16_tflops,
                "bandwidth_measured": bool(hardware.get("measured")),
                "head_compute_ms": compute_head_ms,
                "head_memory_ms": memory_head_ms,
                "read_context_tokens": context_length,
            },
        }
    return result

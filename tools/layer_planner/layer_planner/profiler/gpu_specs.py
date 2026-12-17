"""Small fallback database for GPUs when a microbenchmark is unavailable.

The values are dense-FP16 / theoretical-memory-bandwidth approximations.  They
are only a fallback: if the profiler can run the short GPU microbenchmark, the
measured numbers win and the output records that fact.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPUSpec:
    bandwidth_gbps: float
    fp16_tflops: float
    note: str = "vendor/roofline approximation"


# Longest matching substring wins, so "4060 Ti" is checked before "4060".
_SPECS: tuple[tuple[str, GPUSpec], ...] = (
    ("rtx 5090", GPUSpec(1792.0, 209.0, "dual-die RTX 5090")),
    ("rtx 5080", GPUSpec(960.0, 112.0, "RTX 5080")),
    ("rtx 5070 ti", GPUSpec(896.0, 88.0, "RTX 5070 Ti")),
    ("rtx 5070", GPUSpec(672.0, 62.0, "RTX 5070")),
    ("rtx 4090", GPUSpec(1008.0, 82.6, "RTX 4090")),
    ("rtx 4080 super", GPUSpec(736.0, 52.2, "RTX 4080 Super")),
    ("rtx 4080", GPUSpec(716.0, 49.7, "RTX 4080")),
    ("rtx 4070 ti super", GPUSpec(672.0, 44.1, "RTX 4070 Ti Super")),
    ("rtx 4070 ti", GPUSpec(504.0, 40.1, "RTX 4070 Ti")),
    ("rtx 4070 super", GPUSpec(504.0, 35.5, "RTX 4070 Super")),
    ("rtx 4070", GPUSpec(504.0, 29.1, "RTX 4070")),
    ("rtx 4060 ti", GPUSpec(288.0, 22.1, "RTX 4060 Ti")),
    ("rtx 4060", GPUSpec(272.0, 15.1, "RTX 4060")),
    ("rtx 3090 ti", GPUSpec(1008.0, 40.0, "RTX 3090 Ti")),
    ("rtx 3090", GPUSpec(936.0, 35.6, "RTX 3090")),
    ("rtx 3080 ti", GPUSpec(912.0, 34.1, "RTX 3080 Ti")),
    ("rtx 3080", GPUSpec(760.0, 29.8, "RTX 3080")),
    ("rtx 3070 ti", GPUSpec(608.0, 21.7, "RTX 3070 Ti")),
    ("rtx 3070", GPUSpec(448.0, 20.3, "RTX 3070")),
    ("rtx 3060 ti", GPUSpec(448.0, 16.2, "RTX 3060 Ti")),
    ("rtx 3060", GPUSpec(360.0, 12.7, "RTX 3060")),
    ("gtx 1660 ti", GPUSpec(336.0, 10.9, "GTX 1660 Ti")),
    ("gtx 1660 super", GPUSpec(336.0, 10.5, "GTX 1660 Super")),
    ("gtx 1660", GPUSpec(192.0, 9.8, "GTX 1660")),
    ("gtx 1650", GPUSpec(128.0, 6.3, "GTX 1650")),
    ("h100", GPUSpec(3350.0, 989.0, "H100 SXM, dense tensor")),
    ("h200", GPUSpec(4800.0, 989.0, "H200 SXM")),
    ("a100 80", GPUSpec(2039.0, 312.0, "A100 80GB")),
    ("a100", GPUSpec(1555.0, 312.0, "A100 40GB")),
    ("l40s", GPUSpec(864.0, 181.0, "L40S")),
    ("l40", GPUSpec(864.0, 181.0, "L40")),
    ("l4", GPUSpec(300.0, 121.0, "L4")),
    ("a10g", GPUSpec(600.0, 125.0, "A10G")),
    ("a10", GPUSpec(600.0, 125.0, "A10")),
)


def lookup_gpu_spec(name: str) -> GPUSpec | None:
    normalized = " ".join(name.lower().split())
    for needle, spec in _SPECS:
        if needle in normalized:
            return spec
    return None

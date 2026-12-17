from __future__ import annotations

import json
import struct
import tempfile
import threading
import unittest
from pathlib import Path

from layer_planner.profiler.calibration import _span_plan
from layer_planner.profiler.collector import (
    normalize_profile_name,
    parse_marked_json,
    read_node_targets,
)
from layer_planner.profiler.model_profile import profile_model
from layer_planner.profiler.node_probe import (
    MARK_BEGIN,
    MARK_END,
    _EchoHandler,
    _ThreadingTCPServer,
    measure_target,
)
from layer_planner.profiler.speed_profile import build_gpu_profiles


def write_safetensors(path: Path, tensors: dict[str, tuple[str, bytes]]) -> None:
    header = {}
    data = bytearray()
    for name, (dtype, payload) in tensors.items():
        start = len(data)
        data.extend(payload)
        header[name] = {
            "dtype": dtype,
            "shape": [len(payload)],
            "data_offsets": [start, len(data)],
        }
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + bytes(data))


def write_config(directory: Path, config: dict) -> None:
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")


class ModelProfileTests(unittest.TestCase):
    def test_gemma4_profile_extracts_tied_head_and_query_head_kv(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            root = Path(raw_dir)
            tensors = {
                "model.language_model.embed_tokens.weight": ("BF16", b"E" * 1000),
                "model.language_model.norm.weight": ("BF16", b"N" * 20),
            }
            for index in range(4):
                tensors[f"model.language_model.layers.{index}.self_attn.q_proj.weight"] = (
                    "BF16",
                    bytes([index + 1]) * (100 + index),
                )
            write_safetensors(root / "model.safetensors", tensors)
            write_config(
                root,
                {
                    "model_type": "gemma4",
                    "text_config": {
                        "num_hidden_layers": 4,
                        "hidden_size": 16,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "head_dim": 8,
                        "global_head_dim": 16,
                        "sliding_window": 4,
                        "layer_types": [
                            "sliding_attention",
                            "sliding_attention",
                            "full_attention",
                            "full_attention",
                        ],
                        "tie_word_embeddings": True,
                        "torch_dtype": "bfloat16",
                    },
                },
            )
            model = profile_model(root, dtype="float16")
            self.assertEqual(len(model["layers"]), 4)
            self.assertEqual(
                [layer["kind"] for layer in model["layers"]],
                ["sliding", "sliding", "full", "full"],
            )
            # Gemma's BloomBee cache allocates query heads, not KV heads.
            self.assertEqual(model["layers"][0]["kv_bytes_per_token"], 2 * 4 * 8 * 2)
            self.assertEqual(model["layers"][2]["kv_bytes_per_token"], 2 * 4 * 16 * 2)
            self.assertEqual(model["layers"][0]["sliding_window"], 4)
            self.assertIsNone(model["layers"][2]["sliding_window"])
            self.assertEqual(model["embed_weight_bytes"], 1000)
            self.assertEqual(model["head_weight_bytes"], 1000 + 20)
            self.assertEqual(model["metadata"]["head_matrix_bytes"], 1000)
            self.assertEqual(model["metadata"]["norm_bytes"], 20)
            self.assertTrue(model["tied_embeddings"])
            self.assertEqual(
                [layer["weight_bytes"] for layer in model["layers"]],
                [100, 101, 102, 103],
            )

    def test_qwen_profile_uses_kv_heads(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            root = Path(raw_dir)
            tensors = {
                "model.embed_tokens.weight": ("BF16", b"E" * 500),
                "model.norm.weight": ("BF16", b"N" * 10),
                "lm_head.weight": ("BF16", b"L" * 500),
                "model.layers.0.self_attn.q_proj.weight": ("BF16", b"a" * 100),
                "model.layers.1.self_attn.q_proj.weight": ("BF16", b"b" * 110),
            }
            write_safetensors(root / "model.safetensors", tensors)
            write_config(
                root,
                {
                    "model_type": "qwen3",
                    "num_hidden_layers": 2,
                    "hidden_size": 16,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "tie_word_embeddings": True,
                    "torch_dtype": "bfloat16",
                },
            )
            model = profile_model(root, dtype="float16")
            self.assertEqual([x["kind"] for x in model["layers"]], ["full", "full"])
            self.assertEqual(model["layers"][0]["kv_bytes_per_token"], 2 * 2 * 8 * 2)
            self.assertEqual(model["head_weight_bytes"], 500 + 10)
            self.assertEqual(model["metadata"]["total_weight_bytes"], 100 + 110 + 500 + 500 + 10)


class CalibrationPlanTests(unittest.TestCase):
    def test_two_kind_plan_uses_three_internal_spans(self) -> None:
        layers = [{"kind": "sliding"}]*5 + [{"kind": "full"}] + [{"kind": "sliding"}] * 4
        method, index, spans, kinds = _span_plan(layers)
        self.assertEqual(method, "two_short")
        self.assertEqual(index, 4)
        self.assertEqual(kinds, {"kind_a": "sliding", "kind_b": "full"})
        self.assertEqual(spans, [(4, 5), (5, 6), (4, 6)])

    def test_one_kind_plan_uses_two_spans(self) -> None:
        layers = [{"kind": "full"} for _ in range(6)]
        method, index, spans, kinds = _span_plan(layers)
        self.assertEqual(method, "one_short")
        self.assertEqual(index, 1)
        self.assertEqual(kinds, {"kind_a": "full"})
        self.assertEqual(spans, [(1, 2), (1, 3)])

    def test_long_stage_spans_are_preferred(self) -> None:
        layers = (
            [{"kind": "sliding"}] * 6
            + [{"kind": "full"}]
            + [{"kind": "sliding"}] * 10
        )
        method, _, spans, kinds = _span_plan(layers)
        self.assertEqual(method, "two_long")
        self.assertEqual(kinds, {"kind_a": "sliding", "kind_b": "full"})
        self.assertEqual(spans, [(1, 5), (1, 6), (2, 7)])


class SpeedProfileTests(unittest.TestCase):
    def test_build_gpu_profiles_uses_sliding_window_and_head_roofline(self) -> None:
        model = {
            "hidden_size": 100,
            "dtype_bytes": 2,
            "head_weight_bytes": 1000,
            "metadata": {"head_matrix_bytes": 1000},
            "layers": [
                {"kind": "sliding", "weight_bytes": 1000, "kv_bytes_per_token": 10,
                 "sliding_window": 4},
                {"kind": "full", "weight_bytes": 2000, "kv_bytes_per_token": 10,
                 "sliding_window": None},
            ],
        }
        profiles = build_gpu_profiles(
            model,
            {"gpu": {"name": "test", "bandwidth_gbps": 1.0,
                     "fp16_tflops": 1.0, "measured": True}},
            context_length=100,
        )
        profile = profiles["gpu"]
        self.assertEqual(profile["source"], "roofline_gpu_measured")
        self.assertAlmostEqual(profile["layer_ms"]["sliding"], 0.00104)
        self.assertAlmostEqual(profile["layer_ms"]["full"], 0.003)
        self.assertEqual(profile["context_length"], 100)
        self.assertEqual(profile["stage_overhead_ms"], 0.0)


class ProbeTests(unittest.TestCase):
    def test_marker_json_and_profile_slug(self) -> None:
        payload = parse_marked_json(
            f"login banner\n{MARK_BEGIN}\n{{\"ok\": true}}\n{MARK_END}\n"
        )
        self.assertEqual(payload, {"ok": True})
        self.assertEqual(
            normalize_profile_name("NVIDIA GeForce RTX 4060 Ti", 8192),
            "nvidia_geforce_rtx_4060_ti_8192mb",
        )

    def test_read_node_targets(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            path = Path(raw_dir) / "nodes.txt"
            path.write_text("# comment\n10.0.0.1\nuser@10.0.0.2\n10.0.0.3:2222\n", encoding="utf-8")
            targets = read_node_targets(path, ssh_user=None, ssh_port=22)
            self.assertEqual([target.id for target in targets], ["10.0.0.1", "10.0.0.2", "10.0.0.3"])
            self.assertEqual(targets[1].user, "user")
            self.assertEqual(targets[2].port, 2222)

    def test_tcp_probe_measures_positive_rtt_and_bandwidth(self) -> None:
        server = _ThreadingTCPServer(("127.0.0.1", 0), _EchoHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = measure_target("127.0.0.1", port, rounds=3, bandwidth_rounds=1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        self.assertTrue(result["ok"], result)
        self.assertGreater(result["rtt_ms"], 0)
        self.assertGreater(result["bandwidth_bps"], 0)


if __name__ == "__main__":
    unittest.main()

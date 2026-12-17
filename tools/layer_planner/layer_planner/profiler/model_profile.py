"""Model profiling without torch or transformers.

The collector reads the Hugging Face config and the safetensors headers.  It
never loads tensor payloads: data_offsets are enough to obtain exact per-layer
weight bytes.  Model-family quirks are limited to the KV-cache allocation
(BloomBee's Gemma-4 path uses query heads, most GQA models use KV heads) and
the mapping of layer_types to the planner's layer kinds.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

LAYER_PATTERNS = (
    re.compile(r"(?:^|\.)layers\.(\d+)\."),
    re.compile(r"(?:^|\.)h\.(\d+)\."),
)
EMBED_SUFFIXES = (
    "embed_tokens.weight",
    "wte.weight",
    "tok_embeddings.weight",
    "word_embeddings.weight",
)
HEAD_SUFFIXES = ("lm_head.weight", "output.weight", "score.weight")
NORM_SUFFIXES = (
    ".norm.weight",
    ".ln_f.weight",
    ".final_layer_norm.weight",
    ".final_norm.weight",
)
DTYPE_BYTES = {
    "float64": 8,
    "float32": 4,
    "float": 4,
    "bfloat16": 2,
    "float16": 2,
    "half": 2,
    "int8": 1,
    "uint8": 1,
    "int4": 0.5,
    "uint4": 0.5,
    "bool": 1,
}
MAX_SAFETENSORS_HEADER = 512 * 1024 * 1024


class ModelProfileError(ValueError):
    pass


@dataclass(frozen=True)
class TensorInfo:
    name: str
    bytes: int
    dtype: str
    shard: str


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelProfileError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelProfileError(f"{path} is not a JSON object")
    return data


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                raise ModelProfileError(f"{path} is too short to be a safetensors file")
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER:
                raise ModelProfileError(f"{path}: implausible safetensors header length")
            raw_header = fh.read(header_len)
    except OSError as exc:
        raise ModelProfileError(f"cannot read {path}: {exc}") from exc
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelProfileError(f"{path}: malformed safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise ModelProfileError(f"{path}: safetensors header is not an object")
    return header


def _shard_paths(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = _read_json(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ModelProfileError(f"{index_path}: missing weight_map")
        names = sorted({str(value) for value in weight_map.values()})
        shards = [model_dir / name for name in names]
        missing = [str(path) for path in shards if not path.exists()]
        if missing:
            raise ModelProfileError("missing safetensors shard(s): " + ", ".join(missing))
        return shards
    shards = sorted(
        path
        for path in model_dir.glob("*.safetensors")
        if path.is_file() and not path.name.endswith(".index.json")
    )
    if not shards:
        raise ModelProfileError(
            f"{model_dir}: no .safetensors files (index or single-file shard) found"
        )
    return shards


def _tensor_inventory(model_dir: Path) -> tuple[dict[str, TensorInfo], list[Path]]:
    shards = _shard_paths(model_dir)
    inventory: dict[str, TensorInfo] = {}
    for shard in shards:
        header = _read_safetensors_header(shard)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                raise ModelProfileError(f"{shard}: malformed tensor entry {name!r}")
            offsets = meta.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ModelProfileError(f"{shard}: tensor {name!r} has no data_offsets")
            nbytes = int(offsets[1]) - int(offsets[0])
            if nbytes < 0:
                raise ModelProfileError(f"{shard}: tensor {name!r} has negative size")
            dtype = str(meta.get("dtype", ""))
            if name in inventory:
                existing = inventory[name]
                # Duplicate keys are valid only if they refer to the same tensor
                # (some checkpoints have aliases); a different size is an error.
                if existing.bytes != nbytes or existing.dtype != dtype:
                    raise ModelProfileError(
                        f"duplicate tensor {name!r} with conflicting metadata"
                    )
                continue
            inventory[name] = TensorInfo(
                name=name,
                bytes=nbytes,
                dtype=dtype,
                shard=str(shard),
            )
    return inventory, shards


def _layer_index(name: str) -> int | None:
    for pattern in LAYER_PATTERNS:
        match = pattern.search(name)
        if match:
            return int(match.group(1))
    return None


def _find_tensor(
    inventory: Mapping[str, TensorInfo],
    suffixes: tuple[str, ...],
    *,
    layerless: bool = False,
) -> list[TensorInfo]:
    found = []
    for name, info in inventory.items():
        if not name.endswith(suffixes):
            continue
        if layerless and _layer_index(name) is not None:
            continue
        found.append(info)
    return found


def _choose_one(found: list[TensorInfo], what: str) -> TensorInfo:
    if not found:
        raise ModelProfileError(f"cannot find {what} tensor in the safetensors inventory")
    if len(found) == 1:
        return found[0]
    # Prefer the shortest name; if multiple remain it is genuinely ambiguous.
    found_sorted = sorted(found, key=lambda item: (len(item.name), item.name))
    return found_sorted[0]


def _text_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = config.get("text_config")
    if isinstance(nested, dict) and "num_hidden_layers" in nested:
        merged = dict(config)
        merged.update(nested)
        return merged
    return config


def _dtype_name(value: Any) -> str:
    text = str(value or "float16").lower()
    if "bfloat" in text:
        return "bfloat16"
    if "float16" in text or text in {"half", "fp16"}:
        return "float16"
    if "float32" in text or text in {"float", "fp32"}:
        return "float32"
    if "int8" in text:
        return "int8"
    if text.startswith("torch."):
        return text.split(".", 1)[1]
    return text


def _kind_for_layer(
    model_type: str,
    layer_types: list[str] | None,
    index: int,
    has_experts: bool,
) -> str:
    attention = "full"
    if layer_types and index < len(layer_types):
        raw = str(layer_types[index]).lower()
        if "sliding" in raw:
            attention = "sliding"
        elif "full" in raw or "global" in raw:
            attention = "full"
        elif "linear" in raw:
            attention = "linear"
        elif raw:
            attention = raw
    if has_experts:
        # DeepSeek/Mixtral-style blocks are compute-heavy enough that the
        # planner must not reuse a dense layer's timing.  Attention kind is
        # still useful for memory/KV; the kind string is only a timing key.
        return "moe"
    return attention


def _kv_bytes_per_token(
    model_type: str,
    text: Mapping[str, Any],
    layer_type: str,
    *,
    head_dim: int,
    dtype_bytes: float,
) -> int:
    # BloomBee's Gemma-4 cache allocates query-head count; its block code
    # explicitly documents that only the first num_key_value_heads are used.
    if model_type == "gemma4":
        heads = int(text.get("num_attention_heads") or 0)
    else:
        heads = int(text.get("num_key_value_heads") or text.get("num_attention_heads") or 0)
    if heads <= 0:
        raise ModelProfileError("cannot determine the number of KV heads for this model")
    # K and V, both in the runtime dtype.
    return int(round(2 * heads * head_dim * dtype_bytes))


def _infer_model_name(model_dir: Path, text: Mapping[str, Any]) -> str:
    configured = text.get("_name_or_path") or text.get("name_or_path")
    if configured and not str(configured).startswith(("/", "\\")):
        return str(configured)
    for part in model_dir.parts:
        if part.startswith("models--"):
            remainder = part[len("models--") :]
            if "--" in remainder:
                org, model = remainder.split("--", 1)
                return f"{org}/{model}"
            return remainder
    return model_dir.name


def profile_model(
    model_dir: str | Path,
    *,
    dtype: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise ModelProfileError(f"model path is not a directory: {model_dir}")
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise ModelProfileError(f"missing Hugging Face config.json in {model_dir}")
    config = _read_json(config_path)
    text = _text_config(config)
    model_type = str(config.get("model_type") or text.get("model_type") or "unknown").lower()
    dtype_name = _dtype_name(dtype or text.get("torch_dtype") or config.get("torch_dtype"))
    if dtype_name not in DTYPE_BYTES:
        raise ModelProfileError(f"unsupported model dtype {dtype_name!r}")
    dtype_bytes = DTYPE_BYTES[dtype_name]

    layer_count = int(text.get("num_hidden_layers") or 0)
    if layer_count <= 0:
        raise ModelProfileError("config does not contain num_hidden_layers")
    hidden_size = int(text.get("hidden_size") or 0)
    if hidden_size <= 0:
        raise ModelProfileError("config does not contain hidden_size")
    num_attention_heads = int(text.get("num_attention_heads") or 0)
    head_dim_default = int(
        text.get("head_dim")
        or (hidden_size // num_attention_heads if num_attention_heads else 0)
    )
    if head_dim_default <= 0:
        raise ModelProfileError("cannot determine head_dim")
    global_head_dim = int(text.get("global_head_dim") or head_dim_default)
    sliding_window_raw = text.get("sliding_window")
    sliding_window = int(sliding_window_raw) if sliding_window_raw not in (None, 0) else None
    layer_types_raw = text.get("layer_types")
    layer_types = (
        [str(value) for value in layer_types_raw]
        if isinstance(layer_types_raw, list)
        else None
    )

    inventory, shards = _tensor_inventory(model_dir)
    layer_infos: dict[int, list[TensorInfo]] = {}
    for info in inventory.values():
        index = _layer_index(info.name)
        if index is not None:
            layer_infos.setdefault(index, []).append(info)
    if not layer_infos:
        raise ModelProfileError("no layer tensors matching layers.N.* or h.N.* found")

    embed_tensors = _find_tensor(inventory, EMBED_SUFFIXES, layerless=True)
    head_tensors = _find_tensor(inventory, HEAD_SUFFIXES, layerless=True)
    norm_tensors = [
        info
        for info in inventory.values()
        if any(info.name.endswith(suffix) for suffix in NORM_SUFFIXES)
        and _layer_index(info.name) is None
    ]
    embed_info = _choose_one(embed_tensors, "embedding")
    tied = bool(text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))
    if head_tensors:
        head_info = _choose_one(head_tensors, "output head")
        head_matrix_bytes = head_info.bytes
    elif tied:
        head_matrix_bytes = embed_info.bytes
    else:
        raise ModelProfileError("cannot find lm_head.weight and tie_word_embeddings is false")
    norm_bytes = sum(info.bytes for info in norm_tensors)

    layers: list[dict[str, Any]] = []
    for index in range(layer_count):
        infos = layer_infos.get(index)
        if not infos:
            raise ModelProfileError(
                f"no weights found for layer {index}; checkpoint layout is unsupported"
            )
        weight_bytes = sum(info.bytes for info in infos)
        has_experts = any(
            token in info.name.lower()
            for info in infos
            for token in ("experts", "block_sparse_moe", "sparse_moe")
        )
        kind = _kind_for_layer(model_type, layer_types, index, has_experts)
        effective_kind = kind
        # Gemma-4 uses a different head dim for full-attention layers.  The
        # planner only needs a timing key, but the KV size must use that dim.
        head_dim = head_dim_default
        if model_type == "gemma4" and kind == "full":
            head_dim = global_head_dim
        kv = _kv_bytes_per_token(
            model_type,
            text,
            kind,
            head_dim=head_dim,
            dtype_bytes=dtype_bytes,
        )
        layers.append(
            {
                "kind": effective_kind,
                "weight_bytes": weight_bytes,
                "kv_bytes_per_token": kv,
                # Extra, planner-ignored metadata.  The roofline speed profile
                # uses the sliding window to avoid reading the full C for
                # sliding layers.
                "sliding_window": sliding_window if kind == "sliding" else None,
            }
        )

    model = {
        "name": model_name or _infer_model_name(model_dir, text),
        "dtype": dtype_name,
        "dtype_bytes": dtype_bytes,
        "hidden_size": hidden_size,
        "activation_bytes_per_token": hidden_size * 4,
        "embed_weight_bytes": embed_info.bytes,
        "head_weight_bytes": head_matrix_bytes + norm_bytes,
        "tied_embeddings": tied,
        "layers": layers,
        # The following fields are deliberately outside the planner's
        # ModelSpec: they are used by the profiler to build speed profiles.
        "metadata": {
            "model_type": model_type,
            "num_hidden_layers": layer_count,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": int(text.get("num_key_value_heads") or 0),
            "head_dim": head_dim_default,
            "global_head_dim": global_head_dim,
            "sliding_window": sliding_window,
            "vocab_size": int(text.get("vocab_size") or 0),
            "tie_word_embeddings": tied,
            "head_matrix_bytes": head_matrix_bytes,
            "embed_matrix_bytes": embed_info.bytes,
            "norm_bytes": norm_bytes,
            # Physical bytes present in the checkpoint (a tied lm_head may not
            # be stored separately; the planner's embed/head copies are
            # accounted for by the placement model, not by this metadata).
            "total_weight_bytes": sum(layer["weight_bytes"] for layer in layers)
            + embed_info.bytes
            + (head_matrix_bytes if head_tensors else 0)
            + norm_bytes,
            "safetensors_shards": [path.name for path in shards],
        },
    }
    # The nested sum above can be hard to read; recompute the total explicitly.
    counted_names = {embed_info.name, *(info.name for info in norm_tensors)}
    if head_tensors:
        counted_names.add(head_info.name)  # type: ignore[possibly-undefined]
    counted_names.update(
        info.name for infos in layer_infos.values() for info in infos
    )
    model["metadata"]["other_tensor_bytes"] = sum(
        info.bytes for info in inventory.values() if info.name not in counted_names
    )
    return model

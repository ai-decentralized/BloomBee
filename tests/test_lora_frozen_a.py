"""Frozen-A LoRA: A is generated from a seed on every party, only B is sent and trained."""

import math

import pytest
import torch

from bloombee.server import lora as worker
from bloombee.utils.lora import PROJECTIONS, LoRAConfig, LoRAProjection, frozen_a, projection_shapes
from test_lora_fastpath import _meta, _span, fresh_caches  # noqa: F401  (pytest fixture)


def test_frozen_a_is_deterministic_and_kaiming_bounded():
    a = frozen_a(7, 3, "q_proj", 4, 64)
    assert torch.equal(a, frozen_a(7, 3, "q_proj", 4, 64))
    assert not torch.equal(a, frozen_a(7, 4, "q_proj", 4, 64))
    assert not torch.equal(a, frozen_a(7, 3, "v_proj", 4, 64))
    assert not torch.equal(a, frozen_a(8, 3, "q_proj", 4, 64))
    assert a.dtype == torch.float32 and a.abs().max() <= 1 / math.sqrt(64)
    state = torch.get_rng_state()
    frozen_a(1, 0, "q_proj", 2, 8)
    assert torch.equal(state, torch.get_rng_state())  # never touches the global RNG


def test_projection_with_frozen_a_trains_only_b():
    a = frozen_a(0, 0, "q_proj", 2, 8)
    projection = LoRAProjection(8, 6, 2, frozen=a)
    assert torch.equal(projection.lora_A.detach(), a)
    assert not projection.lora_A.requires_grad and projection.lora_B.requires_grad


def test_config_validation():
    with pytest.raises(ValueError):
        LoRAConfig(freeze_a=1)
    assert LoRAConfig(freeze_a=True).trainable_per_target == 1
    assert LoRAConfig().trainable_per_target == 2


@pytest.mark.parametrize("keep_graph", [False, True])
def test_b_only_worker_path_matches_full_path(fresh_caches, monkeypatch, keep_graph):
    torch.manual_seed(9)
    if keep_graph:
        monkeypatch.setattr(worker, "_allocated", lambda device: 0)
        monkeypatch.setenv("BLOOMBEE_LORA_CACHE_BYTES", str(1 << 30))
    backends = _span()
    frozen = LoRAConfig(r=2, lora_alpha=4, lora_dropout=0.1, target_modules=PROJECTIONS, freeze_a=True, a_seed=5)
    full = LoRAConfig(r=2, lora_alpha=4, lora_dropout=0.1, target_modules=PROJECTIONS)
    bs, full_params = [], []
    for backend in backends:
        shapes = projection_shapes(backend.config)
        layer = worker._layer_index(backend)
        for name in PROJECTIONS:
            b = torch.randn(shapes[name][0], 2) * 0.05
            bs.append(b)
            full_params += [frozen_a(5, layer, name, 2, shapes[name][1]), b]
    x, g = torch.randn(2, 6, 32), torch.randn(2, 6, 32)

    (y_frozen,) = worker.run_lora_task(None, x, _meta(backends, frozen, "forward", cache_id="a" * 32), *bs)
    (y_full,) = worker.run_lora_task(None, x, _meta(backends, full, "forward", adapter_version="v2"), *full_params)
    torch.testing.assert_close(y_frozen, y_full, rtol=0, atol=0)

    cached = worker.run_lora_task(None, g, _meta(backends, frozen, "backward", cache_id="a" * 32))
    stateless = worker.run_lora_task(None, x, _meta(backends, frozen, "stateless"), g, *bs)
    reference = worker.run_lora_task(None, x, _meta(backends, full, "stateless"), g, *full_params)
    assert len(cached) == len(stateless) == 1 + len(bs)
    ref_b = (reference[0], *reference[2::2])  # dX, then only the B gradients
    for got in (cached, stateless):
        for a, b in zip(got, ref_b):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_b_only_upload_rejects_full_payload(fresh_caches):
    backends = _span(1)
    config = LoRAConfig(r=2, target_modules=("q_proj",), freeze_a=True)
    shapes = projection_shapes(backends[0].config)
    a, b = torch.zeros(2, shapes["q_proj"][1]), torch.zeros(shapes["q_proj"][0], 2)
    with pytest.raises(ValueError):
        worker.run_lora_task(None, torch.empty(1, 1, 1), _meta(backends, config, "upload"), a, b)
    worker.run_lora_task(None, torch.empty(1, 1, 1), _meta(backends, config, "upload"), b)
    exported = worker.run_lora_task(None, torch.empty(1, 1, 1), _meta(backends, config, "export"))
    assert len(exported) == 1 and torch.equal(exported[0], b)


def test_sim_compute_returns_b_only_gradients(fresh_caches, monkeypatch):
    monkeypatch.setattr(worker, "_SIM_COMPUTE", (0.0, 0.0, 0.0))
    backends = _span(1)
    config = LoRAConfig(r=2, target_modules=("q_proj", "v_proj"), freeze_a=True)
    shapes = projection_shapes(backends[0].config)
    bs = [torch.zeros(shapes[n][0], 2) for n in ("q_proj", "v_proj")]
    x = torch.randn(1, 3, 32)
    out = worker.run_lora_task(None, x, _meta(backends, config, "stateless"), torch.randn(1, 3, 32), *bs)
    assert [tuple(t.shape) for t in out[1:]] == [tuple(b.shape) for b in bs]

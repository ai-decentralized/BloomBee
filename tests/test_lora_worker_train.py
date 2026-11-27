"""Worker-resident LoRA training on CPU: the real worker code (Runtime ops and chain handler) with
the P2P hop replaced by a direct call, checked against plain torch autograd + AdamW."""

import asyncio
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from bloombee.server import lora as worker
from bloombee.server import lora_train
from bloombee.utils import diloco, sim_net
from bloombee.utils.lora import PROJECTIONS, LoRAConfig, frozen_a, lora_context, projection_shapes
from test_standard_lora import make_qwen_backend

VOCAB, HIDDEN, LAYERS = 64, 32, 2


@pytest.fixture
def swarm(monkeypatch):
    """Backends of a 2-layer model shared by every simulated worker, with fresh caches."""
    monkeypatch.setattr(worker, "_ADAPTERS", type(worker._ADAPTERS)())
    monkeypatch.setattr(worker, "_ACTIVATIONS", type(worker._ACTIVATIONS)())
    monkeypatch.setattr(worker, "_usage", {"adapter_bytes": 0, "activation_bytes": 0})
    monkeypatch.setattr(worker, "_BACKENDS", {})
    monkeypatch.setattr(lora_train, "_JOBS", {})
    torch.manual_seed(1)
    weights = dict(
        embed=torch.randn(VOCAB, HIDDEN) * 0.3, norm=torch.rand(HIDDEN) + 0.5, lm_head=torch.randn(VOCAB, HIDDEN) * 0.3
    )

    class Pool:
        async def submit_task(self, *args, priority=0.0):
            await asyncio.sleep(0)
            return worker.run_lora_task(None, *args)

    def make(layer):
        torch.manual_seed(100 + layer)
        backend, _ = make_qwen_backend("cpu")
        backend.name = f"m.{layer}"
        backend.extra_weights = weights
        backend.lora_pool = Pool()
        worker.register_backend(backend)
        return backend

    backends = [make(i) for i in range(LAYERS)]
    return SimpleNamespace(backends=backends, weights=weights)


class Chain:
    """Stages connected like peers: `spans` e.g. [(0, 1), (1, 2)] with one TrainHandler each."""

    def __init__(self, swarm, spans, config, job="j" * 32, **options):
        self.swarm, self.spans, self.config, self.job = swarm, spans, config, job
        self.options = dict(optimizer="adamw", lr=1e-2, **options)
        self.handlers = [lora_train.TrainHandler(None) for _ in spans]
        self.fail_at = None
        for i, handler in enumerate(self.handlers):

            async def peer(hop, metadata, tensors, index=i):
                if self.fail_at == (index + 1, metadata["op"]):
                    self.fail_at = None
                    raise ConnectionError("peer died")
                start, end = self.spans[index + 1]
                return await self.handlers[index + 1].serve(
                    self.swarm.backends[start:end], hop[1], list(tensors), metadata
                )

            handler._peer = peer

    def uid(self, i):
        return " ".join(b.name for b in self.swarm.backends[slice(*self.spans[i])])

    async def request(self, i, op, tensors=(), **metadata):
        start, end = self.spans[i]
        return await self.handlers[i].serve(
            self.swarm.backends[start:end], self.uid(i), list(tensors), dict(op=op, job=self.job, **metadata)
        )

    async def open(self, adapters):
        for i, (start, end) in enumerate(self.spans):
            flat = [t.clone() for layer in adapters[start:end] for t in layer]
            await self.request(i, "train_open", flat, config=self.config.to_dict(), options=self.options, step=0)

    async def step(self, step, ids, labels=None, micro_batches=2, **metadata):
        metadata = {**dict(clip=1.0, grad_scale=64.0, seed=3, training=True, lr=self.options["lr"]), **metadata}
        _, result = await self.request(
            0, "train_run", [ids, ids if labels is None else labels], step=step, micro_batches=micro_batches,
            route=[["peer", self.uid(i)] for i in range(1, len(self.spans))], **metadata,
        )  # fmt: skip
        return result

    async def adapters(self):
        values = []
        for i in range(len(self.spans)):
            tensors, _ = await self.request(i, "train_export")
            values.extend(tensors[:-1])
        return values


def initial_adapters(swarm, config, b_scale=0.0):
    layers = []
    generator = torch.Generator().manual_seed(7)
    for layer, backend in enumerate(swarm.backends):
        shapes, tensors = projection_shapes(backend.config), []
        for name in config.target_modules:
            if not config.freeze_a:
                tensors.append(frozen_a(config.a_seed, layer, name, config.r, shapes[name][1]))
            tensors.append(torch.randn(shapes[name][0], config.r, generator=generator) * b_scale)
        layers.append(tensors)
    return layers


class Reference:
    """The same training in one process with torch autograd."""

    def __init__(self, swarm, config, adapters, optimizer="adamw", lr=1e-2, clip=1.0):
        self.swarm, self.config, self.clip = swarm, config, clip
        self.params = [t.clone().requires_grad_(True) for layer in adapters for t in layer]
        cls = torch.optim.AdamW if optimizer == "adamw" else torch.optim.SGD
        kwargs = dict(weight_decay=0.0) if optimizer == "adamw" else {}
        self.optimizer = cls(self.params, lr=lr, **kwargs)

    def loss(self, ids):
        width = len(self.params) // LAYERS
        x = F.embedding(ids, self.swarm.weights["embed"])
        for j, backend in enumerate(self.swarm.backends):
            tensors = worker.expand_adapters(self.config, backend, self.params[j * width : (j + 1) * width], "cpu")
            layer, _, _ = worker._layer_fn(backend, torch.device("cpu"))
            with lora_context(self.config, tensors, training=True, seed=0):
                x = layer(x)
        x = x[:, :-1]
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.swarm.backends[-1].config.rms_norm_eps)
        logits = (self.swarm.weights["norm"] * x) @ self.swarm.weights["lm_head"].T
        return F.cross_entropy(logits.reshape(-1, VOCAB), ids[:, 1:].reshape(-1))

    def step(self, ids):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss(ids)
        loss.backward()
        if self.clip:
            torch.nn.utils.clip_grad_norm_(self.params, self.clip)
        self.optimizer.step()
        return float(loss)


def batches(n, batch=4, seq=8, seed=5):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (batch, seq), generator=generator) for _ in range(n)]


@pytest.mark.parametrize("spans", [[(0, 2)], [(0, 1), (1, 2)]])
@pytest.mark.parametrize("freeze", [True, False])
@pytest.mark.parametrize("keep_graph", [False, True])
def test_chain_matches_torch_adamw(swarm, monkeypatch, spans, freeze, keep_graph):
    if keep_graph:
        monkeypatch.setattr(worker, "_allocated", lambda device: 0)
        monkeypatch.setenv("BLOOMBEE_LORA_CACHE_BYTES", str(1 << 30))
    config = LoRAConfig(r=2, lora_alpha=4, target_modules=PROJECTIONS, freeze_a=freeze)
    adapters = initial_adapters(swarm, config)
    reference = Reference(swarm, config, adapters, clip=0.3)  # a clip threshold that is active

    async def main():
        chain = Chain(swarm, spans, config)
        await chain.open(adapters)
        for step, ids in enumerate(batches(3)):
            result = await chain.step(step, ids, micro_batches=3, clip=0.3)
            loss = reference.step(ids)
            assert result["loss_sum"] / result["tokens"] == pytest.approx(loss, rel=1e-5)
            assert not result["skipped"]
        return await chain.adapters()

    trained = asyncio.run(main())
    for got, expected in zip(trained, reference.params):
        torch.testing.assert_close(got, expected.detach(), rtol=1e-4, atol=1e-5)
    assert not worker._ACTIVATIONS and worker._usage["activation_bytes"] == 0


def test_budget_miss_recomputes_in_backward(swarm, monkeypatch):
    monkeypatch.setenv("BLOOMBEE_LORA_CACHE_BYTES", "0")
    config = LoRAConfig(r=2, target_modules=("q_proj", "down_proj"), freeze_a=True)
    adapters = initial_adapters(swarm, config)
    reference = Reference(swarm, config, adapters)

    async def main():
        chain = Chain(swarm, [(0, 1), (1, 2)], config)
        await chain.open(adapters)
        ids = batches(1)[0]
        await chain.step(0, ids)
        reference.step(ids)
        return await chain.adapters()

    for got, expected in zip(asyncio.run(main()), reference.params):
        torch.testing.assert_close(got, expected.detach(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("failure", [(1, "train_mb"), (1, "train_apply")])
def test_failed_step_is_redone_without_double_counting(swarm, failure):
    config = LoRAConfig(r=2, target_modules=("q_proj", "v_proj"), freeze_a=True)
    adapters = initial_adapters(swarm, config)
    reference = Reference(swarm, config, adapters)
    data = batches(3)

    async def main():
        chain = Chain(swarm, [(0, 1), (1, 2)], config)
        await chain.open(adapters)
        await chain.step(0, data[0])
        chain.fail_at = failure
        with pytest.raises(ConnectionError):
            await chain.step(1, data[1])
        with pytest.raises(ValueError, match="LORA_STEP_ORDER"):
            await chain.step(2, data[2])  # queued steps behind a failed one are refused
        for i in range(2):
            await chain.request(i, "train_align", step=1)
        await chain.step(1, data[1])
        await chain.step(2, data[2])
        return await chain.adapters()

    trained = asyncio.run(main())
    for ids in data:
        reference.step(ids)
    for got, expected in zip(trained, reference.params):
        torch.testing.assert_close(got, expected.detach(), rtol=1e-4, atol=1e-5)
    assert not worker._ACTIVATIONS and worker._usage["activation_bytes"] == 0


def test_rollback_of_a_committed_step(swarm):
    config = LoRAConfig(r=2, target_modules=("q_proj",), freeze_a=True)
    adapters = initial_adapters(swarm, config)
    data = batches(2)

    async def main():
        chain = Chain(swarm, [(0, 2)], config)
        await chain.open(adapters)
        await chain.step(0, data[0])
        before = await chain.adapters()
        state_before, _ = await chain.request(0, "train_export", state=True)
        await chain.step(1, data[1])
        after = await chain.adapters()
        await chain.request(0, "train_align", step=1)
        restored = await chain.adapters()
        state_after, _ = await chain.request(0, "train_export", state=True)
        await chain.step(1, data[1])
        return before, after, restored, state_before, state_after, await chain.adapters()

    before, after, restored, state_before, state_after, redone = asyncio.run(main())
    assert all(torch.equal(a, b) for a, b in zip(before, restored))
    assert all(torch.equal(a, b) for a, b in zip(state_before[:-1], state_after[:-1]))
    assert all(torch.equal(a, b) for a, b in zip(after, redone))


def test_state_import_continues_identically(swarm):
    config = LoRAConfig(r=2, target_modules=("q_proj", "v_proj"))
    adapters = initial_adapters(swarm, config)
    data = batches(3)

    async def main():
        source, copy = Chain(swarm, [(0, 2)], config, job="a" * 32), Chain(swarm, [(0, 2)], config, job="b" * 32)
        await source.open(adapters)
        await source.step(0, data[0])
        await source.step(1, data[1])
        await copy.open(adapters)
        state, _ = await source.request(0, "train_export", state=True)
        await copy.request(0, "train_import", list(state[:-1]) + [state[-1][2:].clone()], step=2)
        await source.step(2, data[2])
        await copy.step(2, data[2])
        return await source.adapters(), await copy.adapters()

    first, second = asyncio.run(main())
    assert all(torch.equal(a, b) for a, b in zip(first, second))


def test_set_waits_for_the_step_boundary_and_keeps_local_progress(swarm):
    config = LoRAConfig(r=2, target_modules=("q_proj",), freeze_a=True)
    adapters = initial_adapters(swarm, config)

    async def main():
        chain = Chain(swarm, [(0, 2)], config)
        await chain.open(adapters)
        await chain.step(0, batches(1)[0])
        job = next(iter(lora_train._JOBS.values()))
        exported = await chain.adapters()
        await chain.step(1, batches(2)[1])
        progressed = await chain.adapters()
        target = [torch.full_like(t, 0.25) for t in exported]
        # keep_local refers to the latest export
        await chain.request(0, "train_set", target, layers=[0, 2], keep_local=False)
        assert all(torch.equal(a, b) for a, b in zip(await chain.adapters(), target))
        assert job.since[0] == [0, 0] and job.since[1] == [0, 0]
        base = await chain.adapters()
        await chain.step(2, batches(1)[0])
        local = [a - b for a, b in zip(await chain.adapters(), base)]
        new = [torch.full_like(t, -0.5) for t in base]
        job.exported = {layer: [p - d for p, d in zip(job.params[job.layer_slice(layer)], [local[i]])]
                        for i, layer in enumerate(job.layers)}  # fmt: skip
        job.grads[job.step] = dict(sums=[torch.zeros_like(p) for p in job.params], mbs=set())  # a step is running
        await chain.request(0, "train_set", new, layers=[0, 2], keep_local=True)
        assert job.pending and not torch.equal(job.params[0], new[0])
        await chain.request(0, "train_align", step=job.step)
        for got, value, delta in zip(await chain.adapters(), new, local):
            torch.testing.assert_close(got, value + delta)
        del progressed

    asyncio.run(main())


def test_two_chains_with_h1_sgd_equal_one_chain_on_the_joint_batch(swarm):
    """Frozen A + inner SGD: averaging after every step is exactly large-batch training."""
    config = LoRAConfig(r=2, target_modules=("q_proj", "down_proj"), freeze_a=True)
    adapters = initial_adapters(swarm, config)
    data = batches(4, batch=8)

    async def main():
        options = dict(job="a" * 32)
        joint = Chain(swarm, [(0, 2)], config, **options)
        joint.options.update(optimizer="sgd", lr=0.5)
        chains = [Chain(swarm, [(0, 1), (1, 2)], config, job=c * 32) for c in "bc"]
        for chain in chains:
            chain.options.update(optimizer="sgd", lr=0.5)
        theta = [t.clone() for layer in adapters for t in layer]
        for chain in (joint, *chains):
            await chain.open(adapters)
        outer = diloco.OuterOptimizer(lr=1.0, momentum=0.0)
        for step, ids in enumerate(data):
            await joint.step(step, ids, micro_batches=4, clip=None)
            learners, weights = [], []
            for chain, half in zip(chains, ids.chunk(2)):
                await chain.step(step, half, clip=None)
                values, counters = [], None
                for i in range(2):
                    tensors, _ = await chain.request(i, "train_export")
                    values.extend(tensors[:-1])
                    counters = tensors[-1]
                learners.append(values)
                weights.append(diloco.weight(float(counters[0]), float(counters[1])))
            theta = outer.step(0, theta, diloco.merge(theta, learners, weights))
            for chain in chains:
                await chain.request(0, "train_set", theta[:2], layers=[0, 1])
                await chain.request(1, "train_set", theta[2:], layers=[1, 2])
        return await joint.adapters(), theta

    joint, theta = asyncio.run(main())
    for a, b in zip(joint, theta):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_memory_budget_rejects_a_job(swarm, monkeypatch):
    monkeypatch.setenv("BLOOMBEE_LORA_TRAIN_BYTES", "100")
    config = LoRAConfig(r=2, target_modules=("q_proj",), freeze_a=True)

    async def main():
        await Chain(swarm, [(0, 2)], config).open(initial_adapters(swarm, config))

    with pytest.raises(ValueError, match="LORA_NO_MEMORY"):
        asyncio.run(main())


def test_sim_compute_keeps_the_protocol(swarm, monkeypatch):
    monkeypatch.setattr(worker, "_SIM_COMPUTE", (0.0, 0.0, 0.0))
    config = LoRAConfig(r=2, target_modules=("q_proj",), freeze_a=True)

    async def main():
        chain = Chain(swarm, [(0, 1), (1, 2)], config)
        await chain.open(initial_adapters(swarm, config))
        for step, ids in enumerate(batches(2)):
            result = await chain.step(step, ids)
            assert result["tokens"] == 4 * 7
        return await chain.adapters()

    assert len(asyncio.run(main())) == 2


def test_diloco_merge_weights_and_nesterov():
    theta = [torch.tensor([1.0, 1.0])]
    learners = [[torch.tensor([0.0, 1.0])], [torch.tensor([1.0, 3.0])], [torch.tensor([9.0, 9.0])]]
    weights = [diloco.weight(100, 1), diloco.weight(300, 3), diloco.weight(0, 0)]
    assert weights == [10000.0, 30000.0, 0.0]
    (delta,) = diloco.merge(theta, learners, weights)
    torch.testing.assert_close(delta, torch.tensor([0.25, -1.5]))
    assert diloco.merge(theta, learners, [0, 0, 0]) is None
    (rda,) = diloco.merge(theta, learners[:2], [1, 1], "rda")
    torch.testing.assert_close(rda.norm(), torch.tensor(1.5))  # mean of the norms 1 and 2
    reference = torch.tensor([1.0, 1.0], requires_grad=True)
    sgd = torch.optim.SGD([reference], lr=0.7, momentum=0.9, nesterov=True)
    outer = diloco.OuterOptimizer(0.7, 0.9)
    value = [reference.detach().clone()]
    for k in range(4):
        gradient = torch.tensor([0.1 * k - 0.2, 0.3])
        reference.grad = gradient.clone()
        sgd.step()
        value = outer.step(0, value, [gradient])
    torch.testing.assert_close(value[0], reference.detach())


def test_fragments_offsets_and_grace():
    assert diloco.fragment_ranges([4, 8, 6, 8], 8) == [(0, 4), (4, 6), (6, 8)]
    assert diloco.fragment_ranges([8], 8, pieces=3) == [(0, 2), (2, 5), (5, 8)]
    assert diloco.offsets(4, 8) == [0, 2, 4, 6]
    grace = diloco.GraceWindow(overlap=2, gamma=0.5)
    assert grace.seconds() == 0.0
    grace.observe_step(1.0)
    grace.observe_sync(1.0)
    assert grace.seconds() == pytest.approx(0.5)
    grace.sync_time = 5.0
    assert grace.seconds() == 0.0


def test_sim_net_delay_queues_on_the_sender_uplink(tmp_path, monkeypatch):
    import json

    path = tmp_path / "net.json"
    path.write_text(
        json.dumps(
            dict(
                nodes=dict(
                    a=dict(site="x", up_mbit=8, down_mbit=80), b=dict(site="y", up_mbit=80, down_mbit=16),
                    c=dict(site="x", up_mbit=80, down_mbit=80),
                ),
                latency_ms={"y|x": 30}, same_site_latency_ms=1, peers={},
            )  # fmt: skip
        )
    )
    monkeypatch.setenv("BLOOMBEE_SIM_NET", str(path))
    sim_net.reset()
    # a -> b: min(8, 16) Mbit/s = 1 MB/s, 30 ms; the second message queues behind the first
    assert sim_net.delay(100_000, "b", src="a", now=10.0) == pytest.approx(0.13)
    assert sim_net.delay(100_000, "b", src="a", now=10.0) == pytest.approx(0.23)
    sim_net.reset()
    assert sim_net.delay(1_000_000, "c", src="a", now=20.0) == pytest.approx(1.001)
    sim_net.reset()


def test_realign_releases_steps_queued_before_it(swarm):
    """A step queued behind a step the client gave up on must not run after the chain is realigned."""
    config = LoRAConfig(r=2, target_modules=("q_proj",), freeze_a=True)

    async def main():
        chain = Chain(swarm, [(0, 2)], config)
        await chain.open(initial_adapters(swarm, config))
        data = batches(3)
        queued = asyncio.ensure_future(chain.step(1, data[1]))  # waits for step 0
        await asyncio.sleep(0.05)
        assert not queued.done()
        await chain.request(0, "train_align", step=0)
        with pytest.raises(ValueError, match="LORA_STEP_ORDER"):
            await asyncio.wait_for(queued, 5)
        await chain.step(0, data[0])
        await chain.step(1, data[1])

    asyncio.run(main())


def test_concurrent_weight_conversion_never_exposes_partial_files(tmp_path):
    """Several workers on one machine convert the same checkpoint at once."""
    import threading

    import numpy as np

    from bloombee.flexgen_utils.llama_config import _atomic_write

    target = tmp_path / "layers.0.weight"
    array = np.arange(200_000, dtype=np.float32)
    _atomic_write(str(target), lambda handle: np.save(handle, array))
    failures = []

    def write_and_read():
        for _ in range(20):
            _atomic_write(str(target), lambda handle: np.save(handle, array))
            try:
                with open(target, "rb") as handle:
                    assert np.load(handle).shape == array.shape
            except Exception as error:  # a truncated file fails to load
                failures.append(error)

    threads = [threading.Thread(target=write_and_read) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures and not list(tmp_path.glob("*.tmp")), failures

"""Worker-resident LoRA training: the workers of a chain own the trainable adapters and their
optimizer, activations go worker to worker, and the last stage computes the loss.

A *chain* is one worker per span, covering every layer. The client talks to the first stage:

  train_open    every stage: initial trainable tensors (B, or A and B) and optimizer options
  train_run     first stage: token ids and labels of one optimizer step. It pipelines the
                microbatches down the chain (train_mb, each hop calls the next and waits for the
                output gradient), then applies the step down the chain (train_apply)
  train_export  any stage: current adapters (or adapters + optimizer state) and the tokens/steps
                trained since the last sync; train_set overwrites them (DiLoCo syncer), applied at
                the next step boundary if a step is in progress
  train_align   after a failure: forget partial gradients and put the stage at a given step
  train_info / train_import / train_close

The last stage computes norm, lm_head and the summed cross entropy divided by the step's token
count, so chain gradients equal the gradients of the whole batch. Gradients are summed in fp32 on
each stage; the loss is scaled by grad_scale so that fp16 activation gradients do not underflow.
The job id is an unguessable token chosen by the client; knowing it authorises a request.

Runtime-thread functions (`run`) own all tensors; the async functions below them run in the
connection handler and only move tensors around.
"""

import asyncio
import os
import time
import uuid

import torch
from async_timeout import timeout
from hivemind.p2p.p2p_daemon_bindings.control import DEFAULT_MAX_MSG_SIZE
from hivemind.proto import runtime_pb2
from hivemind.utils.asyncio import iter_as_aiter
from hivemind.utils.streaming import split_for_streaming
from torch.nn import functional as F

from bloombee.server import lora as worker
from bloombee.utils import lora_codec, sim_net
from bloombee.utils.hivemind_compat import MSGPackSerializer, PeerID, get_logger
from bloombee.utils.lora import LORA_NAMESPACE, LoRAConfig, lora_context
from bloombee.utils.lossless_transport import deserialize_tensor_stream, serialize_torch_tensor

logger = get_logger(__name__)

TRAIN_OPS = (
    "train_open", "train_run", "train_mb", "train_apply", "train_export", "train_set",
    "train_align", "train_info", "train_import", "train_close",
)  # fmt: skip
LOSS_CHUNK_TOKENS = 512

_JOBS = {}  # (job, span uid) -> _Job
_EXTRA_WEIGHTS = {}  # (model source, name, device) -> embedding / final norm / lm_head weight


def _job_ttl():
    return float(os.getenv("BLOOMBEE_LORA_TRAIN_TTL", "3600"))


def _job_budget(device):
    configured = os.getenv("BLOOMBEE_LORA_TRAIN_BYTES")
    if configured is not None:
        return int(configured)
    total = worker._device_total_bytes(device)
    return total // 4 if total else 4 * 1024**3


# ---------------------------------------------------------------------------
# Runtime thread: job state and compute
# ---------------------------------------------------------------------------


class _Job:
    def __init__(self, backends, config, options, tensors, step):
        self.config, self.options, self.step = config, dict(options), int(step)
        self.params = [t.detach().clone() for t in tensors]
        self.width = config.trainable_per_target * len(config.target_modules)
        self.layers = [worker._layer_index(b) for b in backends]
        kind = self.options.get("optimizer", "adamw")
        if kind == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.params,
                lr=self.options["lr"],
                betas=tuple(self.options.get("betas", (0.9, 0.999))),
                eps=self.options.get("eps", 1e-8),
                weight_decay=self.options.get("weight_decay", 0.0),
            )
        elif kind == "sgd":
            self.optimizer = torch.optim.SGD(
                self.params, lr=self.options["lr"], weight_decay=self.options.get("weight_decay", 0.0)
            )
        else:
            raise ValueError("Worker-side optimizer must be 'adamw' or 'sgd'")
        self.grads = {}  # step -> {"sums": [...], "mbs": set()}
        self.pending = []  # fragment overwrites waiting for the step boundary
        self.exported = {}  # layer -> tensors as last exported (for keep_local sync)
        self.since = {layer: [0, 0] for layer in self.layers}  # [tokens, steps] since the last sync
        self.snapshot = None  # state before the last committed step
        self.inflight = {}  # cache id -> step of forwards still waiting for backward
        self.touch()

    @property
    def nbytes(self):
        # master + gradient sum + two optimizer moments + one-step rollback snapshot of all three
        return sum(p.numel() for p in self.params) * 4 * 7

    def touch(self):
        self.expires = time.monotonic() + _job_ttl()

    def layer_slice(self, layer):
        j = self.layers.index(layer)
        return slice(j * self.width, (j + 1) * self.width)

    def span_params(self, backends, device):
        return [
            worker.expand_adapters(self.config, b, self.params[j * self.width : (j + 1) * self.width], device)
            for j, b in enumerate(backends)
        ]

    def busy(self):
        return bool(self.inflight) or self.step in self.grads

    def overwrite(self, layers, tensors, keep_local):
        position = 0
        for layer in layers:
            current = self.params[self.layer_slice(layer)]
            new = tensors[position : position + self.width]
            position += self.width
            reference = self.exported.pop(layer, None)
            for k, (parameter, value) in enumerate(zip(current, new)):
                value = value.to(parameter.device, parameter.dtype)
                if keep_local and reference is not None:  # keep what was learned since the export
                    value = value + (parameter - reference[k])
                parameter.copy_(value)
            self.since[layer] = [0, 0]

    def moments(self, parameter):
        state = self.optimizer.state.get(parameter, {})
        if "exp_avg" not in state:
            return torch.zeros_like(parameter), torch.zeros_like(parameter), 0.0
        return state["exp_avg"], state["exp_avg_sq"], float(state["step"])

    def save_snapshot(self):
        self.snapshot = dict(
            step=self.step,
            params=[p.clone() for p in self.params],
            optimizer=[
                {k: (v.clone() if torch.is_tensor(v) else v) for k, v in self.optimizer.state.get(p, {}).items()}
                for p in self.params
            ],
            since={k: list(v) for k, v in self.since.items()},
        )

    def restore_snapshot(self):
        saved = self.snapshot
        for parameter, value, state in zip(self.params, saved["params"], saved["optimizer"]):
            parameter.copy_(value)
            if state:
                self.optimizer.state[parameter] = state
            else:
                self.optimizer.state.pop(parameter, None)
        self.since, self.step, self.snapshot = saved["since"], saved["step"], None


def _get_job(meta):
    job = _JOBS.get((meta["job"], meta["uid"]))
    if job is None:
        raise ValueError("LORA_NO_JOB: this worker has no training state for the job")
    job.touch()
    return job


def _prune_jobs():
    now = time.monotonic()
    for key in [k for k, job in _JOBS.items() if job.expires <= now]:
        del _JOBS[key]


def _extra_weight(backend, name, device):
    """A frozen weight outside the blocks (embeddings, final norm, lm_head), loaded on first use."""
    preset = getattr(backend, "extra_weights", None)
    if preset is not None:
        return preset[name]
    source = backend.model_source  # (model name or path, revision, token, cache_dir), set by the server
    key = (source[0], source[1], name, str(device))
    weight = _EXTRA_WEIGHTS.get(key)
    if weight is None:
        from bloombee.server.from_pretrained import _load_state_dict_from_repo

        prefix = {"embed": "model.embed_tokens.", "norm": "model.norm.", "lm_head": "lm_head."}[name]
        try:
            state = _load_state_dict_from_repo(
                source[0], prefix, revision=source[1], token=source[2], cache_dir=source[3]
            )
            weight = state["weight"]  # the loader strips the prefix
        except Exception:
            if name != "lm_head":
                raise
            weight = None
        if weight is None:  # tied word embeddings: no lm_head in the checkpoint
            if not getattr(backend.config, "tie_word_embeddings", False):
                raise ValueError(f"The checkpoint has no {prefix}weight")
            weight = _extra_weight(backend, "embed", device)
        dtype = worker._layer_fn(backend, device)[2]
        weight = _EXTRA_WEIGHTS[key] = weight.to(device=device, dtype=dtype)
    return weight


def _inputs(backends, first):
    """Hidden states for the span: `first` already, or the embedding of token ids on the first stage."""
    if first.is_floating_point():
        if first.ndim != 3 or first.shape[-1] != backends[0].config.hidden_size:
            raise ValueError("LoRA inputs must be [batch, sequence, hidden_size]")
        return first
    if first.ndim != 2 or worker._layer_index(backends[0]) != 0:
        raise ValueError("Token ids are accepted only by the stage holding the first layer")
    return F.embedding(first, _extra_weight(backends[0], "embed", first.device))


def loss_and_grad(hidden, labels, norm, head, eps, total_tokens, scale):
    """Final norm + lm_head + summed cross entropy (labels shifted, -100 ignored).

    Returns (summed loss, d(scale * loss / total_tokens)/d(hidden)). The vocabulary logits are
    built in chunks, so memory does not grow with the sequence length."""
    leaf = hidden.detach().requires_grad_(True)
    with torch.enable_grad():
        x = leaf[:, :-1].float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        normed = (norm.float() * x).to(head.dtype)
        targets = labels[:, 1:].reshape(-1)
        flat = normed.reshape(-1, normed.shape[-1])
        valid = (targets != -100).nonzero(as_tuple=True)[0]
        selected, targets = flat[valid], targets[valid]
    total = torch.zeros((), dtype=torch.float64, device=hidden.device)
    if not len(valid):
        return total, torch.zeros_like(hidden)
    detached = selected.detach().requires_grad_(True)
    for start in range(0, len(valid), LOSS_CHUNK_TOKENS):
        stop = start + LOSS_CHUNK_TOKENS
        with torch.enable_grad():
            logits = F.linear(detached[start:stop], head).float()
            chunk = F.cross_entropy(logits, targets[start:stop], reduction="sum")
            (chunk * (scale / total_tokens)).backward()
        total += chunk.detach().double()
    (grad,) = torch.autograd.grad(selected, leaf, detached.grad)
    return total, grad


def _forward(backends, job, first, meta, *, cache):
    """Forward through the span. Returns (output, cache entry or None)."""
    x = _inputs(backends, first)
    fmeta = dict(uid=meta["uid"], config=job.config.to_dict(), training=meta["training"], seed=meta["seed"])
    params = job.span_params(backends, x.device)
    try:
        return worker._run_forward(backends, x, fmeta, params, cache=cache)
    except worker.LoRACacheMiss:  # no room even for the layer inputs: recompute in backward
        return worker._run_forward(backends, x, fmeta, params, cache=False)


def _recompute_entry(backends, job, first, meta):
    """An inputs-only cache entry (backward recomputes every layer)."""
    x = _inputs(backends, first)
    config = job.config
    params = job.span_params(backends, x.device)
    entry = worker._Entry(meta["uid"], config, meta["training"], x.dtype, 0.0)
    hidden = x
    for j, backend in enumerate(backends):
        layer, _, dtype = worker._layer_fn(backend, x.device)
        hidden = hidden.to(dtype)
        entry.layers.append(worker._Layer(hidden.detach(), tuple(params[j]), meta["seed"] + j))
        with torch.no_grad(), lora_context(config, params[j], training=meta["training"], seed=meta["seed"] + j):
            hidden = layer(hidden)
    return entry


def _accumulate(job, step, mb, grads):
    if step != job.step:
        raise ValueError(f"LORA_WRONG_STEP: stage is at step {job.step}, microbatch is for step {step}")
    slot = job.grads.get(step)
    if slot is None:
        slot = job.grads[step] = dict(sums=[torch.zeros_like(p) for p in job.params], mbs=set())
    if mb in slot["mbs"]:
        return  # a repeated microbatch counts once
    for total, grad in zip(slot["sums"], grads):
        total.add_(grad)
    slot["mbs"].add(mb)


def _sim_seconds(backends, first, kind):
    forward, backward, fixed = worker._SIM_COMPUTE
    work = len(backends) * first.shape[0] * first.shape[1]
    return fixed + work * dict(forward=forward, backward=backward, both=forward + backward)[kind]


def _sim_hidden(backends, first):
    if first.is_floating_point():
        return torch.zeros_like(first)
    return torch.zeros(*first.shape, backends[0].config.hidden_size, dtype=torch.float16, device=first.device)


def _compute(backends, job, first, meta, tensors):
    op, step = meta["op"], meta["step"]
    key = (meta["job"], meta.get("cache_id"))
    sim = worker._SIM_COMPUTE is not None
    empty = torch.empty(0)
    if op == "train_forward":
        if step != job.step:
            raise ValueError(f"LORA_WRONG_STEP: stage is at step {job.step}, microbatch is for step {step}")
        if sim:
            time.sleep(_sim_seconds(backends, first, "forward"))
            job.inflight[meta["cache_id"]] = step
            return _sim_hidden(backends, first), torch.tensor([1])
        output, entry = _forward(backends, job, first, meta, cache=True)
        if entry is not None:
            worker._ACTIVATIONS[key] = entry
            worker._usage["activation_bytes"] += entry.nbytes
        job.inflight[meta["cache_id"]] = step
        return output.detach(), torch.tensor([int(entry is not None)])
    if op == "train_backward":  # first = dY; tensors = (x or ids,) if the forward was not cached
        cache_id = meta["cache_id"]
        entry = worker._ACTIVATIONS.pop(key, None)
        if entry is not None:
            worker._usage["activation_bytes"] -= entry.nbytes
        job.inflight.pop(cache_id, None)
        if sim:
            time.sleep(_sim_seconds(backends, first, "backward"))
            _accumulate(job, step, meta["mb"], [torch.zeros_like(p) for p in job.params])
            return (torch.zeros_like(first),)
        if entry is None:
            if not tensors:
                raise worker.LoRACacheMiss("activations")
            entry = _recompute_entry(backends, job, tensors[0], meta)
        try:
            result = worker._run_backward(backends, entry, first)
        finally:
            entry.layers.clear()
        _accumulate(job, step, meta["mb"], result[1:])
        return (result[0],)
    if op == "train_last":  # first = x or ids; tensors = (labels,)
        labels = tensors[0]
        if step != job.step:
            raise ValueError(f"LORA_WRONG_STEP: stage is at step {job.step}, microbatch is for step {step}")
        if worker._layer_index(backends[-1]) != backends[-1].config.num_hidden_layers - 1:
            raise ValueError("The loss is computed only by the stage holding the last layer")
        count = torch.tensor([int((labels[:, 1:] != -100).sum())])
        if sim:
            time.sleep(_sim_seconds(backends, first, "both"))
            _accumulate(job, step, meta["mb"], [torch.zeros_like(p) for p in job.params])
            return _sim_hidden(backends, first), torch.zeros(1, dtype=torch.float64), count
        output, entry = _forward(backends, job, first, meta, cache=True)
        loss, grad = loss_and_grad(
            output,
            labels,
            _extra_weight(backends[-1], "norm", output.device),
            _extra_weight(backends[-1], "lm_head", output.device),
            backends[-1].config.rms_norm_eps,
            meta["total_tokens"],
            meta["grad_scale"],
        )
        if entry is None:
            entry = _recompute_entry(backends, job, first, meta)
        try:
            result = worker._run_backward(backends, entry, grad)
        finally:
            entry.layers.clear()
        _accumulate(job, step, meta["mb"], result[1:])
        return result[0], loss.reshape(1), count
    return empty


def run(backends, first, meta, tensors):
    """Executed by the Runtime thread for every train_* operation."""
    op, key = meta["op"], (meta["job"], meta["uid"])
    done = (torch.empty(0),)
    if op == "train_open":
        _prune_jobs()
        config = LoRAConfig(**meta["config"])
        width = config.trainable_per_target * len(config.target_modules)
        if len(tensors) != width * len(backends):
            raise ValueError("LoRA parameter count mismatch")
        for j, backend in enumerate(backends):
            worker._validate_parameters(backend, config, tensors[j * width : (j + 1) * width])
        device = tensors[0].device
        used = sum(job.nbytes for k, job in _JOBS.items() if k != key)
        needed = sum(t.numel() for t in tensors) * 4 * 7
        if used + needed > _job_budget(device):
            raise ValueError(f"LORA_NO_MEMORY: {needed} bytes of training state do not fit the budget")
        _JOBS[key] = _Job(backends, config, meta["options"], tensors, meta.get("step", 0))
        if worker._SIM_COMPUTE is None:  # load frozen head weights now, not inside the first step
            if worker._layer_index(backends[0]) == 0:
                _extra_weight(backends[0], "embed", device)
            if worker._layer_index(backends[-1]) == backends[-1].config.num_hidden_layers - 1:
                _extra_weight(backends[-1], "norm", device)
                _extra_weight(backends[-1], "lm_head", device)
        return done
    if op == "train_close":
        job = _JOBS.pop(key, None)
        for cache_id in list(job.inflight if job else ()):
            worker._drop_activation((meta["job"], cache_id))
        return done
    job = _get_job(meta)
    if op in ("train_forward", "train_backward", "train_last"):
        return _compute(backends, job, first, meta, tensors)
    if op == "train_release":
        worker._drop_activation((meta["job"], meta["cache_id"]))
        job.inflight.pop(meta["cache_id"], None)
        return done
    if op == "train_prepare":
        if meta["step"] != job.step:
            raise ValueError(f"LORA_WRONG_STEP: stage is at step {job.step}, asked to apply {meta['step']}")
        slot = job.grads.get(job.step)
        if slot is None or len(slot["mbs"]) != meta["micro_batches"]:
            raise ValueError("LORA_INCOMPLETE: not every microbatch of the step reached this stage")
        scale = meta["grad_scale"]
        sumsq = sum((g.double() / scale).pow(2).sum() for g in slot["sums"])
        return (torch.stack([sumsq, torch.isfinite(sumsq).double()]).cpu(),)
    if op == "train_commit":
        if meta["step"] != job.step or job.step not in job.grads:
            raise ValueError(f"LORA_WRONG_STEP: stage cannot commit step {meta['step']}")
        job.save_snapshot()
        slot = job.grads.pop(job.step)
        if not meta["skip"]:
            if meta.get("lr") is not None:
                for group in job.optimizer.param_groups:
                    group["lr"] = meta["lr"]
            for parameter, total in zip(job.params, slot["sums"]):
                parameter.grad = total.mul_(meta["coef"] / meta["grad_scale"])
            job.optimizer.step()
            for parameter in job.params:
                parameter.grad = None
        job.step += 1
        for counters in job.since.values():
            counters[0] += meta["tokens"]
            counters[1] += 1
        job.inflight.clear()
        for layers, values, keep_local in job.pending:
            job.overwrite(layers, values, keep_local)
        job.pending.clear()
        return done
    if op == "train_align":
        target = meta["step"]
        for cache_id in list(job.inflight):
            worker._drop_activation((meta["job"], cache_id))
        job.inflight.clear()
        job.grads.clear()
        if job.snapshot is not None and job.step == target + 1 and job.snapshot["step"] == target:
            job.restore_snapshot()  # this stage committed a step that the chain has to redo
        job.step = target
        for layers, values, keep_local in job.pending:
            job.overwrite(layers, values, keep_local)
        job.pending.clear()
        return done
    if op == "train_info":
        return (torch.tensor([job.step]),)
    if op == "train_export":
        layers = list(range(*meta["layers"])) if meta.get("layers") else job.layers
        values, since = [], job.since[layers[0]]
        with_state = bool(meta.get("state"))
        for layer in layers:
            current = job.params[job.layer_slice(layer)]
            values.extend(p.detach().clone() for p in current)
            if not with_state:
                job.exported[layer] = [p.detach().clone() for p in current]
        if with_state:
            steps = []
            for layer in layers:
                for parameter in job.params[job.layer_slice(layer)]:
                    first_moment, second_moment, optimizer_step = job.moments(parameter)
                    values.extend((first_moment.clone(), second_moment.clone()))
                    steps.append(optimizer_step)
            values.append(torch.tensor(steps, dtype=torch.float64))
        return (*values, torch.tensor([since[0], since[1], job.step], dtype=torch.float64))
    if op == "train_set":
        layers = list(range(*meta["layers"])) if meta.get("layers") else job.layers
        if len(tensors) != job.width * len(layers):
            raise ValueError("LoRA parameter count mismatch")
        values = [t.detach().clone() for t in tensors]
        current = [p for layer in layers for p in job.params[job.layer_slice(layer)]]
        if any(p.shape != v.shape or not torch.isfinite(v).all() for p, v in zip(current, values)):
            raise ValueError("Invalid LoRA parameters")
        if job.busy():
            job.pending.append((layers, values, bool(meta.get("keep_local"))))
        else:
            job.overwrite(layers, values, bool(meta.get("keep_local")))
        return done
    if op == "train_import":  # the layout train_export(state=True) of the whole span produces
        count = len(job.params)
        if len(tensors) != 3 * count + 2:
            raise ValueError("LoRA state count mismatch")
        values, moments, steps = tensors[:count], tensors[count : 3 * count], tensors[3 * count]
        job.grads.clear()
        job.inflight.clear()
        job.pending.clear()
        job.exported.clear()
        job.snapshot = None
        for i, parameter in enumerate(job.params):
            parameter.copy_(values[i])
            if job.options.get("optimizer", "adamw") == "adamw" and float(steps[i]) > 0:
                job.optimizer.state[parameter] = dict(
                    step=torch.tensor(float(steps[i])),
                    exp_avg=moments[2 * i].to(parameter.device).clone(),
                    exp_avg_sq=moments[2 * i + 1].to(parameter.device).clone(),
                )
            else:
                job.optimizer.state.pop(parameter, None)
        job.since = {layer: [0, 0] for layer in job.layers}  # imported work is another chain's
        job.step = meta["step"]
        return done
    raise ValueError(f"Unknown LoRA training op {op!r}")


# ---------------------------------------------------------------------------
# Connection handler / client side: moving tensors between peers
# ---------------------------------------------------------------------------


def wire_size(parts):
    return sum(part.ByteSize() for part in parts)


async def call(p2p, peer, uid, metadata, tensors=(), *, request_timeout, account=None):
    """One rpc_lora_train call to the worker with base58 peer id `peer`."""
    from bloombee.server.lora import LoRAService

    stub = LoRAService.get_stub(p2p, PeerID.from_base58(peer), namespace=LORA_NAMESPACE)
    packed = MSGPackSerializer.dumps(metadata)
    parts = []
    for tensor in tensors:
        wire = serialize_torch_tensor(tensor.detach().cpu().contiguous(), runtime_pb2.CompressionType.NONE)
        parts.extend(
            runtime_pb2.ExpertRequest(uid=uid, tensors=[part], metadata=packed)
            for part in split_for_streaming(wire, DEFAULT_MAX_MSG_SIZE)
        )
    parts = parts or [runtime_pb2.ExpertRequest(uid=uid, metadata=packed)]
    sent = wire_size(parts)
    await sim_net.send(peer, sent)
    if account is not None:
        await account.account_send(sent)
    response_meta, received = None, 0

    async def stream():
        nonlocal response_meta, received
        async for response in await stub.rpc_lora_train(iter_as_aiter(parts)):
            response_meta = MSGPackSerializer.loads(response.metadata)
            received += response.ByteSize()
            if response.tensors:
                yield response.tensors

    async with timeout(request_timeout):
        result = await deserialize_tensor_stream(stream())
    # A worker that dies can end the stream cleanly: every reply says how many tensors it carries.
    if response_meta is None or len(result) != response_meta.pop("tensor_count", None):
        raise ConnectionError(f"LORA_NO_REPLY: {peer} closed the connection before replying")
    if account is not None:
        account.account_receive(received)
        delay = account.link_delay(received, "down")
        if delay:
            await asyncio.sleep(delay)
    return result, response_meta


def _encode(tensor, codec):
    return lora_codec.encode(tensor, codec) if codec != "none" else (tensor,)


def _decode(parts, codec):
    if codec == "none":
        return parts[0], parts[1:]
    k = lora_codec.wire_count(codec)
    return lora_codec.decode(parts[:k], codec, torch.float16), parts[k:]


class TrainHandler:
    """Per connection-handler process: validates requests and drives the chain."""

    def __init__(self, service):
        self.service = service
        self.order = {}  # job -> [next step the first stage may run, failed flag, epoch]
        self.changed = None

    def _condition(self):
        if self.changed is None:
            self.changed = asyncio.Condition()
        return self.changed

    def _runtime(self, backends, meta):
        pool = backends[0].lora_pool

        async def submit(op, first=None, *rest, **extra):
            first = torch.empty(1, 1, 1) if first is None else first
            return await pool.submit_task(first, {**meta, "op": op, **extra}, *rest, priority=2.0)

        return submit

    async def _peer(self, hop, metadata, tensors):
        peer, uid = hop
        handler = self.service.handler
        return await call(handler._p2p, peer, uid, metadata, tensors, request_timeout=handler.request_timeout)

    async def microbatch(self, submit, metadata, first, labels):
        """This stage's part of one microbatch. Returns (input gradient, loss sum, token count)."""
        route, codec = metadata.get("route") or [], metadata.get("codec", "none")
        depth, mb = metadata.get("depth", 0), metadata["mb"]
        seed = (metadata["seed"] + mb * 7919 + depth * 1000003) % 2**31
        common = dict(mb=mb, seed=seed)
        if not route:
            dx, loss, count = await submit(
                "train_last", first, labels,
                total_tokens=metadata["total_tokens"], grad_scale=metadata["grad_scale"], **common,
            )  # fmt: skip
            return dx, float(loss), int(count)
        cache_id = uuid.uuid4().hex
        try:
            output, cached = await submit("train_forward", first, cache_id=cache_id, **common)
            forwarded = {**metadata, "op": "train_mb", "route": route[1:], "depth": depth + 1}
            tensors, response = await self._peer(route[0], forwarded, [*_encode(output, codec), labels])
            grad, _ = _decode(tensors, codec)
            recompute = () if bool(cached) else (first,)
            (dx,) = await submit("train_backward", grad, *recompute, cache_id=cache_id, **common)
        except BaseException:
            await submit("train_release", cache_id=cache_id)
            raise
        return dx, response["loss_sum"], response["tokens"]

    async def apply(self, submit, metadata):
        """Two passes along the chain: sum the squared gradient norms going down, then clip and
        step coming back up (every stage uses the same coefficient, as one optimizer would)."""
        route = metadata.get("route") or []
        (stats,) = await submit(
            "train_prepare", micro_batches=metadata["micro_batches"], grad_scale=metadata["grad_scale"]
        )
        sumsq = metadata.get("sumsq", 0.0) + float(stats[0])
        finite = metadata.get("finite", True) and bool(stats[1])
        if route:
            forwarded = {**metadata, "op": "train_apply", "route": route[1:], "sumsq": sumsq, "finite": finite}
            _, result = await self._peer(route[0], forwarded, ())
        else:
            norm = sumsq**0.5 if finite else float("inf")
            clip = metadata.get("clip")
            coef = min(1.0, clip / (norm + 1e-6)) if clip and finite else 1.0
            result = dict(coef=coef, skip=not finite, norm=norm if finite else -1.0)
        await submit(
            "train_commit", coef=result["coef"], skip=result["skip"], lr=metadata.get("lr"),
            grad_scale=metadata["grad_scale"], tokens=metadata["total_tokens"],
        )  # fmt: skip
        return result

    async def step(self, submit, metadata, ids, labels):
        """First stage: one whole optimizer step, with the microbatches pipelined down the chain."""
        job, step = metadata["job"], metadata["step"]
        condition = self._condition()
        async with condition:  # steps may be requested ahead; they run strictly in order
            epoch = self.order[job][2] if job in self.order else None

            def stale():  # failed, or realigned since this request arrived
                return self.order[job][1] or self.order[job][2] != epoch

            await condition.wait_for(lambda: job not in self.order or stale() or self.order[job][0] >= step)
            if job in self.order and (stale() or self.order[job][0] != step):
                raise ValueError(f"LORA_STEP_ORDER: step {step} cannot run (an earlier step failed or repeated)")
        try:
            count = min(metadata["micro_batches"], len(ids))
            chunks = list(zip(ids.chunk(count), labels.chunk(count)))
            total = int((labels[:, 1:] != -100).sum())
            if total == 0:
                raise ValueError("A training step needs at least one target token")
            shared = {**metadata, "total_tokens": total, "micro_batches": len(chunks)}
            # By default every microbatch may be in the chain at once: GPUs stay busy even on slow
            # links, and the activation budget drops kept graphs (recomputed later) if memory is short.
            limit = asyncio.Semaphore(metadata.get("max_in_flight") or len(chunks))

            async def one(mb, chunk):
                async with limit:
                    _, loss, _ = await self.microbatch(submit, {**shared, "mb": mb, "depth": 0}, *chunk)
                    return loss

            began = time.perf_counter()
            results = await asyncio.gather(*(one(i, c) for i, c in enumerate(chunks)), return_exceptions=True)
            for result in results:  # raised only after every microbatch finished or failed
                if isinstance(result, BaseException):
                    raise result
            computed = time.perf_counter()
            applied = await self.apply(submit, shared)
        except BaseException:
            async with condition:
                if job in self.order and self.order[job][2] == epoch:
                    self.order[job][1] = True
                condition.notify_all()
            raise
        async with condition:
            if job in self.order and self.order[job][2] == epoch:
                self.order[job][0] = step + 1
            condition.notify_all()
        return dict(
            loss_sum=sum(results), tokens=total, norm=applied["norm"], skipped=applied["skip"],
            compute_s=computed - began, apply_s=time.perf_counter() - computed,
        )  # fmt: skip

    async def serve(self, backends, uid, tensors, metadata):
        """Returns (output tensors, response metadata)."""
        op, job = metadata.get("op"), metadata.get("job")
        if op not in TRAIN_OPS or not isinstance(job, str) or len(job) != 32:
            raise ValueError("Invalid LoRA training request")
        step = metadata.get("step", 0)
        if not isinstance(step, int) or step < 0:
            raise ValueError("Invalid LoRA training step")
        base = dict(uid=uid, job=job, step=step, training=bool(metadata.get("training", True)), seed=0)
        submit = self._runtime(backends, base)
        if op == "train_run":
            if len(tensors) != 2 or tensors[0].shape != tensors[1].shape or tensors[0].ndim != 2:
                raise ValueError("train_run takes token ids and labels of shape [batch, sequence]")
            return (), await self.step(submit, metadata, *tensors)
        if op == "train_mb":
            codec = metadata.get("codec", "none")
            if codec not in lora_codec.CODECS:
                raise ValueError("Unknown LoRA boundary codec")
            x, rest = _decode(tensors, codec)
            dx, loss, count = await self.microbatch(submit, metadata, x, rest[0])
            return _encode(dx, codec), dict(loss_sum=loss, tokens=count)
        if op == "train_apply":
            return (), await self.apply(submit, metadata)
        extra = {k: metadata[k] for k in ("config", "options", "layers", "state", "keep_local") if k in metadata}
        outputs = await submit(op, None, *tensors, **extra)
        if op in ("train_open", "train_align", "train_import"):
            condition = self._condition()
            async with condition:
                previous = self.order.get(job)
                self.order[job] = [step, False, previous[2] + 1 if previous else 0]
                condition.notify_all()
        if op == "train_close":
            self.order.pop(job, None)
        if op in ("train_export", "train_info"):
            return outputs, {}
        return (), {}


async def handle_stream(service, requests, context):
    """Body of LoRAService.rpc_lora_train."""
    handler = service.handler
    async with timeout(handler.request_timeout):
        uid, tensors, metadata = await handler._gather_inputs(requests, context)
        names = uid.split(" ")
        indices = [int(name.rsplit(".", 1)[1]) for name in names]
        if len(set(names)) != len(names) or indices != list(range(indices[0], indices[0] + len(indices))):
            raise ValueError("LoRA layers must be a contiguous ordered span")
        backends = [handler.module_backends[name] for name in names]
        if any(getattr(b, "lora_pool", None) is None for b in backends):
            raise RuntimeError("Enable BLOOMBEE_ENABLE_LORA=1 on every worker")
        if getattr(service, "_train", None) is None:
            service._train = TrainHandler(service)
        outputs, response = await service._train.serve(backends, uid, tensors, metadata)
        packed = MSGPackSerializer.dumps({**response, "tensor_count": len(outputs)})
        messages = []
        for tensor in outputs:
            wire = serialize_torch_tensor(tensor.detach().cpu().contiguous(), runtime_pb2.CompressionType.NONE)
            messages.extend(
                runtime_pb2.ExpertResponse(tensors=[part], metadata=packed)
                for part in split_for_streaming(wire, DEFAULT_MAX_MSG_SIZE)
            )
        messages = messages or [runtime_pb2.ExpertResponse(metadata=packed)]
        await sim_net.send(context.remote_id, wire_size(messages))
        for message in messages:
            yield message

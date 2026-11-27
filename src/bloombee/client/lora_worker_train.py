"""Client driver for worker-resident LoRA training, with a DiLoCo syncer.

The workers of each chain own the adapters and their optimizer (server/lora_train.py). The client
sends token ids, receives losses and, when there are several chains, acts as the DiLoCo syncer:
it keeps the global adapters, merges what the chains learned and sends the result back.

    model = DistributedLoRA(base, LoRAConfig(..., freeze_a=True))
    trainer = WorkerLoRATrainer(model, chains=2, sync_period=8, sync_mode="decoupled")
    trainer.fit(lambda chain, step: batches[chain][step], steps=100)
    trainer.pull_global()          # global adapters -> model
    model.save_pretrained(path)
    trainer.close()
"""

import asyncio
import dataclasses
import time
import uuid
from types import SimpleNamespace
from typing import Optional

import torch
from hivemind.moe.client.remote_expert_worker import RemoteExpertWorker

from bloombee.data_structures import ServerState
from bloombee.server import lora_train
from bloombee.utils import diloco, sim_link
from bloombee.utils.dht import get_remote_module_infos
from bloombee.utils.hivemind_compat import get_logger

logger = get_logger(__name__)


@dataclasses.dataclass
class WorkerTrainConfig:
    chains: int = 1
    micro_batches: int = 4
    optimizer: str = "adamw"  # inner optimizer on the workers: "adamw" or "sgd"
    lr: float = 2e-4
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    clip: Optional[float] = 1.0  # global gradient norm per chain; None disables
    grad_scale: float = 1024.0  # loss scale against fp16 activation-gradient underflow
    max_in_flight: Optional[int] = None  # microbatches inside a chain at once (default: all of them)
    codec: str = "none"  # activation / gradient codec between workers (utils/lora_codec)
    lookahead: int = 1  # steps requested ahead, so a chain never waits for the client
    # DiLoCo (only matters with chains > 1)
    sync_period: int = 8  # H: inner steps between two syncs of a fragment; 0 = only at the end
    sync_mode: str = "decoupled"  # "blocking": all chains stop and sync; "decoupled": never wait
    quorum: int = 1  # K: chains that must have reached a step before its fragments are merged
    grace: bool = True  # wait a little for stragglers after the quorum (decoupled)
    outer_lr: float = 1.0
    outer_momentum: float = 0.0  # Nesterov momentum of the outer optimizer
    merge: str = "avg"  # "avg" or "rda"
    keep_local: bool = False  # on overwrite, keep what the chain learned after its export
    fragments_per_span: int = 1
    # failures
    request_timeout: float = 600.0
    recovery_timeout: float = 300.0
    step_retries: int = 5  # a chain that fails the same step more often than this is dropped
    seed: int = 0

    def __post_init__(self):
        if self.chains < 1 or self.micro_batches < 1 or self.lookahead < 0 or self.sync_period < 0:
            raise ValueError("chains and micro_batches must be positive; lookahead, sync_period non-negative")
        if self.sync_mode not in ("blocking", "decoupled"):
            raise ValueError("sync_mode must be 'blocking' or 'decoupled'")
        if not 1 <= self.quorum <= self.chains:
            raise ValueError("quorum must be between 1 and the number of chains")


@dataclasses.dataclass
class Stage:
    peer: str  # base58 peer id
    start: int
    end: int


class WorkerLoRATrainer:
    def __init__(self, model, config: Optional[WorkerTrainConfig] = None, *, routes=None, **options):
        """`routes`: optionally the chains themselves, as lists of (peer id, start, end)."""
        self.model = model
        self.config = config or WorkerTrainConfig(**options)
        self.sequence = model.remote_layers
        self.manager = self.sequence.sequence_manager
        self.num_layers = len(self.sequence.adapters)
        self.width = model.lora_config.trainable_per_target * len(model.lora_config.target_modules)
        self.routes = routes
        self.chains = []
        self.jobs = [uuid.uuid4().hex for _ in range(self.config.chains)]
        self.theta = []  # global adapters per fragment (fp32, CPU)
        self.fragments = []
        self.grad_scale = self.config.grad_scale
        self.history = dict(steps=[], syncs=[], recoveries=[], snapshots=[])
        self.completed = [0] * self.config.chains
        self.alive = [True] * self.config.chains
        self.finished = [False] * self.config.chains  # done with the current fit()
        self._pool = None  # [next index, end] when the chains draw batches from a shared pool
        self._snapshot_every = 0
        self.started = None

    # ----- plumbing ---------------------------------------------------------------------------

    def _run(self, coroutine):
        return RemoteExpertWorker.run_coroutine(coroutine)

    def _uid(self, start, end):
        return " ".join(self.manager.block_uids[start:end])

    async def _call(self, stage, chain, op, tensors=(), *, timeout=None, **metadata):
        metadata = dict(op=op, job=self.jobs[chain], **metadata)
        return await lora_train.call(
            self.manager.state.p2p,
            stage.peer,
            self._uid(stage.start, stage.end),
            metadata,
            tensors,
            request_timeout=timeout or self.config.request_timeout,
            account=sim_link,
        )

    def _initial(self, start, end):
        span = SimpleNamespace(start=start, end=end)
        return [p.detach().float().cpu().clone() for p in self.sequence.span_parameters(span)]

    def _global_slice(self, start, end):
        """The global adapters of layers [start, end), flattened in span_parameters order."""
        values = []
        for (first, last), tensors in zip(self.fragments, self.theta):
            for layer in range(first, last):
                if start <= layer < end:
                    offset = (layer - first) * self.width
                    values.extend(tensors[offset : offset + self.width])
        return values

    # ----- discovery and setup ----------------------------------------------------------------

    def _servers(self):
        """{peer id: (set of block indices, public name)} of every online worker."""
        infos = get_remote_module_infos(self.manager.dht, self.manager.block_uids, latest=True)
        servers = {}
        for index, info in enumerate(infos):
            for peer, server in info.servers.items():
                if server.state != ServerState.ONLINE:
                    continue
                blocks, _ = servers.setdefault(str(peer), (set(), server.public_name or ""))
                blocks.add(index)
        return servers

    def _discover(self):
        servers = self._servers()
        used, chains = set(), []
        for m in range(self.config.chains):
            chain, current = [], 0
            while current < self.num_layers:
                options = []
                for peer, (blocks, name) in servers.items():
                    if peer in used or current not in blocks:
                        continue
                    end = current
                    while end in blocks:
                        end += 1
                    options.append((-end, name, peer))
                if not options:
                    raise ValueError(
                        f"Only {m} complete chains of distinct workers are online; {self.config.chains} requested"
                    )
                negative_end, _, peer = min(options)
                used.add(peer)
                chain.append(Stage(peer, current, -negative_end))
                current = -negative_end
            chains.append(chain)
        return chains

    def start(self):
        if self.routes is not None:
            if len(self.routes) != self.config.chains:
                raise ValueError("Give one route per chain")
            self.chains = [[Stage(str(p), s, e) for p, s, e in route] for route in self.routes]
        else:
            self.chains = self._discover()
        for chain in self.chains:
            edges = [0, *(stage.end for stage in chain)]
            if [stage.start for stage in chain] != edges[:-1] or edges[-1] != self.num_layers:
                raise ValueError("Each chain must cover all layers with consecutive spans")
        boundaries = [stage.end for chain in self.chains for stage in chain]
        self.fragments = diloco.fragment_ranges(boundaries, self.num_layers, self.config.fragments_per_span)
        self.theta = [self._initial(start, end) for start, end in self.fragments]
        period = max(1, self.config.sync_period)
        self.offsets = diloco.offsets(len(self.fragments), period) if self.config.sync_mode == "decoupled" else None
        self.outer = diloco.OuterOptimizer(self.config.outer_lr, self.config.outer_momentum)
        self.grace = diloco.GraceWindow()

        async def open_all():
            await asyncio.gather(
                *(self._open(stage, m, 0) for m, chain in enumerate(self.chains) for stage in chain)
            )

        self._run(open_all())
        self.started = time.perf_counter()
        logger.info(
            "Worker-side training chains: "
            + "; ".join(" -> ".join(f"{s.peer[-6:]}[{s.start}:{s.end}]" for s in c) for c in self.chains)
        )

    def _options(self):
        c = self.config
        return dict(
            optimizer=c.optimizer, lr=c.lr, betas=list(c.betas), eps=c.eps, weight_decay=c.weight_decay
        )

    async def _open(self, stage, chain, step):
        await self._call(
            stage, chain, "train_open", self._global_slice(stage.start, stage.end),
            config=self.model.lora_config.to_dict(), options=self._options(), step=step,
        )  # fmt: skip

    # ----- one step ---------------------------------------------------------------------------

    async def _step(self, chain, step, batch):
        ids, labels = batch if isinstance(batch, tuple) else (batch, batch)
        c = self.config
        stages = self.chains[chain]
        began = time.perf_counter()
        _, result = await self._call(
            stages[0], chain, "train_run", (ids.long(), labels.long()),
            step=step,
            route=[[s.peer, self._uid(s.start, s.end)] for s in stages[1:]],
            micro_batches=c.micro_batches,
            max_in_flight=c.max_in_flight,
            clip=c.clip,
            lr=c.lr,
            grad_scale=self.grad_scale,
            codec=c.codec,
            training=bool(self.model.training),
            seed=(c.seed * 1000003 + chain * 999983 + step * 7907) % 2**31,
        )  # fmt: skip
        result["seconds"] = time.perf_counter() - began
        return result

    async def _run_window(self, chain, begin, end, batch_fn):
        """Run steps [begin, end) of one chain, keeping `lookahead` requests queued at the chain.
        With a shared batch pool the chain stops early once the pool is empty."""
        inflight, batches, queued, done = {}, {}, begin, begin
        previous = time.perf_counter()
        failures = 0  # consecutive failures of the same step
        while done < end and self.alive[chain]:
            while queued < end and queued - done <= self.config.lookahead:
                if queued not in batches:  # a redone step gets the same batch
                    if self._pool is None:
                        batches[queued] = batch_fn(chain, queued)
                    elif self._pool[0] < self._pool[1]:
                        batches[queued] = batch_fn(self._pool[0])
                        self._pool[0] += 1
                    else:
                        end = queued
                        break
                inflight[queued] = asyncio.ensure_future(self._step(chain, queued, batches[queued]))
                queued += 1
            if done >= end:
                break
            try:
                result = await inflight.pop(done)
            except Exception as error:
                for task in inflight.values():
                    task.cancel()
                await asyncio.gather(*inflight.values(), return_exceptions=True)
                inflight.clear()
                failures += 1
                if failures > self.config.step_retries or not await self._recover(chain, done, error):
                    self.alive[chain] = False
                    await self._notify()
                    return
                queued = done
                previous = time.perf_counter()
                continue
            failures = 0
            now = time.perf_counter()
            self.grace.observe_step(now - previous)
            if result["skipped"]:
                self.grad_scale = max(1.0, self.grad_scale / 2)
                logger.warning(f"chain {chain} step {done}: non-finite gradient, step skipped")
            self.history["steps"].append(
                dict(
                    chain=chain, step=done, time=now - self.started, interval=now - previous,
                    loss=result["loss_sum"] / result["tokens"], tokens=result["tokens"], norm=result["norm"],
                    compute_s=result["compute_s"], apply_s=result["apply_s"], skipped=result["skipped"],
                )  # fmt: skip
            )
            previous = now
            batches.pop(done, None)
            done += 1
            self.completed[chain] = done
            await self._notify()
            await self._maybe_snapshot()
        self.finished[chain] = True
        await self._notify()

    async def _notify(self):
        if self._progress is not None:
            async with self._progress:
                self._progress.notify_all()

    # ----- DiLoCo syncer ----------------------------------------------------------------------

    def _stage_holding(self, chain, layer):
        return next(s for s in self.chains[chain] if s.start <= layer < s.end)

    async def _export(self, chain, fragment):
        start, end = self.fragments[fragment]
        stage = self._stage_holding(chain, start)
        tensors, _ = await self._call(stage, chain, "train_export", layers=[start, end])
        tokens, steps, _ = tensors[-1].tolist()
        return tensors[:-1], tokens, steps

    async def _set(self, chain, fragment):
        start, end = self.fragments[fragment]
        stage = self._stage_holding(chain, start)
        await self._call(
            stage, chain, "train_set", self.theta[fragment], layers=[start, end], keep_local=self.config.keep_local
        )

    async def _sync_fragment(self, fragment, members, after=None):
        if after is not None:
            await asyncio.gather(after, return_exceptions=True)
        began = time.perf_counter()
        exports = await asyncio.gather(*(self._export(m, fragment) for m in members), return_exceptions=True)
        got = [(m, e) for m, e in zip(members, exports) if not isinstance(e, BaseException)]
        for m, error in zip(members, exports):
            if isinstance(error, BaseException):
                logger.warning(f"sync of fragment {fragment}: chain {m} did not answer: {error!r}")
        if not got:
            return
        learners = [e[0] for _, e in got]
        weights = [diloco.weight(e[1], e[2]) for _, e in got]
        delta = diloco.merge(self.theta[fragment], learners, weights, self.config.merge)
        if delta is None:  # nobody trained since the last sync
            return
        self.theta[fragment] = self.outer.step(fragment, self.theta[fragment], delta)
        targets = [m for m in range(self.config.chains) if self.alive[m]]
        sent = await asyncio.gather(*(self._set(m, fragment) for m in targets), return_exceptions=True)
        for m, error in zip(targets, sent):
            if isinstance(error, BaseException):
                logger.warning(f"sync of fragment {fragment}: chain {m} did not take the update: {error!r}")
        seconds = time.perf_counter() - began
        self.grace.observe_sync(seconds)
        self.history["syncs"].append(
            dict(
                time=time.perf_counter() - self.started, fragment=fragment, members=[m for m, _ in got],
                weights=weights, seconds=seconds, drift=float(sum(d.pow(2).sum() for d in delta) ** 0.5),
            )  # fmt: skip
        )

    async def _sync_all(self):
        members = [m for m in range(self.config.chains) if self.alive[m]]
        await asyncio.gather(*(self._sync_fragment(p, members) for p in range(len(self.fragments))))

    async def _syncer(self, begin, end, final_sync=True):
        """Decoupled DiLoCo: at global step t merge the fragments due then, once a quorum of chains
        has reached t (plus a short grace period). Chains never wait for this. Every live chain
        contributes what it has trained since the fragment's last sync (weighted by that amount),
        so a straggler's work is used rather than overwritten."""
        period, quorum = self.config.sync_period, self.config.quorum
        pending = {}
        last = end if final_sync else end + 1  # a final sync covers the end itself
        for t in range(begin + 1, last):
            due = [p for p, offset in enumerate(self.offsets) if t % period == offset % period]
            if not due:
                continue

            def reached(step=t):
                return [m for m in range(self.config.chains) if self.alive[m] and self.completed[m] >= step]

            def needed():
                return min(quorum, sum(self.alive))

            def possible(step=t):  # chains that have reached `step` or still can
                return [
                    m for m in range(self.config.chains)
                    if self.alive[m] and (self.completed[m] >= step or not self.finished[m])
                ]  # fmt: skip

            async with self._progress:
                await self._progress.wait_for(lambda: len(reached()) >= needed() or len(possible()) < max(1, needed()))
                if self.config.grace and len(reached()) < len(possible()):
                    try:
                        await asyncio.wait_for(
                            self._progress.wait_for(lambda: len(reached()) >= len(possible())), self.grace.seconds()
                        )
                    except asyncio.TimeoutError:
                        pass
            if len(reached()) < max(1, needed()):
                break  # too few chains can get this far: the final sync covers the rest
            if t + period < end and len(reached(t + period)) >= needed():
                continue  # the syncer is a whole period behind: the next sync of these fragments covers this one
            members = [m for m in range(self.config.chains) if self.alive[m]]
            for p in due:
                pending[p] = asyncio.ensure_future(self._sync_fragment(p, members, pending.get(p)))
        await asyncio.gather(*pending.values())

    # ----- failures ---------------------------------------------------------------------------

    async def _ping(self, stage, chain):
        try:
            await self._call(stage, chain, "train_info", timeout=10)
            return True
        except Exception:
            return False

    async def _recover(self, chain, step, error):
        """Replace dead stages (state copied from a healthy replica of the same span, else the
        global adapters with a fresh optimizer) and rewind the chain to redo `step`."""
        began = time.perf_counter()
        logger.warning(f"chain {chain} failed at step {step}: {str(error)[:300]}; recovering")
        replaced, delay = [], 1.0
        while time.perf_counter() - began < self.config.recovery_timeout:
            try:
                for s, stage in enumerate(self.chains[chain]):
                    if await self._ping(stage, chain):
                        continue
                    servers = await asyncio.get_event_loop().run_in_executor(None, self._servers)
                    busy = {x.peer for c in self.chains for x in c if x is not stage}
                    options = sorted(  # other workers first: the failed one may still be announced
                        (peer == stage.peer, name, peer)
                        for peer, (blocks, name) in servers.items()
                        if peer not in busy and blocks.issuperset(range(stage.start, stage.end))
                    )
                    new = None
                    for _, _, peer in options:
                        candidate = Stage(peer, stage.start, stage.end)
                        try:
                            await asyncio.wait_for(self._open(candidate, chain, step), 15)
                        except Exception as failure:
                            logger.debug(f"cannot open {peer[-6:]}: {failure!r}")
                            continue
                        new = candidate
                        break
                    if new is None:
                        raise RuntimeError(f"no free worker for layers {stage.start}:{stage.end}")
                    source = await self._copy_state(chain, new, step)
                    self.chains[chain][s] = new
                    replaced.append(dict(stage=s, peer=new.peer, state_from=source))
                for stage in self.chains[chain]:
                    await self._call(stage, chain, "train_align", step=step)
                seconds = time.perf_counter() - began
                self.history["recoveries"].append(
                    dict(chain=chain, step=step, seconds=seconds, replaced=replaced,
                         time=time.perf_counter() - self.started, error=str(error)[:200])  # fmt: skip
                )
                logger.info(f"chain {chain} recovered in {seconds:.1f}s")
                return True
            except Exception as failure:
                logger.info(f"chain {chain}: recovery attempt failed: {str(failure)[:200]}")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 15)
        logger.error(f"chain {chain} could not be recovered; continuing without it")
        return False

    async def _copy_state(self, chain, new, step):
        for donor, stages in enumerate(self.chains):
            if donor == chain or not self.alive[donor]:
                continue
            for stage in stages:
                if (stage.start, stage.end) != (new.start, new.end):
                    continue
                try:
                    state, _ = await self._call(stage, donor, "train_export", state=True)
                    await self._call(new, chain, "train_import", state[:-1] + [state[-1][2:].clone()], step=step)
                    return f"chain {donor}"
                except Exception as failure:
                    logger.warning(f"state copy from chain {donor} failed: {failure!r}")
        return "global adapters"

    # ----- training ---------------------------------------------------------------------------

    async def _maybe_snapshot(self):
        """Every `snapshot_every` steps counted over all chains, keep a copy of the global adapters."""
        done = sum(self.completed)
        if not self._snapshot_every or done % self._snapshot_every:
            return
        if self.config.chains == 1:  # the chain's own adapters, fetched alongside training
            values = []
            for stage in self.chains[chain]:
                tensors, _ = await self._call(stage, chain, "train_export")
                values.extend(tensors[:-1])
        else:
            values = [t.clone() for t in self._global_slice(0, self.num_layers)]
        self.history["snapshots"].append(dict(time=time.perf_counter() - self.started, step=done, adapters=values))

    async def _fit(self, batch_fn, steps, final_sync):
        c = self.config
        self._progress = asyncio.Condition()
        several = c.chains > 1
        self.finished = [False] * c.chains
        begin, end = min(self.completed), max(self.completed) + steps
        if several and c.sync_mode == "blocking":
            current = begin
            while current < end:
                stop = end if not c.sync_period else min(end, (current // c.sync_period + 1) * c.sync_period)
                await asyncio.gather(*(self._run_window(m, current, stop, batch_fn) for m in range(c.chains)))
                if (c.sync_period and stop % c.sync_period == 0) or (final_sync and stop == end):
                    await self._sync_all()
                current = stop
        else:
            tasks = [
                self._run_window(m, self.completed[m], self.completed[m] + steps, batch_fn) for m in range(c.chains)
            ]
            if several and c.sync_period:
                tasks.append(self._syncer(begin, end, final_sync))
            await asyncio.gather(*tasks)
            if several and final_sync:
                await self._sync_all()
        if not any(self.alive):
            raise RuntimeError("Every training chain failed")
        if not several:  # one chain: its adapters are the model
            values = []
            for stage in self.chains[0]:
                tensors, _ = await self._call(stage, 0, "train_export")
                values.extend(tensors[:-1])
            position = 0
            for p, (start, stop) in enumerate(self.fragments):
                count = (stop - start) * self.width
                self.theta[p] = [t.clone() for t in values[position : position + count]]
                position += count

    def fit(self, batch_fn, steps, *, final_sync=True, snapshot_every=0, shared=False):
        """Train `steps` more steps per chain. `batch_fn(chain, step)` returns token ids [batch, seq]
        (or (ids, labels)). Afterwards the global adapters hold the result.

        With shared=True (decoupled only) the chains instead draw from one pool of `steps` batches,
        `batch_fn(index)`, until it is empty, so faster chains do more of the work."""
        if shared and self.config.chains > 1 and self.config.sync_mode != "decoupled":
            raise ValueError("A shared batch pool needs sync_mode='decoupled' (chains advance independently)")
        if self.started is None:
            self.start()
        self._snapshot_every = snapshot_every
        self._pool = [0, steps] if shared else None
        self._run(self._fit(batch_fn, steps, final_sync))
        return self.history

    def train_step(self, batches):
        """One step on every chain (`batches`: one tensor per chain, or one tensor for one chain),
        syncing if it is due. Returns the mean loss over chains."""
        if torch.is_tensor(batches):
            batches = [batches]
        before = len(self.history["steps"])
        self.fit(lambda chain, step: batches[chain], 1, final_sync=False)
        losses = [s["loss"] for s in self.history["steps"][before:]]
        return sum(losses) / len(losses)

    @torch.no_grad()
    def pull_global(self, values=None):
        """Copy the global adapters (or a snapshot's) into the client model."""
        values = values if values is not None else self._global_slice(0, self.num_layers)
        parameters = self.sequence.span_parameters(SimpleNamespace(start=0, end=self.num_layers))
        for parameter, value in zip(parameters, values):
            parameter.copy_(value)

    def close(self):
        async def close_all():
            await asyncio.gather(
                *(
                    self._call(stage, m, "train_close", timeout=15)
                    for m, chain in enumerate(self.chains)
                    for stage in chain
                    if self.alive[m]
                ),
                return_exceptions=True,
            )

        if self.chains:
            self._run(close_all())

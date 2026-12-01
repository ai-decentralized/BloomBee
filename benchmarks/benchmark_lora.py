"""LoRA fine-tuning benchmark with an accuracy gate.

Starts a private DHT and local workers on the GPUs you name, trains LoRA through BloomBee
and reports throughput, a time and bytes breakdown, GPU memory and the loss curve. With
--reference it then trains the same adapter on the same batches with HuggingFace + PEFT on
one GPU and compares the loss curves and the held-out loss (the accuracy gate).

  # real model, 2 pipeline stages, PEFT parity
  python benchmarks/benchmark_lora.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --gpus 0,1 \
      --batch 4 --seq 512 --steps 30 --reference --output out/tinyllama

  # random checkpoint (nothing downloaded), simulated 50 ms / 200 Mbit/s links
  python benchmarks/benchmark_lora.py --random 8,2048,32000 --gpus 0,1 --sim-link 50,200 --output out/wan

  # worker-resident training: 2 chains x 2 stages, Decoupled DiLoCo every 8 steps, internet
  # topology, one chain on GPUs 2.5x slower, a worker killed after 60 s and restarted
  python benchmarks/benchmark_lora.py --mode worker --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
      --gpus 0,0,1,1 --topology hybrid --stages 2 --chains 2 --freeze-a --sync-period 8 \
      --net benchmarks/topologies/wan.json --speeds 1,1,2.5,2.5 --fail 2@60:20 --output out/diloco

Training data: --data JSONL with {"text": ...}; otherwise this repository's own docs and
source code (deterministic, no download). A random checkpoint trains on random tokens.

Workers are only launched on GPUs that look idle; the check repeats before each launch.
"""

import argparse
import hashlib
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def nvidia_smi(query, section="gpu"):
    out = subprocess.run(
        ["nvidia-smi", f"--query-{section}={query}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [[cell.strip() for cell in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def assert_gpus_idle(gpus, max_mem_mib=1000, max_util=10, attempts=4):
    """Refuse to use a GPU that anyone else is using (retries: utilization lags a finished job)."""
    for attempt in range(attempts):
        try:
            return _check_idle(gpus, max_mem_mib, max_util)
        except RuntimeError:
            if attempt == attempts - 1:
                raise
            time.sleep(8)


def _check_idle(gpus, max_mem_mib, max_util):
    rows = {int(r[0]): r for r in nvidia_smi("index,uuid,memory.used,utilization.gpu")}
    busy = {r[0] for r in nvidia_smi("gpu_uuid,pid", section="compute-apps")}
    for gpu in gpus:
        if gpu not in rows:
            raise RuntimeError(f"GPU {gpu} does not exist on this machine")
        _, uuid_, mem, util = rows[gpu]
        if int(mem) > max_mem_mib or int(util) > max_util or uuid_ in busy:
            raise RuntimeError(f"GPU {gpu} is not idle (mem={mem} MiB, util={util}%, busy={uuid_ in busy})")


# Fix the client's visible GPU and the simulated link before torch / bloombee are imported.
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--gpus", default="0")
_pre.add_argument("--client-gpu", type=int, default=None)
_pre.add_argument("--sim-link", default="")
_pre.add_argument("--net", default="")
_pre.add_argument("--skip-idle-check", action="store_true")
_known, _ = _pre.parse_known_args()
_GPUS = [int(g) for g in _known.gpus.split(",")]
_CLIENT_GPU = _known.client_gpu if _known.client_gpu is not None else _GPUS[0]
if "--help" not in sys.argv and "-h" not in sys.argv:
    if not _known.skip_idle_check:
        assert_gpus_idle(sorted(set(_GPUS + [_CLIENT_GPU])))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_CLIENT_GPU)
    if _known.sim_link:
        os.environ["BLOOMBEE_SIM_LINK"] = _known.sim_link

import torch  # noqa: E402

from bloombee import AutoDistributedModelForCausalLM, DistributedLoRA, LoRAConfig  # noqa: E402
from bloombee.data_structures import ServerState  # noqa: E402
from bloombee.utils import sim_link  # noqa: E402
from bloombee.utils.dht import get_remote_module_infos  # noqa: E402
from bloombee.utils.hivemind_compat import DHT  # noqa: E402


def make_random_checkpoint(path, layers, hidden, vocab, seq):
    from transformers import LlamaConfig, LlamaForCausalLM

    marker = path / "bench_config.json"
    spec = dict(layers=layers, hidden=hidden, vocab=vocab)
    if marker.exists() and json.loads(marker.read_text()) == spec:
        return
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(173)
    config = LlamaConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=hidden * 11 // 4 // 64 * 64,
        num_hidden_layers=layers,
        num_attention_heads=hidden // 128,
        num_key_value_heads=max(1, hidden // 512),
        max_position_embeddings=max(4096, seq * 2),
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).half().save_pretrained(path)
    marker.write_text(json.dumps(spec))


def build_dataset(args, vocab):
    """Return (train, eval) LongTensors of shape [n, seq]. The held-out sequences are the same for
    every run with the same data, seed and --eval-batches, whatever it trains on."""
    generator = torch.Generator().manual_seed(args.seed)
    chains = args.chains if args.mode == "worker" else 1  # each chain trains on its own batches
    split = args.batch * (args.warmup + args.steps) * chains
    held = args.batch * args.eval_batches
    needed = split + held
    if args.random:
        data = torch.randint(0, vocab, (needed, args.seq), generator=generator)
        data = torch.cat((data[held:], data[:held]))  # held-out: the first draws of every run
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        if args.data:
            texts = [json.loads(line)["text"] for line in args.data.read_text().splitlines() if line.strip()]
        else:
            files = sorted(REPO.glob("*.md")) + sorted((REPO / "src").rglob("*.py"))
            texts = [f.read_text(errors="ignore") for f in files]
        tokens = []
        for text in texts:
            tokens.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
            if tokenizer.eos_token_id is not None:
                tokens.append(tokenizer.eos_token_id)
        count = len(tokens) // args.seq
        if count < needed:
            raise ValueError(f"Corpus has {count} sequences of {args.seq}; need {needed}")
        chunks = torch.tensor(tokens[: count * args.seq]).view(count, args.seq)
        order = torch.randperm(count, generator=generator)
        # Held-out from the end of the shuffle, training data from its start.
        data = torch.cat((chunks[order[:split]], chunks[order[count - held :]]))
    return data[:split], data[split:]


class Swarm:
    def __init__(self, args, model_path, out, layers):
        self.args, self.model_path, self.out, self.layers = args, model_path, out, layers
        self.prefix = "lorabench_" + uuid.uuid4().hex[:10]
        self.dht = DHT(start=True, host_maddrs=["/ip4/127.0.0.1/tcp/0"], use_relay=False)
        self.peers = [str(a) for a in self.dht.get_visible_maddrs()]
        self.processes, self.logs = [], []
        self.net = (out / "net.json").resolve() if args.net else None
        self.net_peers = {}

    def plan(self):
        """(gpu, start, end) per worker. split: one pipeline over all GPUs; full: whole-model
        replicas; hybrid: --stages spans x (len(--gpus) / stages) replicas. A GPU may be listed
        more than once (several workers on one GPU, e.g. with BLOOMBEE_SIM_COMPUTE)."""
        if self.args.topology == "full":
            return [(gpu, 0, self.layers) for gpu in _GPUS[: self.args.replicas]]
        stages = len(_GPUS) if self.args.topology == "split" else self.args.stages
        if stages < 1 or len(_GPUS) % stages:
            raise ValueError("hybrid topology needs len(--gpus) divisible by --stages")
        cuts = [round(i * self.layers / stages) for i in range(stages + 1)]
        return [(gpu, cuts[i % stages], cuts[i % stages + 1]) for i, gpu in enumerate(_GPUS)]

    def start(self):
        self.layout = self.plan()
        if self.args.speeds and len(self.args.speeds.split(",")) != len(self.layout):
            raise ValueError(f"--speeds needs one factor per worker ({len(self.layout)})")
        if self.net is not None:
            self._write_net({})
        checked = set()
        for index, (gpu, _, _) in enumerate(self.layout):
            if gpu not in checked and not self.args.skip_idle_check and gpu != _CLIENT_GPU:
                assert_gpus_idle([gpu])
            checked.add(gpu)
        for index in range(len(self.layout)):
            self.processes.append(self.spawn(index))
        self.wait_online()
        return self.layout

    def spawn(self, index):
        gpu, start, end = self.layout[index]
        log = (self.out / f"worker-{index}.log").open("a")
        self.logs.append(log)
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "BLOOMBEE_ENABLE_LORA": "1",
            "BLOOMBEE_ENABLE_SPEC_PRUNER": "0",
            "BLOOMBEE_ENABLE_MICROBATCH_PIPELINE": "0",
            "BLOOMBEE_LOSSLESS_WRAPPER": "0",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            **dict(kv.split("=", 1) for kv in self.args.worker_env),
        }
        env.pop("BLOOMBEE_SIM_LINK", None)  # the single shared link is a client-side knob
        if self.args.speeds:
            factor = float(self.args.speeds.split(",")[index])
            simulated = env.get("BLOOMBEE_SIM_COMPUTE")
            if simulated:  # emulated math: scale the calibrated times
                env["BLOOMBEE_SIM_COMPUTE"] = ",".join(str(float(x) * factor) for x in simulated.split(","))
            else:  # real math: pad every task
                env["BLOOMBEE_LORA_SLOWDOWN"] = str(factor)
        if self.net is not None:
            env.update(BLOOMBEE_SIM_NET=str(self.net), BLOOMBEE_SIM_NODE=f"w{index:02d}")
        command = [
            sys.executable, "-m", "bloombee.cli.run_server", str(self.model_path),
            "--block_indices", f"{start}:{end}",
            "--dht_prefix", self.prefix,
            "--public_name", f"w{index:02d}",
            "--num_handlers", "1",
            "--batch_size", "2",
            "--torch_dtype", "float16",
            "--throughput", "100",
            "--update_period", "1",
            "--expiration", "30",
            "--inference_max_length", "64",
            "--attn_cache_tokens", "128",
            "--max_batch_size", "1048576",
            "--balance_quality", "0",
            "--no_auto_relay",
            "--host_maddrs", "/ip4/127.0.0.1/tcp/0",
            "--skip_reachability_check",
            "--cache_gpu_percent", "100",
            "--w_gpu_percent", "100",
            "--initial_peers", *self.peers,
            *self.args.worker_args,
        ]  # fmt: skip
        return subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def online_peers(self):
        """{worker index: [peer ids]} announced as ONLINE (a killed worker lingers until expiry)."""
        uids = [f"{self.prefix}.{i}" for i in range(self.layers)]
        peers, counts = {}, []
        for info in get_remote_module_infos(self.dht, uids, latest=True):
            online = [(p, s) for p, s in info.servers.items() if s.state == ServerState.ONLINE]
            counts.append(len(online))
            for peer, server in online:
                if server.public_name and server.public_name.startswith("w"):
                    peers.setdefault(int(server.public_name[1:]), set()).add(str(peer))
        return peers, counts

    def wait_online(self):
        expected = [sum(start <= i < end for _, start, end in self.layout) for i in range(self.layers)]
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in self.processes):
                raise RuntimeError(f"A worker exited early; see {self.out}/worker-*.log")
            peers, counts = self.online_peers()
            if all(o >= e for o, e in zip(counts, expected)):
                if self.net is not None:
                    self._write_net(peers)
                return
            time.sleep(1)
        raise TimeoutError("Workers did not come online in 20 minutes")

    def _write_net(self, peers):
        config = json.loads(Path(self.args.net).read_text())
        missing = {"client", *(f"w{i:02d}" for i in range(len(self.layout)))} - set(config["nodes"])
        if missing:
            raise ValueError(f"{self.args.net} lacks nodes {sorted(missing)}")
        known = self.net_peers
        for index, ids in peers.items():
            known.update({peer: f"w{index:02d}" for peer in ids})
        config["peers"] = known
        temporary = self.net.with_suffix(".tmp")
        temporary.write_text(json.dumps(config))
        temporary.replace(self.net)

    def kill(self, index):
        process = self.processes[index]
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    def restart(self, index, timeout=300):
        before = self.online_peers()[0].get(index, set())
        self.processes[index] = self.spawn(index)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self.processes[index].poll() is None:
            peers = self.online_peers()[0]
            if peers.get(index, set()) - before:
                if self.net is not None:
                    self._write_net(peers)
                return True
            time.sleep(1)
        return False

    def stop(self):
        for process in self.processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
        for process in self.processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for log in self.logs:
            log.close()
        self.dht.shutdown()


class FailureInjector(threading.Thread):
    """Kills workers on a schedule ("index@seconds[:restart_delay]") or at random (Poisson with
    a mean time between interruptions per worker), and restarts them."""

    def __init__(self, swarm, args):
        super().__init__(daemon=True)
        self.swarm, self.events, self.stop_flag = swarm, [], threading.Event()
        schedule = []
        for item in args.fail:
            index, rest = item.split("@")
            at, _, delay = rest.partition(":")
            schedule.append((float(at), int(index), float(delay or args.restart_delay)))
        if args.mtbi > 0:
            rng, now = random.Random(args.seed), 0.0
            while now < args.fail_horizon:
                now += rng.expovariate(len(swarm.layout) / args.mtbi)
                schedule.append((now, rng.randrange(len(swarm.layout)), rng.expovariate(1 / args.restart_delay)))
        self.schedule = sorted(schedule)

    def run(self):
        start, pending = time.perf_counter(), []  # pending: (restart time, worker)
        todo = list(self.schedule)
        while not self.stop_flag.is_set():
            now = time.perf_counter() - start
            if todo and now >= todo[0][0]:
                _, index, delay = todo.pop(0)
                if self.swarm.processes[index].poll() is None:
                    self.swarm.kill(index)
                    pending.append((now + delay, index))
                    self.events.append(dict(time=round(now, 1), worker=index, event="killed"))
                    print(f"failure injector: killed worker {index} at {now:.1f}s", flush=True)
            for item in [p for p in pending if now >= p[0]]:
                pending.remove(item)
                online = self.swarm.restart(item[1])
                at = round(time.perf_counter() - start, 1)
                self.events.append(dict(time=at, worker=item[1], event="restarted" if online else "restart failed"))
                print(f"failure injector: restarted worker {item[1]} at {at}s (online={online})", flush=True)
            time.sleep(0.2)

    def finish(self):
        self.stop_flag.set()
        self.join(timeout=60)
        return self.events


class GpuSampler(threading.Thread):
    """Mean utilisation and peak memory of the benchmark's own GPUs."""

    def __init__(self, gpus):
        super().__init__(daemon=True)
        self.util = {g: [] for g in gpus}
        self.mem = {g: 0 for g in gpus}
        self.stop_flag = threading.Event()

    def run(self):
        while not self.stop_flag.is_set():
            try:
                for index, util, mem in nvidia_smi("index,utilization.gpu,memory.used"):
                    index = int(index)
                    if index in self.util:
                        self.util[index].append(int(util))
                        self.mem[index] = max(self.mem[index], int(mem))
            except Exception:
                pass
            time.sleep(0.25)

    def finish(self):
        self.stop_flag.set()
        self.join()
        return (
            {g: round(statistics.mean(v), 1) if v else None for g, v in self.util.items()},
            dict(self.mem),
        )


STEP_WINDOWS = []


def run_training(model, params, train, args, *, timed, snapshots=None):
    """Identical loop for BloomBee and the PEFT reference. Returns per-step losses and times.
    `snapshots` (a list) collects the adapters every --eval-every timed steps, outside the timing."""
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    losses, times, transfer = [], [], []
    micro = max(1, args.micro_batches)
    train_step = getattr(model, "train_step", None) if args.use_train_step else None
    for step, ids in enumerate(train.split(args.batch)):
        ids = ids.cuda()
        torch.cuda.synchronize()
        before = sim_link.snapshot()
        begin = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if train_step is not None:
            extra = {} if args.client_grad_scale == 1 else dict(grad_scale=args.client_grad_scale)
            loss = float(train_step(ids, labels=ids, micro_batches=micro, **extra))
        else:
            loss = 0.0
            for chunk in ids.split(max(1, len(ids) // micro)):
                out = model(input_ids=chunk, labels=chunk, use_cache=False)
                scale = len(chunk) / len(ids)
                (out.loss * scale).backward()
                loss += float(out.loss.detach()) * scale
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        STEP_WINDOWS.append((begin, begin + elapsed))
        after = sim_link.snapshot()
        losses.append(loss)
        if timed and step >= args.warmup:
            times.append(elapsed)
            transfer.append({k: after[k] - before[k] for k in after})
            if snapshots is not None and args.eval_every and len(times) % args.eval_every == 0:
                snapshots.append(
                    dict(time=sum(times), step=len(times), adapters=[p.detach().cpu().clone() for p in params])
                )
        if step % 5 == 0 or step == len(train) // args.batch - 1:
            print(f"step={step} loss={loss:.5f} time={elapsed:.3f}s", flush=True)
    return losses, times, transfer


def _last_step_calls(calls, times):
    """Every LoRA RPC of the last timed step as [op, start, end, tensors], relative to step start."""
    if not calls or not STEP_WINDOWS:
        return None
    begin, end = STEP_WINDOWS[-1]
    rows = sorted((c for c in calls if begin <= c[1] <= end), key=lambda c: c[1])
    return dict(
        step_s=round(end - begin, 3),
        calls=[dict(op=str(op), start=round(a - begin, 3), end=round(b - begin, 3), tensors=n) for op, a, b, n in rows],
    )


def _span_load(route_log, warmup):
    """Microbatches each worker span served over the timed steps (balance check)."""
    if len(STEP_WINDOWS) <= warmup:
        return {}
    cutoff, load = STEP_WINDOWS[warmup][0], {}
    for stamp, route in route_log:
        if stamp >= cutoff:
            for span in route:
                load[span] = load.get(span, 0) + 1
    return dict(sorted(load.items()))


@torch.no_grad()
def evaluate(model, data, batch):
    total, count = 0.0, 0
    for ids in data.split(batch):
        ids = ids.cuda()
        for attempt in range(3):  # a dropped reply must not discard a whole benchmark run
            try:
                loss = float(model(input_ids=ids, labels=ids, use_cache=False).loss)
                break
            except Exception as error:
                if attempt == 2:
                    raise
                print(f"evaluation batch failed, retrying: {error!r}", flush=True)
        total += loss * len(ids)
        count += len(ids)
    return total / max(count, 1)


def net_bytes(path, offset=0):
    """Bytes sent over the emulated network since file position `offset`: client links vs the rest."""
    totals = dict(client=0, between_workers=0)
    if path.exists():
        with path.open() as f:
            f.seek(offset)
            for line in f:
                src, dst, size = line.split()
                totals["client" if "client" in (src, dst) else "between_workers"] += int(size)
    return totals


def evaluate_curve(model, snapshots, held_out, args, tokens_at):
    """Held-out loss of every snapshot, as [{time_s, tokens, eval_loss}] (evaluated afterwards, so
    it does not disturb the timings)."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    final = [p.detach().clone() for p in parameters]
    curve = []
    model.eval()
    for snapshot in snapshots:
        with torch.no_grad():
            for parameter, value in zip(parameters, snapshot["adapters"]):
                parameter.copy_(value)
        curve.append(
            dict(
                time_s=round(snapshot["time"], 2), tokens=tokens_at(snapshot),
                eval_loss=round(evaluate(model, held_out, args.batch), 5),
            )  # fmt: skip
        )
    with torch.no_grad():
        for parameter, value in zip(parameters, final):
            parameter.copy_(value)
    return curve


def run_worker_mode(lora, train, held_out, args, swarm):
    """Worker-resident training (client/lora_worker_train.py). Returns report fields and losses."""
    from bloombee.client.lora_worker_train import WorkerLoRATrainer, WorkerTrainConfig

    chains = args.chains
    config = WorkerTrainConfig(
        chains=chains, micro_batches=args.micro_batches, optimizer=args.inner_optimizer, lr=args.lr,
        weight_decay=0.0, clip=1.0, grad_scale=args.grad_scale, codec=args.boundary_compression,
        lookahead=args.lookahead, max_in_flight=args.max_in_flight, sync_period=args.sync_period,
        sync_mode=args.sync_mode, quorum=args.quorum, grace=not args.no_grace, outer_lr=args.outer_lr,
        outer_momentum=args.outer_momentum, merge=args.merge, keep_local=args.keep_local,
        fragments_per_span=args.fragments_per_span, request_timeout=args.request_timeout,
        recovery_timeout=args.recovery_timeout, seed=args.seed,
    )  # fmt: skip
    batches = train.view(args.warmup + args.steps, chains, args.batch, args.seq)

    def batch_fn(chain, step):
        return batches[step, chain]

    trainer = WorkerLoRATrainer(lora, config)
    trainer.start()
    began = time.perf_counter()
    if args.warmup:
        trainer.fit(batch_fn, args.warmup, final_sync=False)
    warmup_s = time.perf_counter() - began
    stats = args.output / "net-stats.txt"
    offset = stats.stat().st_size if stats.exists() else 0
    before = sim_link.snapshot()
    injector = FailureInjector(swarm, args)
    sampler = GpuSampler(sorted(set(_GPUS + [_CLIENT_GPU])))
    sampler.start()
    injector.start()
    started, base = time.perf_counter(), time.perf_counter() - trainer.started
    if args.balance:  # one pool of batches: faster chains train on more of it
        pool = train[args.warmup * chains * args.batch :].view(-1, args.batch, args.seq)
        history = trainer.fit(lambda index: pool[index], len(pool), snapshot_every=args.eval_every, shared=True)
    else:
        history = trainer.fit(batch_fn, args.steps, snapshot_every=args.eval_every)
    wall = time.perf_counter() - started
    util, memory = sampler.finish()
    failures = injector.finish()
    after = sim_link.snapshot()
    trainer.pull_global()
    steps = [s for s in history["steps"] if s["step"] >= args.warmup]
    per_chain = {}
    for chain in range(chains):
        mine = [s for s in steps if s["chain"] == chain]
        if mine:
            per_chain[chain] = dict(
                steps=len(mine),
                step_interval_s_median=round(statistics.median(s["interval"] for s in mine), 4),
                compute_s_median=round(statistics.median(s["compute_s"] for s in mine), 4),
                apply_s_median=round(statistics.median(s["apply_s"] for s in mine), 4),
                finished_s=round(max(s["time"] for s in mine) - base, 2),
            )
    done = len({(s["chain"], s["step"]) for s in steps})
    syncs = [s for s in history["syncs"] if s["time"] >= base]
    tokens = args.batch * args.seq
    report = dict(
        wall_time_s=round(wall, 2), warmup_s=round(warmup_s, 2), steps_done=done,
        tokens_per_s=round(done * tokens / wall, 1),
        step_time_s_median=round(statistics.median(s["interval"] for s in steps), 4),
        per_chain=per_chain,
        syncs=dict(
            count=len(syncs),
            mean_seconds=round(statistics.mean(s["seconds"] for s in syncs), 4) if syncs else None,
            mean_members=round(statistics.mean(len(s["members"]) for s in syncs), 2) if syncs else None,
        ),
        skipped_steps=sum(s["skipped"] for s in steps),
        recoveries=history["recoveries"], failures=failures, chains_alive=trainer.alive,
        client_bytes=dict(
            sent=after["bytes_sent"] - before["bytes_sent"],
            received=after["bytes_received"] - before["bytes_received"],
        ),
        net_bytes=net_bytes(stats, offset),
        gpu_util_mean_pct=util, gpu_peak_mem_mib=memory,
        losses=[round(s["loss"], 5) for s in sorted(steps, key=lambda s: (s["step"], s["chain"]))],
        fragments=trainer.fragments,
        chains=[[f"{s.peer[-6:]}:{s.start}-{s.end}" for s in chain] for chain in trainer.chains],
    )  # fmt: skip

    def tokens_at(snapshot):
        return tokens * sum(1 for s in steps if s["time"] <= base + snapshot["time"])

    os.environ.pop("BLOOMBEE_SIM_NET", None)  # evaluation is not part of the benchmark
    for snapshot in history["snapshots"]:
        snapshot["time"] -= base
    final = dict(time=wall, adapters=trainer._global_slice(0, trainer.num_layers))
    report["curve"] = evaluate_curve(
        lora, [*history["snapshots"], final], held_out, args, tokens_at
    )
    trainer.pull_global()
    lora.save_pretrained(args.output / "final-adapter")
    trainer.close()
    # every step including warmup, in step order, to line up with the single-GPU reference
    return report, [s["loss"] for s in sorted(history["steps"], key=lambda s: s["step"])]


def run_reference(model_path, adapter_dir, train, held_out, args, *, freeze_a=False):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.reference_dtype)
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, attn_implementation="sdpa").cuda()
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)
    for name, parameter in model.named_parameters():
        if ".lora_" in name:
            parameter.data = parameter.data.float()
        if freeze_a and ".lora_A" in name:
            parameter.requires_grad_(False)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    losses, _, _ = run_training(model, params, train, args, timed=False)
    model.eval()
    return losses, evaluate(model, held_out, args.batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", default="0", help="comma-separated idle GPUs hosting workers")
    parser.add_argument("--client-gpu", type=int, default=None, help="client GPU (default: first of --gpus)")
    parser.add_argument("--skip-idle-check", action="store_true")
    parser.add_argument("--topology", choices=("split", "full", "hybrid"), default="split")
    parser.add_argument("--replicas", type=int, default=1, help="full topology: worker replicas")
    parser.add_argument("--stages", type=int, default=1, help="hybrid topology: pipeline stages per replica")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="HF id or local path of a LLaMA/Qwen3 checkpoint")
    source.add_argument("--random", help="random LLaMA checkpoint: layers,hidden,vocab")
    parser.add_argument("--data", type=Path, help='JSONL {"text": ...}; default: this repo\'s text')
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--micro-batches", dest="micro_batches", type=int, default=1)
    parser.add_argument("--use-train-step", action="store_true", help="use DistributedLoRA.train_step if present")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--eval-batches", dest="eval_batches", type=int, default=4)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--freeze-a", dest="freeze_a", action="store_true",
                        help="frozen-A LoRA: A from a seed, only B trains/travels; the reference freezes A too")
    parser.add_argument("--boundary-compression", dest="boundary_compression", default="none",
                        help="opt-in lossy activation codec: none, int8, hadamard-int8")
    parser.add_argument("--adapter-wire", dest="adapter_wire", default="float32", choices=("float32", "bfloat16"))
    parser.add_argument("--replica-sync", dest="replica_sync", default=None, choices=("peer", "client"),
                        help="replicated spans: peer (default) or client-mediated adapter/gradient exchange")
    parser.add_argument("--sim-link", default="", help="'<latency_ms>,<mbit>' simulated client link")
    parser.add_argument("--reference", action="store_true", help="also train HF+PEFT and compare (accuracy gate)")
    parser.add_argument("--no-full-reference", action="store_true", help="skip the full-LoRA run with --freeze-a")
    parser.add_argument("--reference-dtype", dest="reference_dtype", default="float16", choices=("float16", "float32"),
                        help="base weights of the PEFT reference; float32 shows which side loses precision")
    parser.add_argument("--mode", choices=("client", "worker"), default="client",
                        help="client: adapters and optimizer on the client; worker: on the workers (chains)")
    parser.add_argument("--chains", type=int, default=1, help="worker mode: independently training chains")
    parser.add_argument("--sync-period", dest="sync_period", type=int, default=8, help="DiLoCo H (0: end only)")
    parser.add_argument("--sync-mode", dest="sync_mode", choices=("blocking", "decoupled"), default="decoupled")
    parser.add_argument("--quorum", type=int, default=1)
    parser.add_argument("--no-grace", action="store_true")
    parser.add_argument("--balance", action="store_true",
                        help="worker mode: chains share one pool of steps x chains batches (faster chains do more)")
    parser.add_argument("--outer-lr", dest="outer_lr", type=float, default=1.0)
    parser.add_argument("--outer-momentum", dest="outer_momentum", type=float, default=0.0)
    parser.add_argument("--merge", choices=("avg", "rda"), default="avg")
    parser.add_argument("--keep-local", dest="keep_local", action="store_true")
    parser.add_argument("--fragments-per-span", dest="fragments_per_span", type=int, default=1)
    parser.add_argument("--inner-optimizer", dest="inner_optimizer", choices=("adamw", "sgd"), default="adamw")
    parser.add_argument("--grad-scale", dest="grad_scale", type=float, default=1024.0, help="worker mode")
    parser.add_argument("--client-grad-scale", dest="client_grad_scale", type=float, default=1.0,
                        help="client mode with --use-train-step: train_step(grad_scale=...)")
    parser.add_argument("--lookahead", type=int, default=1)
    parser.add_argument("--max-in-flight", dest="max_in_flight", type=int, default=None)
    parser.add_argument("--request-timeout", dest="request_timeout", type=float, default=600)
    parser.add_argument("--recovery-timeout", dest="recovery_timeout", type=float, default=300)
    parser.add_argument("--eval-every", dest="eval_every", type=int, default=0,
                        help="held-out loss curve: snapshot the adapters every N timed steps")
    parser.add_argument("--net", default="", help="network topology JSON (see utils/sim_net.py)")
    parser.add_argument("--speeds", default="", help="per-worker slowdown factors, e.g. 1,1,1.6,4")
    parser.add_argument("--fail", nargs="*", default=[], help="kill workers: index@seconds[:restart_delay]")
    parser.add_argument("--mtbi", type=float, default=0.0, help="random failures: mean seconds between per worker")
    parser.add_argument("--restart-delay", dest="restart_delay", type=float, default=20.0)
    parser.add_argument("--fail-horizon", dest="fail_horizon", type=float, default=3600.0)
    parser.add_argument("--worker-env", nargs="*", default=[], help="extra KEY=VALUE env for workers")
    parser.add_argument("--worker-args", nargs=argparse.REMAINDER, default=[], help="extra run_server args (last)")
    parser.add_argument("--label", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reference and args.mode == "worker" and args.chains > 1:
        parser.error("--reference compares one trainer on the same batches: use it with --chains 1")
    args.output.mkdir(parents=True, exist_ok=True)
    for stale in ("result.json", "net-stats.txt"):
        (args.output / stale).unlink(missing_ok=True)

    if args.random:
        layers, hidden, vocab = (int(x) for x in args.random.split(","))
        model_path = (args.output.parent / f"random-{layers}-{hidden}-{vocab}").resolve()
        make_random_checkpoint(model_path, layers, hidden, vocab, args.seq)
        model_path = str(model_path)
    else:
        from transformers import AutoConfig

        model_path = args.model
        config = AutoConfig.from_pretrained(model_path)
        layers, vocab = config.num_hidden_layers, config.vocab_size
    train, held_out = build_dataset(args, vocab)

    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    report = dict(
        label=args.label,
        commit=git.stdout.strip() or ((REPO / ".commit").read_text().strip() if (REPO / ".commit").exists() else ""),
        args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        devices=[r[1] for r in nvidia_smi("index,name")],
        held_out_sha256=hashlib.sha256(held_out.numpy().tobytes()).hexdigest()[:16],
        tokens_per_step=args.batch * args.seq,
        status="running",
    )
    swarm = Swarm(args, model_path, args.output, layers)
    if swarm.net is not None:  # this process is the network node "client"
        os.environ["BLOOMBEE_SIM_NET"] = str(swarm.net)
        os.environ["BLOOMBEE_SIM_NET_STATS"] = str((args.output / "net-stats.txt").resolve())
    try:
        plan = swarm.start()
        report["plan"] = [dict(gpu=g, blocks=f"{s}:{e}") for g, s, e in plan]
        print("workers online:", report["plan"], flush=True)
        client = AutoDistributedModelForCausalLM.from_pretrained(
            model_path,
            dht_prefix=swarm.prefix,
            initial_peers=swarm.peers,
            torch_dtype=torch.float16,
            connect_timeout=60,
            request_timeout=1200,
            max_retries=2,
            update_period=1,
        ).cuda()
        torch.manual_seed(args.seed)
        config = LoRAConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
                            target_modules=tuple(args.targets.split(",")),
                            freeze_a=args.freeze_a, a_seed=args.seed)  # fmt: skip
        extra = {}
        if args.boundary_compression != "none":
            extra["boundary_compression"] = args.boundary_compression
        if args.adapter_wire != "float32":
            extra["adapter_wire"] = args.adapter_wire
        if args.replica_sync:
            extra["replica_sync"] = args.replica_sync
        lora = DistributedLoRA(client, config, **extra).cuda().train()
        adapter_dir = args.output / "initial-adapter"
        lora.save_pretrained(adapter_dir)
        params = [p for p in lora.parameters() if p.requires_grad]
        if args.mode == "worker":
            fields, losses = run_worker_mode(lora, train, held_out, args, swarm)
            report.update(fields)
            eval_loss = report["curve"][-1]["eval_loss"]
            report["eval_loss"] = eval_loss
            report["trainable_parameters"] = sum(p.numel() for p in params)
        else:
            route_log = []
            sequence = lora.remote_layers
            if hasattr(sequence, "acquire_route"):
                original_acquire = sequence.acquire_route

                def logged_acquire(*a, **k):
                    route = original_acquire(*a, **k)
                    route_log.append((time.perf_counter(), [f"{str(s.peer_id)[-6:]}:{s.start}-{s.end}" for s in route]))
                    return route

                sequence.acquire_route = logged_acquire
            phases = {}

            def timed_method(obj, name):
                inner = getattr(obj, name)

                def wrapper(*a, **k):
                    t = time.perf_counter()
                    try:
                        return inner(*a, **k)
                    finally:
                        phases[name] = phases.get(name, 0.0) + time.perf_counter() - t

                setattr(obj, name, wrapper)

            if hasattr(sequence, "collect_gradients"):
                timed_method(sequence, "collect_gradients")
            import bloombee.client.lora as client_lora

            misses = {}
            calls = []  # (op, start, end, n_tensors) of every LoRA RPC, to see overlap vs serial phases
            inner_call = client_lora._call_lora

            async def logged_call(manager, span, inputs, metadata):
                t0 = time.perf_counter()
                result = None
                try:
                    result = await inner_call(manager, span, inputs, metadata)
                    return result
                finally:
                    miss = result[1].get("cache_miss") if result else "error"
                    if miss:
                        misses[miss] = misses.get(miss, 0) + 1
                    calls.append((metadata.get("op"), t0, time.perf_counter(), len(inputs)))

            client_lora._call_lora = logged_call
            sampler = GpuSampler(sorted(set(_GPUS + [_CLIENT_GPU])))
            sampler.start()
            snapshots = []
            losses, times, transfer = run_training(lora, params, train, args, timed=True, snapshots=snapshots)
            util, peak_mem = sampler.finish()
            wire = net_bytes(args.output / "net-stats.txt")
            os.environ.pop("BLOOMBEE_SIM_NET", None)  # evaluation is not part of the benchmark
            lora.eval()
            eval_loss = evaluate(lora, held_out, args.batch)
            curve = evaluate_curve(
                lora, snapshots, held_out, args, lambda snap: snap["step"] * args.batch * args.seq
            )
            median = statistics.median(times)
            lora.save_pretrained(args.output / "final-adapter")
            report.update(
                step_time_s_median=round(median, 4),
                step_time_s_all=[round(t, 4) for t in times],
                tokens_per_s=round(args.batch * args.seq / median, 1),
                bytes_per_step=dict(
                    sent=int(statistics.median(t["bytes_sent"] for t in transfer)),
                    received=int(statistics.median(t["bytes_received"] for t in transfer)),
                    calls=int(statistics.median(t["calls"] for t in transfer)),
                ),
                gpu_util_mean_pct=util,
                gpu_peak_mem_mib=peak_mem,
                losses=[round(x, 5) for x in losses],
                eval_loss=round(eval_loss, 5),
                trainable_parameters=sum(p.numel() for p in params),
                routes_last_step=[r for t, r in route_log if STEP_WINDOWS and t >= STEP_WINDOWS[-1][0]],
                call_log_last_step=_last_step_calls(calls, times),
                cache_misses=misses,
                phase_total_s={k: round(v, 3) for k, v in phases.items()},
                span_load=_span_load(route_log, args.warmup),
                wall_time_s=round(sum(times), 2),
                net_bytes=wire,
                curve=curve + [dict(time_s=round(sum(times), 2), tokens=len(times) * args.batch * args.seq,
                                    eval_loss=round(eval_loss, 5))],
            )
        lora.remote_layers.sequence_manager.shutdown()
    except BaseException as error:
        report.update(status="failed", error=repr(error))
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        traceback.print_exc()
        swarm.stop()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # background P2P threads can keep a failed process alive indefinitely
    finally:
        swarm.stop()
    if args.reference:
        os.environ.pop("BLOOMBEE_SIM_NET", None)
        del client, lora
        torch.cuda.empty_cache()
        ref_losses, ref_eval = run_reference(model_path, adapter_dir, train, held_out, args, freeze_a=args.freeze_a)
        diffs = [abs(a - b) for a, b in zip(losses, ref_losses)]
        report["reference"] = dict(
            losses=[round(x, 5) for x in ref_losses],
            eval_loss=round(ref_eval, 5),
            max_abs_loss_diff=round(max(diffs), 5),
            mean_abs_loss_diff=round(statistics.mean(diffs), 5),
            final_train_loss_rel_diff=round(abs(losses[-1] - ref_losses[-1]) / abs(ref_losses[-1]), 5),
            eval_loss_rel_diff=round(abs(eval_loss - ref_eval) / abs(ref_eval), 5),
        )
        report["accuracy_gate_passed"] = report["reference"]["eval_loss_rel_diff"] <= 0.005
        if args.freeze_a and not args.no_full_reference:  # what freezing A costs: the same start, A trainable, on one GPU
            torch.cuda.empty_cache()
            full_losses, full_eval = run_reference(model_path, adapter_dir, train, held_out, args)
            report["reference_full_lora"] = dict(
                losses=[round(x, 5) for x in full_losses],
                eval_loss=round(full_eval, 5),
                frozen_vs_full_eval_rel_diff=round((ref_eval - full_eval) / abs(full_eval), 5),
            )
    report["status"] = "done"
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    keys = ("label", "tokens_per_s", "step_time_s_median", "wall_time_s", "bytes_per_step", "net_bytes", "eval_loss")
    summary = {k: report[k] for k in keys if k in report}
    if "reference" in report:
        summary["reference"] = {k: v for k, v in report["reference"].items() if k != "losses"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

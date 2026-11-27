"""Worker-resident LoRA training on a real private swarm (CUDA).

A tiny random LLaMA (4 layers) is served by 5 workers: two chains of two stages and one spare for
the first stage. Checked:
  1. one chain matches HuggingFace PEFT (frozen A, and full A/B): losses and trained adapters;
  2. two chains syncing every step with inner SGD match one chain on the joint batch;
  3. decoupled DiLoCo (H=3, K=1, staggered fragments) trains: the loss goes down;
  4. a stage killed mid-run is replaced by the spare and every step is applied exactly once.

Run from the checkout:  PYTHONPATH=src python tests/run_lora_worker_train.py --output /tmp/lora_wt
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from bloombee import AutoDistributedModelForCausalLM, DistributedLoRA, LoRAConfig as BBLoRAConfig
from bloombee.client.lora_worker_train import WorkerLoRATrainer
from bloombee.data_structures import ServerState
from bloombee.utils.dht import get_remote_module_infos
from bloombee.utils.hivemind_compat import DHT
from bloombee.utils.lora import PROJECTIONS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_lora_rpc import save_tiny_tokenizer  # noqa: E402

LAYERS = 4
SPANS = [(0, 2), (2, 4), (0, 2), (2, 4), (0, 2)]  # w0..w4; w4 is the spare


def start_worker(args, base_dir, prefix, peers, index, start, end):
    log = (args.output / f"worker-{index}.log").open("w")
    env = {
        **os.environ, "BLOOMBEE_ENABLE_LORA": "1", "BLOOMBEE_ENABLE_SPEC_PRUNER": "0",
        "BLOOMBEE_ENABLE_MICROBATCH_PIPELINE": "0", "BLOOMBEE_LOSSLESS_WRAPPER": "0",
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1",
    }  # fmt: skip
    command = [
        sys.executable, "-m", "bloombee.cli.run_server", str(base_dir.resolve()),
        "--block_indices", f"{start}:{end}", "--dht_prefix", prefix, "--num_handlers", "1", "--batch_size", "2",
        "--torch_dtype", "float16", "--throughput", "100", "--update_period", "1", "--expiration", "30",
        "--inference_max_length", "64", "--attn_cache_tokens", "128", "--max_batch_size", "4096",
        "--balance_quality", "0", "--no_auto_relay", "--host_maddrs", "/ip4/127.0.0.1/tcp/0",
        "--skip_reachability_check", "--cache_gpu_percent", "100", "--w_gpu_percent", "100",
        "--public_name", f"w{index}", "--initial_peers", *peers,
    ]  # fmt: skip
    return subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True), log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This integration test requires a CUDA GPU")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").unlink(missing_ok=True)
    base_dir = args.output / "base"
    torch.manual_seed(173)
    config = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=LAYERS, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=128, attention_dropout=0.0,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=False,
    )  # fmt: skip
    LlamaForCausalLM(config).half().save_pretrained(base_dir)
    save_tiny_tokenizer(base_dir)
    prefix = "lorawt_" + uuid.uuid4().hex[:12]
    dht = DHT(start=True, host_maddrs=["/ip4/127.0.0.1/tcp/0"], use_relay=False)
    peers = [str(a) for a in dht.get_visible_maddrs()]
    processes, logs, managers, report = [], [], [], {}
    try:
        for index, (start, end) in enumerate(SPANS):
            process, log = start_worker(args, base_dir, prefix, peers, index, start, end)
            processes.append(process)
            logs.append(log)
        deadline, uids = time.monotonic() + 300, [f"{prefix}.{i}" for i in range(LAYERS)]
        expected = [sum(s <= i < e for s, e in SPANS) for i in range(LAYERS)]
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("Worker exited; inspect worker-*.log")
            infos = get_remote_module_infos(dht, uids, latest=True)
            online = [sum(s.state == ServerState.ONLINE for s in item.servers.values()) for item in infos]
            if all(o >= e for o, e in zip(online, expected)):
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("Private swarm startup timed out")
        print("Workers ONLINE", flush=True)

        def load_client():
            model = AutoDistributedModelForCausalLM.from_pretrained(
                str(base_dir.resolve()), dht_prefix=prefix, initial_peers=peers, torch_dtype=torch.float16,
                connect_timeout=30, request_timeout=60, max_retries=1, update_period=1,
            ).cuda()  # fmt: skip
            seq = next(m for m in model.modules() if m.__class__.__name__ == "RemoteSequential")
            managers.append(seq.sequence_manager)
            return model

        def lora_model(freeze):
            torch.manual_seed(3)
            return DistributedLoRA(
                load_client(),
                BBLoRAConfig(r=4, lora_alpha=8, target_modules=PROJECTIONS, freeze_a=freeze, a_seed=4),
            ).cuda().train()  # fmt: skip

        generator = torch.Generator().manual_seed(11)
        data = [torch.randint(3, 64, (4, 12), generator=generator) for _ in range(6)]

        # 1. one chain against PEFT
        for freeze in (True, False):
            name = "frozen_a" if freeze else "full_lora"
            model = lora_model(freeze)
            adapter_dir = args.output / f"adapter-{name}"
            model.save_pretrained(adapter_dir)
            reference = PeftModel.from_pretrained(
                AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float16, attn_implementation="sdpa").cuda(),
                adapter_dir, is_trainable=True,
            )  # fmt: skip
            for key, parameter in reference.named_parameters():
                if ".lora_" in key:
                    parameter.data = parameter.data.float()
                if freeze and ".lora_A" in key:
                    parameter.requires_grad_(False)
            reference.train()
            trainable = [p for p in reference.parameters() if p.requires_grad]
            optimizer = torch.optim.SGD(trainable, lr=0.5)
            trainer = WorkerLoRATrainer(model, chains=1, micro_batches=2, optimizer="sgd", lr=0.5, clip=1.0)
            worst = 0.0
            for step, ids in enumerate(data):
                trainer.fit(lambda chain, step_: ids, 1, final_sync=False, snapshot_every=2)
                loss = trainer.history["steps"][-1]["loss"]
                optimizer.zero_grad(set_to_none=True)
                result = reference(ids.cuda(), labels=ids.cuda(), use_cache=False)
                result.loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                worst = max(worst, abs(loss - float(result.loss)))
                assert abs(loss - float(result.loss)) < 2e-3, (name, step, loss, float(result.loss))
            assert [s["step"] for s in trainer.history["snapshots"]] == [2, 4, 6]
            trainer.pull_global()
            ref_params = dict(reference.named_parameters())
            error, moved = 0.0, 0.0
            for key, parameter in model._adapter_state().items():
                ref_key = key.replace(".lora_A.weight", ".lora_A.default.weight").replace(
                    ".lora_B.weight", ".lora_B.default.weight"
                )
                target = ref_params[ref_key].detach()
                error = max(error, float((parameter.detach() - target).abs().max()))
                if ".lora_B" in key:
                    moved = max(moved, float(target.abs().max()))
                torch.testing.assert_close(parameter.detach(), target, rtol=0.02, atol=1e-3)
            assert moved > 10 * error, (name, moved, error)  # the comparison is not vacuous
            trainer.close()
            report[name] = dict(max_loss_error=worst, max_parameter_error=error, largest_b=moved)
            print(name, report[name], flush=True)
            del reference

        # 2. two chains, H=1, inner SGD == one chain on the joint batch
        model = lora_model(True)
        joint = WorkerLoRATrainer(model, chains=1, micro_batches=4, optimizer="sgd", lr=0.5, clip=None)
        joint.start()
        pair = WorkerLoRATrainer(
            lora_model(True), chains=2, micro_batches=2, optimizer="sgd", lr=0.5, clip=None,
            sync_period=1, sync_mode="blocking",
            routes=[[(s.peer, s.start, s.end) for s in chain] for chain in _routes(joint, 2)],
        )  # fmt: skip
        joint_ids = [torch.cat((data[i], data[(i + 3) % 6])) for i in range(4)]
        for ids in joint_ids:  # trainers run one after the other: they share the workers' memory only
            joint.train_step(ids)
        pair.fit(lambda chain, step: joint_ids[step].chunk(2)[chain], 4)
        a, b = joint._global_slice(0, LAYERS), pair._global_slice(0, LAYERS)
        error = max(float((x - y).abs().max()) for x, y in zip(a, b))
        scale = max(float(x.abs().max()) for x in a)
        assert error < 0.02 * scale, (error, scale)
        report["h1_sgd_exactness"] = dict(max_parameter_error=error, largest_value=scale)
        print("h1", report["h1_sgd_exactness"], flush=True)
        joint.close()
        pair.close()

        # 3. decoupled DiLoCo trains: the global adapters (client forward path) fit the data better
        model = lora_model(True)

        @torch.no_grad()
        def held():
            model.eval()
            value = sum(float(model(ids.cuda(), labels=ids.cuda(), use_cache=False).loss) for ids in data[:2]) / 2
            model.train()
            return value

        before = held()
        trainer = WorkerLoRATrainer(
            model, chains=2, micro_batches=2, lr=5e-2, sync_period=3, sync_mode="decoupled", quorum=1,
        )  # fmt: skip
        history = trainer.fit(lambda chain, step: data[chain], 15)
        trainer.pull_global()
        after = held()
        done = sorted((s["chain"], s["step"]) for s in history["steps"])
        assert done == [(c, s) for c in (0, 1) for s in range(15)] and history["syncs"]
        first = [s["loss"] for s in history["steps"] if s["step"] == 0]
        last = [s["loss"] for s in history["steps"] if s["step"] == 14]
        assert max(last) < min(first) - 0.1 and after < before - 0.1, (first, last, before, after)
        report["decoupled"] = dict(
            first_loss=first, last_loss=last, global_loss_before=before, global_loss_after=after,
            syncs=len(history["syncs"]),
        )  # fmt: skip
        print("decoupled", report["decoupled"], flush=True)
        trainer.close()

        # 3b. a shared batch pool: every batch is trained exactly once, split between the chains
        trainer = WorkerLoRATrainer(lora_model(True), chains=2, micro_batches=2, lr=1e-2, sync_period=3, quorum=2)
        taken = []

        def pooled(index):
            taken.append(index)
            return data[index % 6]

        history = trainer.fit(pooled, 11, shared=True)
        assert sorted(taken) == list(range(11)) and len(history["steps"]) == 11, taken
        assert all(n > 0 for n in trainer.completed) and sum(trainer.completed) == 11 and history["syncs"]
        history = trainer.fit(pooled, 4, shared=True)  # chains that stopped at different steps resume
        assert sum(trainer.completed) == 15, trainer.completed
        report["shared_pool"] = dict(steps_per_chain=list(trainer.completed), syncs=len(history["syncs"]))
        print("shared", report["shared_pool"], flush=True)
        trainer.close()

        # 4. kill the first stage of chain 0 mid-run; the spare takes over
        trainer = WorkerLoRATrainer(
            lora_model(True), chains=2, micro_batches=2, lr=1e-2, sync_period=2, sync_mode="decoupled",
            request_timeout=30, recovery_timeout=180,
        )  # fmt: skip
        trainer.start()
        victim = trainer.chains[0][0].peer
        victim_index = _worker_index(dht, uids, victim)
        killed = []

        def batch(chain, step):
            if chain == 0 and step == 4 and not killed:
                os.killpg(processes[victim_index].pid, signal.SIGKILL)
                killed.append(victim_index)
            return data[(step + chain) % 6]

        history = trainer.fit(batch, 10)
        done = [(s["chain"], s["step"]) for s in history["steps"]]
        assert killed and history["recoveries"], "the kill was not noticed"
        assert sorted(done) == [(c, s) for c in (0, 1) for s in range(10)], done
        assert trainer.chains[0][0].peer != victim and all(trainer.alive)
        report["failure"] = dict(killed_worker=killed[0], recoveries=history["recoveries"])
        print("failure", report["failure"], flush=True)
        trainer.close()

        report["status"] = "passed"
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    except BaseException:
        import traceback

        traceback.print_exc()
    finally:
        for manager in managers:
            try:
                manager.shutdown()
            except Exception:
                pass
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
        for process in processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
        for log in logs:
            log.close()
        dht.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if (args.output / "report.json").exists() else 1)


def _routes(trainer, chains):
    """`chains` disjoint chains, none of which uses `trainer`'s workers where avoidable."""
    probe = WorkerLoRATrainer(trainer.model, chains=chains)
    return probe._discover()


def _worker_index(dht, uids, peer):
    infos = get_remote_module_infos(dht, uids, latest=True)
    for info in infos:
        for peer_id, server in info.servers.items():
            if str(peer_id) == peer:
                return int(server.public_name[1:])
    raise ValueError("unknown peer")


if __name__ == "__main__":
    main()

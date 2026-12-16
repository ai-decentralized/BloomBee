from __future__ import annotations

import gc
import math
import multiprocessing as mp
import os
import random
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Union

# Optimize shared memory usage for systems with limited /dev/shm
# Set environment variables before importing PyTorch to limit shared memory allocation
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    # Limit CUDA memory allocator's shared memory usage
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
if "TORCH_SHOW_CPP_STACKTRACES" not in os.environ:
    os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "0"

import psutil
import torch
import torch.mps
from hivemind.moe.server.layers import add_custom_models_from_file
from hivemind.moe.server.runtime import Runtime
from hivemind.proto.runtime_pb2 import CompressionType
from hivemind.utils.logging import get_logger
from transformers import PretrainedConfig

import bloombee
from bloombee.constants import DTYPE_MAP, PUBLIC_INITIAL_PEERS
from bloombee.data_structures import CHAIN_DELIMITER, UID_DELIMITER, ModelInfo, ServerInfo, ServerState, parse_uid
from bloombee.server import block_selection
from bloombee.server.backend import TransformerBackend, merge_inference_pools_inplace
from bloombee.server.block_utils import get_block_size, resolve_block_dtype
from bloombee.server.from_pretrained import load_pretrained_block
from bloombee.server.handler import TransformerConnectionHandler
from bloombee.utils.hivemind_compat import (
    BatchTensorDescriptor,
    DHT,
    MAX_DHT_TIME_DISCREPANCY_SECONDS,
    PeerID,
    get_dht_time,
)
from bloombee.server.memory_cache_manager import KVCacheManager
from bloombee.server.reachability import ReachabilityProtocol, check_direct_reachability, validate_reachability
from bloombee.server.throughput import get_dtype_name, get_server_throughput
from bloombee.server.speculative_pruner.pruner_manager import SpeculativePrunerManager
from bloombee.server.speculative_pruner.utils import PruningConfig, PruningMethod
from bloombee.utils.auto_config import AutoDistributedConfig
from bloombee.utils.cuda_compat import get_cuda_unavailable_diagnostic
from bloombee.utils.convert_block import QuantType, check_device_balance, convert_block
from bloombee.utils.dht import declare_active_modules, get_remote_module_infos
from bloombee.utils.misc import get_size_in_bytes
from bloombee.utils.p2p import get_default_p2p_max_msg_size
from bloombee.utils.ping import PingAggregator
from bloombee.utils.random import sample_up_to
from bloombee.utils.microbatch_config import get_micro_batch_size
from bloombee.utils.version import get_compatible_model_repo
from bloombee.utils.memory_usage import see_memory_usage

from bloombee.flexgen_utils.ExecutionEnv import ExecutionEnv
from bloombee.flexgen_utils.compression import CompressionConfig
from bloombee.flexgen_utils.policy import Policy
from bloombee.flexgen_utils.pytorch_backend import fix_recursive_import
from bloombee.flexgen_utils.utils import ValueHolder, array_1d
from bloombee.utils.microbatch_config import (
    is_microbatch_enabled,
    get_micro_batch_size,
    get_current_path,
    log_config as mbpipe_log_config,
    MBPIPE_LOG_PREFIX,
)
from pynvml import *

# Create dedicated offloading debug logger
import logging
offload_logger = logging.getLogger('bloombee.offloading')
offload_logger.setLevel(logging.INFO)

# def see_memory_usage(message, force=True):
# 	logger = ''
# 	logger += message
# 	nvmlInit()
#  
# 	# nvidia_smi.nvmlInit()
# 	handle = nvmlDeviceGetHandleByIndex(0)
# 	info = nvmlDeviceGetMemoryInfo(handle)
# 	logger += "\n Nvidia-smi: " + str((info.used) / 1024 / 1024 / 1024) + " GB"
# 	
# 	logger += '\n    Memory Allocated: '+str(torch.cuda.memory_allocated() / (1024 * 1024 * 1024)) +'  GigaBytes\n'
# 	logger +=   'Max Memory Allocated: ' + str(
# 		torch.cuda.max_memory_allocated() / (1024 * 1024 * 1024)) + '  GigaBytes\n'
# 	print(logger)

logger = get_logger(__name__)


def _release_weight_copy(module_backends, weight_home=None) -> tuple:
    """Drop the unpacked weight copy of every span; return (MiB freed, tensors dropped).

    The fast path packs its own copy of the span (fused QKV, fused gate|up, one
    contiguous fp16 buffer per matrix) and never reads the original again, so the
    worker holds the model twice: once as the modules it was loaded into, once as
    the packed executor. Dropping the first copy is what lets one node hold a
    bigger model -- the packed copy is the one that has to stay.

    There are two places to look, because models arrive by two different routes:

    * FlexGen-native blocks (the LLaMA/Qwen/Gemma family) keep nothing in
      `parameters()` -- those are meta tensors. The master copy lives in
      `weight_home`, one `ValueHolder` per block whose `val` is the list of that
      block's tensors on the card. `_pack` fused them into new buffers, so the
      list is the copy that can go; `clear()` drops it and the allocator takes
      the memory back.
    * Everything else (Falcon, Mixtral, DeepSeek) keeps real parameters, moved to
      the CPU one by one because `PipelineParallelWrapper` has no `.to()`. Its
      `_param_devices` is rewired to CPU as well, which is the wrapper's existing
      offload path: a forward then streams the weights back per layer. Slow, but
      correct, if anything still asks this worker for the standard path.
    """
    before = torch.cuda.memory_allocated()
    moved = 0
    cpu = torch.device("cpu")

    for backend in module_backends.values():
        module = getattr(backend, "module", None)
        if module is None:
            continue
        devices = getattr(module, "_param_devices", None)
        for name, param in list(module.named_parameters()):
            if param.data.device.type != "cuda":
                continue  # already off the card, or a meta tensor from the FlexGen loader
            param.data = param.data.to(cpu, non_blocking=True)
            moved += 1
            if devices is not None:
                devices[name] = cpu
        if devices:
            module._cpu_offload = True

    for holder in (weight_home or ()):
        values = getattr(holder, "val", None)
        if not values:
            continue
        moved += len(values)
        holder.clear()

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return (before - torch.cuda.memory_allocated()) / (1 << 20), moved


class Server:
    """
    Runs ModuleContainer, periodically checks that the network is balanced,
    restarts the ModuleContainer with other layers if the imbalance is significant
    """

    def __init__(
        self,
        *,
        initial_peers: List[str],
        dht_prefix: Optional[str],
        converted_model_name_or_path: str,
        public_name: Optional[str] = None,
        throughput: Union[float, str],
        num_blocks: Optional[int] = None,
        block_indices: Optional[str] = None,
        num_handlers: int = 8,
        inference_max_length: Optional[int] = None,
        min_batch_size: int = 1,
        max_batch_size: Optional[int] = None,
        w_gpu_percent: int = 100,
        cache_gpu_percent: int = 100,
        max_chunk_size_bytes: int = 256 * 1024 * 1024,
        max_alloc_timeout: float = 600,
        attn_cache_tokens: Optional[int] = None,
        torch_dtype: str = "auto",
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_disk_space: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        compression=CompressionType.NONE,
        stats_report_interval: Optional[int] = None,
        custom_module_path=None,
        update_period: float = 60,
        expiration: Optional[float] = None,
        request_timeout: float = 30 * 60,
        session_timeout: float = 3000 * 60,
        step_timeout: float = 1000 * 60,
        prefetch_batches: int = 1,
        sender_threads: int = 1,
        balance_quality: float = 0.75,
        mean_balance_check_period: float = 120,
        mean_block_selection_delay: float = 5,
        token: Optional[Union[str, bool]] = None,
        quant_type: Optional[QuantType] = None,
        tensor_parallel_devices: Optional[Sequence[torch.device]] = None,
        skip_reachability_check: bool = False,
        reachable_via_relay: Optional[bool] = None,
        use_relay: bool = True,
        use_auto_relay: bool = True,
        adapters: Sequence[str] = (),
        batch_size: int = 1,
        **kwargs,
    ):
        """Create a server with one or more bloom blocks. See run_server.py for documentation."""

        converted_model_name_or_path = get_compatible_model_repo(converted_model_name_or_path)
        self.converted_model_name_or_path = converted_model_name_or_path

        self.num_handlers = num_handlers
        self.compression = compression
        self.stats_report_interval, self.update_period = stats_report_interval, update_period
        self.prefetch_batches, self.sender_threads = prefetch_batches, sender_threads
        self.revision, self.token = revision, token
        kwargs.setdefault("persistent_conn_max_msg_size", get_default_p2p_max_msg_size())

        if custom_module_path is not None:
            add_custom_models_from_file(custom_module_path)

        self.block_config = AutoDistributedConfig.from_pretrained(
            converted_model_name_or_path,
            use_auth_token=token,
            revision=revision,
        )

        if dht_prefix is None:
            dht_prefix = self.block_config.dht_prefix
        assert UID_DELIMITER not in dht_prefix and CHAIN_DELIMITER not in dht_prefix, (
            f"DHT prefix should not contain '{UID_DELIMITER}' or '{CHAIN_DELIMITER}'. "
            f"Please specify another --dht_prefix manually when starting a server"
        )
        self.dht_prefix = dht_prefix

        if expiration is None:
            expiration = max(2 * update_period, MAX_DHT_TIME_DISCREPANCY_SECONDS)
        self.expiration = expiration

        self.request_timeout = request_timeout
        self.session_timeout, self.step_timeout = session_timeout, step_timeout

        self.module_uids = [
            f"{self.dht_prefix}{UID_DELIMITER}{block_index}"
            for block_index in range(self.block_config.num_hidden_layers)
        ]

        if reachable_via_relay is None:
            is_reachable = check_direct_reachability(initial_peers=initial_peers, use_relay=False, **kwargs)
            reachable_via_relay = is_reachable is False  # if can't check reachability (returns None), run a full peer
            logger.info(f"This server is accessible {'via relays' if reachable_via_relay else 'directly'}")
        self.dht = DHT(
            initial_peers=initial_peers,
            start=True,
            num_workers=self.block_config.num_hidden_layers,
            use_relay=use_relay,
            use_auto_relay=use_auto_relay,
            client_mode=False,
            **kwargs,
        )
        self.reachability_protocol = ReachabilityProtocol.attach_to_dht(self.dht) if not reachable_via_relay else None

        visible_maddrs_str = [str(a) for a in self.dht.get_visible_maddrs()]
        if initial_peers == PUBLIC_INITIAL_PEERS:
            logger.info("Connecting to the public swarm")
        else:
            logger.info(f"Connecting to a private swarm, initial peers: {initial_peers}")
        logger.info(f"Running a server on {visible_maddrs_str}")
        self.should_validate_reachability = not skip_reachability_check and initial_peers == PUBLIC_INITIAL_PEERS

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                cuda_diagnostic = get_cuda_unavailable_diagnostic()
                if cuda_diagnostic:
                    logger.warning(cuda_diagnostic)
                device = "cpu"
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device(device.type, index=0)
        self.device = device

        torch_dtype = resolve_block_dtype(self.block_config, DTYPE_MAP[torch_dtype])
        if device.type == "cpu" and torch_dtype == torch.float16:
            raise ValueError(
                f"Type float16 is not supported on CPU. Please use --torch_dtype float32 or --torch_dtype bfloat16"
            )
        if device.type == "mps" and torch_dtype == torch.bfloat16:
            logger.warning(f"Type bfloat16 is not supported on MPS, using float16 instead")
            torch_dtype = torch.float16
        self.torch_dtype = torch_dtype

        if tensor_parallel_devices is None:
            tensor_parallel_devices = (device,)
        self.tensor_parallel_devices = tuple(map(torch.device, tensor_parallel_devices))
        if len(self.tensor_parallel_devices) > 1:
            logger.info(f"Model weights will be split between {', '.join(tensor_parallel_devices)}")
            check_device_balance(self.tensor_parallel_devices)
            if self.block_config.model_type == "llama":
                logger.info(
                    "[TP_LAYOUT] intra-host FlexGen tensor parallelism across %s devices; "
                    "inter-node pipeline parallelism remains span-based",
                    len(self.tensor_parallel_devices),
                )

        # Quantization is disabled by default. Use FlexGen compression internally if needed.
        if quant_type is None:
            quant_type = QuantType.NONE
        self.quant_type = quant_type
        logger.info(f"Model weights are loaded in {get_dtype_name(torch_dtype, quant_type)} format")

        is_multiquery_attn = self.block_config.num_key_value_groups > 1
        if max_batch_size is None:
            max_batch_size = 8192 if is_multiquery_attn else 8192
        if inference_max_length is None:
            inference_max_length = 8192 if is_multiquery_attn else 4096
        self.min_batch_size, self.max_batch_size = min_batch_size, max_batch_size
        self.inference_max_length = inference_max_length
        self.max_chunk_size_bytes = max_chunk_size_bytes
        self.max_alloc_timeout = max_alloc_timeout

        # For attention cache in GPU or RAM
        # Align cache token budget with inference_max_length by default to fit requested allocations
        if attn_cache_tokens is None:
            attn_cache_tokens = self.inference_max_length
        # Per-token KV values per block (K and V), accounting for multi-query heads
        cache_values_per_block = 2 * self.block_config.hidden_size * attn_cache_tokens
        cache_values_per_block //= self.block_config.num_key_value_groups
        self._cache_bytes_per_block = cache_values_per_block * get_size_in_bytes(self.torch_dtype)

        # For disk cache
        self.cache_dir = cache_dir
        self.max_disk_space = max_disk_space
        self.adapters = adapters
        # [FAST-ONLY] Refuse the impossible combination before loading anything: the
        # fast path packs plain weights and has no adapter support, so a worker asked
        # for both would load for a minute and then either ignore the adapters or
        # fall back to the slow path. Say it now, while it is cheap.
        if adapters and os.environ.get("BLOOMBEE_MONOLITHIC", "0") == "1" \
                and os.environ.get("BLOOMBEE_FAST_ONLY", "1") == "1":
            raise RuntimeError(
                "adapters are configured, but this worker runs fast-only "
                "(BLOOMBEE_MONOLITHIC=1 with BLOOMBEE_FAST_ONLY=1, the default): the fast "
                "path packs the plain weights and has no adapter support. Drop "
                "BLOOMBEE_MONOLITHIC=1, or set BLOOMBEE_FAST_ONLY=0 to keep the adapters on "
                "the standard path"
            )

        ##############################################################
        self.env = ExecutionEnv.create(os.path.expanduser("~/.cache/bloombee/flexgen_offload_dir"), device_type=device.type) ##########

        # Policy: keep weights, KV cache, and activations on GPU by default.
        #
        # Micro-batching has two distinct modes:
        # - overlap_only: split execution for overlap, but keep full logical KV capacity
        # - multiplexing: shrink active GPU KV capacity down to micro_batch_size
        #
        # Only multiplexing should reduce policy.gpu_batch_size. Overlap-only must keep
        # full-batch capacity, otherwise handler._allocate_cache() will reject normal
        # client batch sizes before the overlap path even starts.
        from bloombee.utils.microbatch_config import get_micro_batch_size, get_micro_batch_config
        mb_config = get_micro_batch_config()
        micro_batch_size = get_micro_batch_size()

        if mb_config['enabled'] and mb_config.get('gpu_multiplexing', False):
            gpu_batch_size = micro_batch_size
            logger.info(
                f"[POLICY_MB_MULTIPLEX] GPU batch_size={gpu_batch_size} (micro-batch level), "
                f"client can request up to batch_size={batch_size} (handled via offload/prefetch)"
            )
        elif mb_config['enabled']:
            gpu_batch_size = batch_size
            logger.info(
                f"[POLICY_MB_OVERLAP] GPU batch_size={gpu_batch_size} (full logical batch), "
                f"micro_batch_size={micro_batch_size} used for overlap scheduling only"
            )
        else:
            gpu_batch_size = batch_size
            logger.info(f"[POLICY_NO_MB] GPU batch_size={gpu_batch_size} (full batch, micro-batching disabled)")

        if not 0 <= w_gpu_percent <= 100:
            raise ValueError(f"--w_gpu_percent must be in [0, 100], got {w_gpu_percent}")
        if not 0 <= cache_gpu_percent <= 100:
            raise ValueError(f"--cache_gpu_percent must be in [0, 100], got {cache_gpu_percent}")
        self.policy = Policy(
            gpu_batch_size, 1,        # gpu_batch_size controls GPU KV working capacity
            w_gpu_percent, 100 - w_gpu_percent,          # weights: GPU%, CPU%
            cache_gpu_percent, 100 - cache_gpu_percent,  # KV cache: GPU%, CPU%
            100, 0,                   # act_gpu_percent, act_cpu_percent (mixed activation offload is unsupported)
            overlap=True, sep_layer=True, pin_weight=True,
            cpu_cache_compute=False, attn_sparsity=1.0,
            compress_weight=False,
            comp_weight_config=CompressionConfig(num_bits=4, group_size=64, group_dim=0, symmetric=False),
            compress_cache=False,
            comp_cache_config=CompressionConfig(num_bits=4, group_size=64, group_dim=2, symmetric=False),
        )
        ##############################################################

        assert num_blocks is None or block_indices is None, "Please specify num_blocks or block_indices, not both"
        if num_blocks is None and block_indices is None:
            num_blocks = self._choose_num_blocks()
        if num_blocks is not None:
            num_blocks = min(num_blocks, self.block_config.num_hidden_layers)
        if block_indices is not None:
            try:
                start_block, end_block = [int(index.strip()) for index in block_indices.split(":")]
            except Exception as e:
                raise ValueError(f"Failed to parse `--block_indices {block_indices}`, must be start:end (e.g. 0:18)")
            block_indices = range(start_block, end_block)
            num_blocks = len(block_indices)
        self.strict_block_indices, self.num_blocks = block_indices, num_blocks
        # Log compression configuration
        self.policy.log_batch_size_strategy()

        self.weight_home = array_1d(self.num_blocks, ValueHolder)
        self.path = os.path.join(tempfile.gettempdir(), 'data', 'llama_weights')

        enable_spec_pruner = os.environ.get("BLOOMBEE_ENABLE_SPEC_PRUNER", "1") == "1"
        if enable_spec_pruner:
            pruner_method = os.environ.get(
                "BLOOMBEE_SPEC_PRUNER_METHOD",
                PruningMethod.SIMPLE_PROBABILITY.value,
            ).strip().lower()
            config = PruningConfig(method=PruningMethod(pruner_method))
            self.pruner_manager = SpeculativePrunerManager(
                hidden_size=self.block_config.hidden_size,
                vocab_size=self.block_config.vocab_size,
                config=config,
            )
            logger.info(
                "Speculative pruner enabled (lazy init), method=%s",
                pruner_method,
            )
        else:
            self.pruner_manager = None
            logger.info("Speculative pruner disabled via BLOOMBEE_ENABLE_SPEC_PRUNER=0")

        ##############################################################
        
        # see_memory_usage("-----------------------------------------in server: after policy  ")
        
        assert isinstance(throughput, float) or throughput in ["auto", "eval", "dry_run"]
        if throughput in ["auto", "eval", "dry_run"]:
            force_eval = throughput in ["eval", "dry_run"]
            throughput_info = get_server_throughput( # #######
                converted_model_name_or_path,
                self.block_config,
                device,
                torch_dtype,
                self.env, #####
                self.policy, #####
                self.weight_home, #####
                self.path, #####
                num_blocks=num_blocks,
                quant_type=quant_type,
                tensor_parallel_devices=self.tensor_parallel_devices,
                reachable_via_relay=reachable_via_relay,
                force_eval=force_eval,
                cache_dir=cache_dir,
                revision=revision,
                token=token,
                max_disk_space=max_disk_space,
            )
            if throughput == "dry_run":
                logger.info("Finished estimating throughput, exiting")
                sys.exit(0)
        else:
            throughput_info = {"throughput": throughput}
        # see_memory_usage("-----------------------------------------in server: after throughput calculation  ")
        self.server_info = ServerInfo(
            state=ServerState.JOINING,
            public_name=public_name,
            version=bloombee.__version__,
            adapters=tuple(adapters),
            torch_dtype=str(torch_dtype).replace("torch.", ""),
            quant_type=quant_type.name.lower(),
            using_relay=reachable_via_relay,
            **throughput_info,
        )
        self.model_info = ModelInfo(num_blocks=self.block_config.num_hidden_layers)
        if not os.path.isdir(converted_model_name_or_path):
            self.model_info.repository = "https://huggingface.co/" + converted_model_name_or_path

        self.balance_quality = balance_quality
        self.mean_balance_check_period = mean_balance_check_period
        self.mean_block_selection_delay = mean_block_selection_delay

        self.module_container = None
        self.stop = threading.Event()
        
        # 🔍 Batch Size Performance Tracking
        self.batch_size_stats = {
            'total_requests': 0,
            'total_tokens': 0,
            'total_time': 0.0,
            'batch_sizes': [],
            'throughput_history': []
        }
        
        # [MBPIPE] Log micro-batch pipeline configuration at server startup
        mbpipe_log_config(logger, context="Server.__init__")

    def _choose_num_blocks(self) -> int:
        cuda_diagnostic = get_cuda_unavailable_diagnostic() or ""
        assert self.device.type in ("cuda", "mps"), (
            "GPU is not available. If you want to run a CPU-only server, please specify --num_blocks. "
            "CPU-only servers in the public swarm are discouraged since they are much slower"
            + (f"\n\n{cuda_diagnostic}" if cuda_diagnostic else "")
        )
        num_devices = len(self.tensor_parallel_devices) if self.tensor_parallel_devices else 1

        if num_devices > 1:
            assert self.device.type == "cuda", f"Tensor parallelism is not supported on {self.device.type.upper()}"
            memory_per_device = tuple(
                torch.cuda.get_device_properties(device).total_memory for device in self.tensor_parallel_devices
            )
            total_memory = min(memory_per_device) * num_devices
            if max(memory_per_device) / min(memory_per_device) > 1.5:
                raise ValueError(
                    "GPU devices have highly uneven memory, which makes tensor parallelism inefficient. "
                    "Please launch individual servers on each GPU or set --num_blocks manually to "
                    "override this exception."
                )
        elif self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
        else:
            total_memory = psutil.virtual_memory().total

        gib = 1024**3
        # Estimate of GPU memory used in rpc_backward (2 GiB for BLOOM, proportional for other models)
        autograd_memory = 2 * gib * num_devices / 14336 * self.block_config.hidden_size

        block_size = get_block_size(self.block_config, "memory", self.env, self.policy, dtype=self.torch_dtype, quant_type=self.quant_type)
        total_memory_per_block = block_size + self._cache_bytes_per_block
        if self.adapters:


            total_memory_per_block += estimate_adapter_memory_per_block(
                self.block_config,
                self.torch_dtype,
                self.adapters,
                token=self.token,
                cache_dir=self.cache_dir,
                max_disk_space=self.max_disk_space,
            )

        num_blocks = math.floor((total_memory - autograd_memory) / total_memory_per_block)
        assert num_blocks >= 1, "Your GPU does not have enough memory to serve at least one block"

        num_blocks = min(num_blocks, self.block_config.num_hidden_layers)
        logger.info(
            f"Server will fill your GPU memory with {num_blocks} transformer blocks. "
            f"If you want to leave some free GPU memory, please specify a lesser --num_blocks manually"
        )
        return num_blocks

    def run(self):
        while True:
            block_indices = self._choose_blocks()
            self.module_container = ModuleContainer.create(
                dht=self.dht,
                dht_prefix=self.dht_prefix,
                converted_model_name_or_path=self.converted_model_name_or_path,
                block_config=self.block_config,
                env=self.env, #####
                policy=self.policy, #####
                weight_home= self.weight_home, #####
                path=self.path, ######
                server_info=self.server_info,
                model_info=self.model_info,
                pruner_manager = self.pruner_manager,
                block_indices=block_indices,
                num_handlers=self.num_handlers,
                min_batch_size=self.min_batch_size,
                max_batch_size=self.max_batch_size,
                max_chunk_size_bytes=self.max_chunk_size_bytes,
                max_alloc_timeout=self.max_alloc_timeout,
                inference_max_length=self.inference_max_length,
                torch_dtype=self.torch_dtype,
                cache_dir=self.cache_dir,
                max_disk_space=self.max_disk_space,
                device=self.device,
                compression=self.compression,
                stats_report_interval=self.stats_report_interval,
                update_period=self.update_period,
                expiration=self.expiration,
                request_timeout=self.request_timeout,
                session_timeout=self.session_timeout,
                step_timeout=self.step_timeout,
                prefetch_batches=self.prefetch_batches,
                sender_threads=self.sender_threads,
                revision=self.revision,
                token=self.token,
                quant_type=self.quant_type,
                tensor_parallel_devices=self.tensor_parallel_devices,
                should_validate_reachability=self.should_validate_reachability,
                start=True,
            )
            try:
                self.module_container.ready.wait()

                while True:
                    timeout = random.random() * 2 * self.mean_balance_check_period
                    if self.stop.wait(timeout):
                        return

                    if not self.module_container.is_healthy():
                        logger.warning("One of subprocesses crashed, restarting the server")
                        break

                    if self._should_choose_other_blocks():
                        logger.info("Swarm is imbalanced, server will load other blocks")
                        break  # Stop serving this set of modules
                    
                    # 🔍 Batch Size Debug: Log performance statistics periodically
                    self.log_batch_size_performance()
            finally:
                self.module_container.shutdown()

            self._clean_memory_and_fds()

    def _clean_memory_and_fds(self):
        self.module_container = None
        gc.collect()  # In particular, this closes unused file descriptors

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

            allocated_vram = torch.cuda.memory_allocated(self.device)
            reserved_vram = torch.cuda.memory_reserved(self.device)
            gib = 1024**3
            logger.info(
                f"Cleaning up, left {allocated_vram / gib:.1f} GiB allocated memory, "
                f"{reserved_vram / gib:.1f} GiB reserved memory"
            )
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def _choose_blocks(self) -> List[int]:
        if self.strict_block_indices is not None:
            return self.strict_block_indices

        # Optimization: reduce unnecessary random delay to speed up startup
        # Original delay: time.sleep(random.random() * 2 * self.mean_block_selection_delay)
        # Use a smaller delay or remove it entirely in single-machine deployment
        if hasattr(self, '_single_machine_mode') and self._single_machine_mode:
            pass  # No delay needed in single-machine mode
        else:
            time.sleep(min(0.1, random.random() * self.mean_block_selection_delay))  # Maximum 100ms delay
        module_infos = get_remote_module_infos(self.dht, self.module_uids, latest=True)
        return block_selection.choose_best_blocks(self.num_blocks, module_infos)

    def _should_choose_other_blocks(self) -> bool:
        if self.strict_block_indices is not None:
            return False

        module_infos = get_remote_module_infos(self.dht, self.module_uids, latest=True)
        return block_selection.should_choose_other_blocks(self.dht.peer_id, module_infos, self.balance_quality)
    
    def log_batch_size_performance(self):
        """Log batch size performance statistics for debugging"""
        if self.batch_size_stats['total_requests'] > 0:
            avg_batch_size = sum(self.batch_size_stats['batch_sizes']) / len(self.batch_size_stats['batch_sizes'])
            avg_throughput = self.batch_size_stats['total_tokens'] / self.batch_size_stats['total_time'] if self.batch_size_stats['total_time'] > 0 else 0
            
            logger.info(f"[BATCH_SIZE_PERFORMANCE] Total Requests: {self.batch_size_stats['total_requests']}")
            logger.info(f"[BATCH_SIZE_PERFORMANCE] Average Batch Size: {avg_batch_size:.2f}")
            logger.info(f"[BATCH_SIZE_PERFORMANCE] Average Throughput: {avg_throughput:.1f} tokens/sec")
            logger.info(f"[BATCH_SIZE_PERFORMANCE] Total Tokens: {self.batch_size_stats['total_tokens']}")
            logger.info(f"[BATCH_SIZE_PERFORMANCE] Total Time: {self.batch_size_stats['total_time']:.2f}s")
            logger.info(f"[BATCH_SIZE_PERFORMANCE] Batch Size Range: {min(self.batch_size_stats['batch_sizes'])}-{max(self.batch_size_stats['batch_sizes'])}")
            
            # Analyze batch size efficiency
            if len(self.batch_size_stats['throughput_history']) > 1:
                throughput_trend = self.batch_size_stats['throughput_history'][-1] - self.batch_size_stats['throughput_history'][0]
                logger.info(f"[BATCH_SIZE_TREND] Throughput Trend: {throughput_trend:.1f} tokens/sec change")
                if throughput_trend < 0:
                    logger.warning(f"[BATCH_SIZE_WARNING] Throughput is decreasing! Consider adjusting batch size.")
                else:
                    logger.info(f"[BATCH_SIZE_SUCCESS] Throughput is improving with current batch size.")

    def shutdown(self, timeout: Optional[float] = 5):
        self.stop.set()
        if self.module_container is not None and self.module_container.is_alive():
            self.module_container.join(timeout)

        if self.reachability_protocol is not None:
            self.reachability_protocol.shutdown()
        self.dht.shutdown()
        self.dht.join()


class ModuleContainer(threading.Thread):
    """Serves a set of specific Bloom layers for inference, forward, and backward. Announces itself over the DHT."""

    # noinspection PyMethodOverriding
    @classmethod
    def create(
        cls,
        *,
        dht: DHT,
        dht_prefix: str,
        converted_model_name_or_path: str,
        block_config: PretrainedConfig,
        env: ExecutionEnv, ####
        policy: Policy,    ####
        weight_home: array_1d, ####
        path: str,
        server_info: ServerInfo,
        model_info: ModelInfo,
        pruner_manager: BloombeePrunerManager,
        block_indices: List[int],
        min_batch_size: int,
        max_batch_size: int,
        max_chunk_size_bytes: int,
        max_alloc_timeout: float,
        inference_max_length: int,
        torch_dtype: torch.dtype,
        cache_dir: str,
        max_disk_space: int,
        device: Union[str, torch.device],
        compression: CompressionType,
        update_period: float,
        expiration: Optional[float],
        revision: Optional[str],
        token: Optional[Union[str, bool]],
        quant_type: QuantType,
        tensor_parallel_devices: Sequence[torch.device],
        should_validate_reachability: bool,
        **kwargs,
    ) -> ModuleContainer:
        module_uids = [f"{dht_prefix}{UID_DELIMITER}{block_index}" for block_index in block_indices]

        cache_manager = KVCacheManager(inference_max_length, max_alloc_timeout, policy, env, block_config)

        server_info.state = ServerState.JOINING
        dht_announcer = ModuleAnnouncerThread(
            module_uids,
            dht,
            server_info,
            model_info,
            block_config=block_config,
            cache_manager=cache_manager,
            update_period=update_period,
            expiration=expiration,
            daemon=True,
        )
        dht_announcer.start()
        logger.info(f"Announced that blocks {block_indices} are joining")

        assert len(tensor_parallel_devices) >= 1 and all(isinstance(d, torch.device) for d in tensor_parallel_devices)
        
        blocks = {}
        try:
            for module_uid, block_index in zip(module_uids, block_indices):
                # see_memory_usage("-----------------------------------------before petals load pretrained block ")
                block = load_pretrained_block(
                    converted_model_name_or_path,
                    block_index,
                    env, #######
                    policy, #######
                    weight_home, ######,
                    path, ########
                    config=block_config,
                    torch_dtype=torch_dtype,
                    revision=revision,
                    token=token,
                    cache_dir=cache_dir,
                    max_disk_space=max_disk_space,
                    tensor_parallel_devices=tensor_parallel_devices,
                )
                # see_memory_usage("-----------------------------------------after petals load pretrained block ")
                # print('block nn.module() before convert_block() ', block )
                # print('block_config' , block_config)
                block = convert_block(
                    block,     ## block configuration
                    block_index,
                    block_config,
                    tensor_parallel_devices,
                    device,
                    quant_type,
                    adapters=server_info.adapters,
                    freeze=True,
                    token=token,
                    cache_dir=cache_dir,
                    max_disk_space=max_disk_space,
                    policy=policy,
                )
                # see_memory_usage("-----------------------------------------sever: after convert_block  ")
                # Speculative decoding's prune/flatten logic must run only on the
                # global last transformer block, not merely the last block hosted
                # by the current server span.
                is_last_block = block_index == (block_config.num_hidden_layers - 1)
                blocks[module_uid] = TransformerBackend(
                    module_uid,
                    block,  ###### block instance
                    config=block_config,
                    cache_manager=cache_manager,
                    pruner_manager=pruner_manager,
                    is_last_block=is_last_block,
                    backend_dtype=torch_dtype,
                    max_chunk_size_bytes=max_chunk_size_bytes,
                    block_index=block_index,
                    args_schema=(
                        BatchTensorDescriptor(
                            1, 2048, block_config.hidden_size, dtype=torch_dtype, compression=compression
                        ),
                    ),
                    kwargs_schema={},
                    outputs_schema=(
                        BatchTensorDescriptor(
                            1, 2048, block_config.hidden_size, dtype=torch_dtype, compression=compression
                        ),
                    ),
                    inference_outputs_schema=(
                        BatchTensorDescriptor(
                            1, 2048, block_config.hidden_size, dtype=torch_dtype, compression=compression
                        ),
                        BatchTensorDescriptor(
                            1, 64,                             # keep_indices_padded: [B, 64]
                            dtype=torch.int64,
                            compression=compression
                        ),
                        BatchTensorDescriptor(
                            1,                             # if need pruning next
                            dtype=torch.int64,
                            compression=compression
                        ),
                        BatchTensorDescriptor(
                            1, 64, 64, dtype=torch.bool
                        ), # tree_attention_mask
                        BatchTensorDescriptor(
                            1, 128, dtype=torch.int64
                        ), #  kv_cache_position_ids
                        BatchTensorDescriptor(
                            1, 128, dtype=torch_dtype
                        ), # draft_tokens
                    ),
                    min_batch_size=min_batch_size,
                    max_batch_size=max_batch_size,
                )

            merge_inference_pools_inplace(blocks)

            if should_validate_reachability:
                validate_reachability(dht.peer_id)
        except:
            logger.debug("Shutting down backends")
            for backend in blocks.values():
                backend.shutdown()

            dht_announcer.announce(ServerState.OFFLINE)
            logger.info(f"Announced that blocks {module_uids} are offline")
            raise

        return cls(
            dht,
            dht_prefix,
            blocks,
            inference_max_length=inference_max_length,
            pruner_manager = pruner_manager,
            dht_announcer=dht_announcer,
            server_info=server_info,
            update_period=update_period,
            expiration=expiration,
            weight_home=weight_home,
            **kwargs,
        )

    def __init__(
        self,
        dht: DHT,
        dht_prefix: str,
        module_backends: Dict[str, TransformerBackend],
        *,
        inference_max_length: int,
        pruner_manager: BloombeePrunerManager,
        num_handlers: int,
        dht_announcer: ModuleAnnouncerThread,
        server_info: ServerInfo,
        update_period: float,
        expiration: Optional[float] = None,
        request_timeout: float,
        session_timeout: float,
        step_timeout: float,
        start: bool,
        weight_home: Optional[array_1d] = None,
        **kwargs,
    ):
        super().__init__()

        self.dht, self.module_backends = dht, module_backends
        # the FlexGen master weight copy, one ValueHolder per block: the fast path
        # drops it once its own packed copy exists (see _release_weight_copy)
        self.weight_home = weight_home
        self.server_info, self.update_period, self.expiration = server_info, update_period, expiration

        # Optimize shared memory usage: limit Queue maxsize to reduce /dev/shm peak usage
        # Default Queue maxsize is unlimited, which can cause high /dev/shm usage during warmup
        # For systems with limited /dev/shm (e.g., 64MB), use smaller queue size
        # Queue size scales with batch_size, so we use a conservative limit
        max_queue_size = 500  # Reduced from 1000 to further limit shared memory usage
        handler_event_queues = [mp.Queue(maxsize=max_queue_size) for _ in range(num_handlers)]
        p2p_max_msg_size = kwargs.get("persistent_conn_max_msg_size")
        self.conn_handlers = [
            TransformerConnectionHandler(
                dht,
                self.module_backends,
                adapters=server_info.adapters,
                dht_prefix=dht_prefix,
                handler_event_queues=handler_event_queues,
                handler_index=i,
                inference_max_length=inference_max_length,
                request_timeout=request_timeout,
                session_timeout=session_timeout,
                step_timeout=step_timeout,
                quant_type=QuantType[server_info.quant_type.upper()],
                pruner_manager = pruner_manager,
                p2p_max_msg_size=p2p_max_msg_size,
            )
            for i in range(num_handlers)
        ]

        # [MONOLITHIC] optional graph-captured span executor (lives in this process: CUDA-safe,
        # handlers are forked and cannot initialize CUDA). Opt-in via BLOOMBEE_MONOLITHIC=1.
        if os.environ.get("BLOOMBEE_MONOLITHIC", "0") == "1":
            _skip = None
            # [FAST-ONLY] A worker with a fast path serves only that path: the
            # standard path is 13-18x slower, so a silent fallback reads as a hung
            # worker. Adapters are refused earlier, in Server.__init__, before the
            # model is read from disk.
            _fast_only = os.environ.get("BLOOMBEE_FAST_ONLY", "1") == "1"
            if getattr(server_info, "adapters", ()):
                _skip = "adapters are configured"
            else:
                for _b in self.module_backends.values():
                    _pol = getattr(getattr(_b, "cache_manager", None), "offloading_policy", None)
                    if torch.cuda.is_available() and _pol is not None and (
                        getattr(_pol, "w_cpu_percent", 0) > 0 or getattr(_pol, "w_disk_percent", 0) > 0
                    ):
                        _skip = "weight offloading (w_gpu_percent < 100) is enabled"
                        break
                    if getattr(_b, "module_shards", None) and len(_b.module_shards) > 1:
                        _skip = "tensor parallel across several devices"
                        break
            if _skip:
                logger.warning("[MONOLITHIC] disabled: %s; the standard path keeps this feature", _skip)
            else:
                try:
                    from bloombee.server.monolithic import build_pool

                    # One executor (KV cache + graphs) per active session, handed out
                    # by a process-shared pool. A single shared executor made
                    # concurrent sessions overwrite each other's KV and positions;
                    # binding one executor per handler is not enough either, because
                    # a handler can serve several sessions at once.
                    _cap = int(os.environ.get("BLOOMBEE_MONO_SESSIONS", "0") or 0)
                    _replicas = min(_cap if _cap > 0 else 2 * len(self.conn_handlers), 8)
                    _mono_pool = build_pool(self.module_backends, inference_max_length, replicas=max(2, _replicas))
                    for _h in self.conn_handlers:
                        # no CUDA in handlers => the CPU worker drives executors in-process
                        _h._mono_pool = _mono_pool
                    logger.info(
                        "[MONOLITHIC] %d span executor replica(s) for %d handler(s)%s",
                        len(_mono_pool), len(self.conn_handlers),
                        " (CPU: executors run in-process)" if _mono_pool.in_process else "",
                    )
                    # [FAST-ONLY] The packed executor is now the only copy that
                    # computes, so the transformers weights may leave the card. A CPU
                    # worker keeps them: there the executor runs those very layers.
                    if _fast_only and not _mono_pool.in_process:
                        _freed_mib, _n_moved = _release_weight_copy(
                            self.module_backends, self.weight_home
                        )
                        logger.info(
                            "[MONOLITHIC] fast-only: unsupported request types are rejected "
                            "(BLOOMBEE_FAST_ONLY=0 restores the slow fallback)"
                        )
                        logger.info(
                            "[MONOLITHIC] fast-only: unpacked weight copy dropped, freed %.0f MiB "
                            "(%d tensors); allocated %.0f MiB, reserved %.0f MiB",
                            _freed_mib, _n_moved,
                            torch.cuda.memory_allocated() / (1 << 20),
                            torch.cuda.memory_reserved() / (1 << 20),
                        )
                    elif not _mono_pool.in_process:
                        logger.info(
                            "[MONOLITHIC] BLOOMBEE_FAST_ONLY=0: the unpacked weight copy "
                            "stays on the card and unsupported requests silently take the "
                            "slow path"
                        )
                    # [CHAIN] optional self-driving decode chain (client stays out of the
                    # per-token loop). Off unless BLOOMBEE_CHAIN_LISTEN is set.
                    if os.environ.get("BLOOMBEE_CHAIN_LISTEN", "").strip():
                        from bloombee.server.decode_chain import RowEngine, chain_from_env

                        # The chain draws replicas from the same pool as the RPC
                        # handlers: each chain connection takes a replica for its
                        # session and returns it on close, so a chain session never
                        # shares a KV cache with another client.
                        _chain_svc = _mono_pool.service(0)
                        _engine = None
                        _next = os.environ.get("BLOOMBEE_CHAIN_NEXT", "").strip()
                        _rows = int(os.environ.get("BLOOMBEE_CHAIN_BATCH", "4"))
                        # The row engine is driven by token ids, so the stage must both
                        # embed and apply the head. A tail span of the linear layout
                        # sees hidden states and owns only the head; giving it an engine
                        # captured a token graph with no embedding table, and the
                        # TypeError took the whole monolithic setup down (the chain
                        # listener never started, so a 2-node chain could not run).
                        if (_rows > 1 and not _next and not _mono_pool.in_process
                                and _chain_svc.want_head and _chain_svc.want_embed):
                            # A standalone head stage can put every session in one
                            # replay: one KV row per connection, weights read once.
                            # The chain lives in this (CUDA-capable) process, so the
                            # engine drives the executor directly: no service queue
                            # and no CUDA->CPU copy per step.
                            _chain_exec = _mono_pool.services[0].executor.clone()
                            _chain_exec.enable_rows(_rows)
                            _engine = RowEngine(_chain_exec, _rows)
                            logger.info("[CHAIN] batched row engine: %d rows", _rows)
                        chain_from_env(
                            _mono_pool, _chain_svc.want_embed, _chain_svc.want_head, _engine,
                        )
                except Exception as _exc:
                    logger.warning("[MONOLITHIC] unavailable (%s: %s); standard path only", type(_exc).__name__, _exc)

        self.runtime = RuntimeWithDeduplicatedPools(self.module_backends, device=None, **kwargs)

        dht_announcer.announce(ServerState.ONLINE)
        self.dht_announcer = dht_announcer

        if start:
            self.run_in_background(await_ready=True)

    def run(self):
        """
        Runs ModuleContainer in the current thread. Initializes dht if necessary, starts connection handlers,
        runs Runtime (self.runtime) to process incoming requests.
        """
        for handler in self.conn_handlers:
            handler.run_in_background()

        self.runtime.run()

    def run_in_background(self, await_ready=True, timeout=None):
        """
        Starts ModuleContainer in a background thread. if await_ready, this method will wait until the container
        is ready to process incoming requests or for :timeout: seconds max.
        """
        self.start()
        if await_ready and not self.ready.wait(timeout=timeout):
            raise TimeoutError("ModuleContainer didn't notify .ready in {timeout} seconds")

    @property
    def ready(self) -> mp.synchronize.Event:
        """
        An event (multiprocessing.Event) that is set when the container is ready to process requests.

        Example
        =======
        >>> container.start()
        >>> container.ready.wait(timeout=10)
        >>> print("Container ready" if container.ready.is_set() else "Container didn't start in 10 seconds")
        """
        return self.runtime.ready  # mp.Event that is true if self is ready to process batches

    def is_healthy(self) -> bool:
        return all(handler.is_alive() for handler in self.conn_handlers) and all(
            pool.is_alive() for pool in self.runtime.pools
        )

    def shutdown(self):
        """
        Gracefully terminate the container, process-safe.
        Please note that terminating container otherwise (e.g. by killing processes) may result in zombie processes.
        If you did already cause a zombie outbreak, your only option is to kill them with -9 (SIGKILL).
        """
        self.dht_announcer.announce(ServerState.OFFLINE)
        logger.info(f"Announced that blocks {list(self.module_backends.keys())} are offline")

        self.ready.clear()

        logger.debug("Shutting down connection handlers")
        for handler in self.conn_handlers:
            handler.shutdown()

        logger.debug(f"Shutting down pools")
        for pool in self.runtime.pools:
            if pool.is_alive():
                pool.shutdown()

        logger.debug(f"Shutting down runtime")
        self.runtime.shutdown()

        logger.debug("Shutting down backends")
        for backend in self.module_backends.values():
            backend.shutdown()

        logger.info("Module container shut down successfully")


class ModuleAnnouncerThread(threading.Thread):
    """Periodically announces that this container hosts the specified modules, visible to all DHT peers"""

    def __init__(
        self,
        module_uids: List[str],
        dht: DHT,
        server_info: ServerInfo,
        model_info: ModelInfo,
        *,
        block_config: PretrainedConfig,
        cache_manager: KVCacheManager,
        update_period: float,
        expiration: float,
        max_pinged: int = 5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.module_uids = module_uids
        self.dht = dht
        self.server_info = server_info
        self.model_info = model_info
        self.cache_manager = cache_manager

        self.bytes_per_token = block_config.hidden_size * get_size_in_bytes(DTYPE_MAP[server_info.torch_dtype])
        self.bytes_per_token //= block_config.num_key_value_groups

        self.update_period = update_period
        self.expiration = expiration
        self.trigger = threading.Event()

        self.dht_prefix = parse_uid(module_uids[0])[0]
        block_indices = [parse_uid(uid)[1] for uid in module_uids]
        self.server_info.start_block = min(block_indices)
        self.server_info.end_block = max(block_indices) + 1

        self.max_pinged = max_pinged
        self.next_uids = [
            f"{self.dht_prefix}{UID_DELIMITER}{i}"
            for i in range(self.server_info.start_block + 1, self.server_info.end_block + 1)
        ]
        self.ping_aggregator = PingAggregator(self.dht)

    def run(self) -> None:
        while True:
            start_time = time.perf_counter()

            self.server_info.cache_tokens_left = self.cache_manager.tokens_left()
            if self.server_info.state != ServerState.OFFLINE:
                self._ping_next_servers()
                self.server_info.next_pings = {
                    peer_id.to_base58(): rtt for peer_id, rtt in self.ping_aggregator.to_dict().items()
                }
            else:
                self.server_info.next_pings = None  # No need to ping if we're disconnecting

            declare_active_modules(
                self.dht,
                self.module_uids,
                self.server_info,
                expiration_time=get_dht_time() + self.expiration,
            )
            if self.server_info.state == ServerState.OFFLINE:
                break
            if not self.dht_prefix.startswith("_"):  # Not private
                self.dht.store(
                    key="_petals.models",
                    subkey=self.dht_prefix,
                    value=self.model_info.to_dict(),
                    expiration_time=get_dht_time() + self.expiration,
                )

            delay = self.update_period - (time.perf_counter() - start_time)
            if delay < 0:
                logger.warning(
                    f"Declaring blocks to DHT takes more than --update_period, consider increasing it (currently {self.update_period})"
                )
            self.trigger.wait(max(delay, 0))
            self.trigger.clear()

    def announce(self, state: ServerState) -> None:
        self.server_info.state = state
        self.trigger.set()
        if state == ServerState.OFFLINE:
            self.join()

    def _ping_next_servers(self) -> Dict[PeerID, float]:
        module_infos = get_remote_module_infos(self.dht, self.next_uids, latest=True)
        middle_servers = {peer_id for info in module_infos[:-1] for peer_id in info.servers}
        pinged_servers = set(sample_up_to(middle_servers, self.max_pinged))
        pinged_servers.discard(self.dht.peer_id)
        # Sample servers hosting the block after the last one (most likely continuations) separately
        pinged_servers |= set(sample_up_to(module_infos[-1].servers, self.max_pinged))
        self.ping_aggregator.ping(list(pinged_servers))


class RuntimeWithDeduplicatedPools(Runtime):
    """A version of hivemind.moe.server.runtime.Runtime that allows multiple backends to reuse a task pool"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pools = tuple(set(self.pools))

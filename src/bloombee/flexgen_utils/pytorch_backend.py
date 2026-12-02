"""Implement tensor computations with pytorch."""
import math
from enum import Enum, auto
from functools import partial
from itertools import count
import os
import queue
import shutil
import time
import threading
from typing import Optional, Union, Tuple

import torch
import torch.nn.functional as F
import numpy as np
import sys
from bloombee.flexgen_utils.DeviceType import DeviceType
from bloombee.utils.accelerator import (
    is_accelerator_tensor,
    make_stream,
    memory_allocated,
    stream_context,
    synchronize as accelerator_synchronize,
)
from bloombee.flexgen_utils.utils import (GB, T, cpu_mem_stats, vector_gather, torch_type, np_type,
    np_dtype_to_torch_dtype, torch_dtype_to_np_dtype,
    torch_dtype_to_num_bytes)
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
import logging
from hivemind.utils import get_logger
from bloombee.utils.debug import dprint
from bloombee.utils.lora import lora_linear

general_copy_compressed = TorchCompressedDevice = None
global_cpu_device = None
global_disk_device = None

logger = get_logger(__name__)
_MHA_GEN_DECODE_PROBE_EMITTED = False
_MHA_GEN_DECODE_BRANCH_PROBE_EMITTED = False
# Legacy sequential RoPE table length. Callers that pass position_ids ignore this;
# callers that do not must still cover the actual sequence, or apply_rotary_emb
# reshapes an empty/short table and crashes past Llama-2's 4k window.
_DEFAULT_ROPE_TABLE_LEN = 2048 * 2


def _rope_table_len(needed_len: int) -> int:
    return max(_DEFAULT_ROPE_TABLE_LEN, int(needed_len))


def _kv_cache_shape_from_descriptor(config, task, policy, descriptor=None):
    num_attention_heads, hidden_size, prompt_len, gen_len, gpu_batch_size = (
        config.num_attention_heads, config.hidden_size, task.prompt_len, task.gen_len,
        policy.gpu_batch_size)
    if descriptor is not None and len(descriptor.shape) == 4:
        _, desc_num_heads, desc_head_dim, _ = descriptor.shape
        shape = (prompt_len + gen_len - 1, gpu_batch_size * desc_num_heads, desc_head_dim)
        return shape, desc_num_heads

    head_dim = getattr(config, "head_dim", None) or (hidden_size // num_attention_heads)
    shape = (prompt_len + gen_len - 1, gpu_batch_size * num_attention_heads, head_dim)
    return shape, num_attention_heads


def fix_recursive_import():
    global general_copy_compressed, TorchCompressedDevice, global_cpu_device
    from bloombee.flexgen_utils import compression
    general_copy_compressed = compression.general_copy_compressed
    TorchCompressedDevice = compression.TorchCompressedDevice
from pynvml import *

def see_memory_usage(message, force=True):
	logger = ''
	logger += message
	nvmlInit()
 
	# nvidia_smi.nvmlInit()
	handle = nvmlDeviceGetHandleByIndex(0)
	info = nvmlDeviceGetMemoryInfo(handle)
	logger += "\n Nvidia-smi: " + str((info.used) / 1024 / 1024 / 1024) + " GB"
	
	logger += '\n    Memory Allocated: '+str(torch.cuda.memory_allocated() / (1024 * 1024 * 1024)) +'  GigaBytes\n'
	logger +=   'Max Memory Allocated: ' + str(
		torch.cuda.max_memory_allocated() / (1024 * 1024 * 1024)) + '  GigaBytes\n'
	dprint(logger)
 
 
def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, S, _, D = xq.shape
    # Match HF's projection dtype and multiply/add rounding order. A
    # complex64 rotation followed by one final cast has different FP16 grads.
    cos = torch.cat((freqs_cis.real, freqs_cis.real), dim=-1).to(xq.dtype)
    sin = torch.cat((freqs_cis.imag, freqs_cis.imag), dim=-1).to(xq.dtype)
    if freqs_cis.ndim == 2:
        cos, sin = cos.view(1, S, D), sin.view(1, S, D)
    elif freqs_cis.ndim == 3:
        cos, sin = cos.view(B, S, D), sin.view(B, S, D)
    else:
        raise ValueError(f"unexpected freqs_cis shape: {freqs_cis.shape}")
    return apply_rotary_pos_emb(xq, xk, cos, sin, unsqueeze_dim=2)

def precompute_freqs_cis(
    dim: int, 
    end: int, 
    inv_freq: torch.Tensor, 
    theta: float = 10000.0,
    position_ids: Optional[torch.Tensor] = None
) -> torch.Tensor:
    if position_ids is None:
        freqs = inv_freq
        t = torch.arange(end, device=freqs.device)  # type: ignore
        freqs = torch.outer(t, freqs).float()  # type: ignore
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    else:
        t = position_ids.float().to(inv_freq.device) # [B, S]
        freqs = t.unsqueeze(-1) * inv_freq.reshape(1, 1, -1)
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis

def rms_norm(hidden_states, weight, variance_epsilon=1e-5):
    # Default matches LLaMA/LLaMA2/LLaMA3's config.rms_norm_eps. Call sites that
    # know their model's exact value (e.g. from config) should pass it explicitly.
    input_dtype = hidden_states.dtype
    x = hidden_states.to(torch.float32)
    var = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + variance_epsilon)
    # HF casts the normalized activation before multiplying by its weight.
    return weight * x.to(input_dtype)

def sample_top_p(probs, p):
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    mask = probs_sum - probs_sort > p
    probs_sort[mask] = 0.0
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    next_token = torch.multinomial(probs_sort, num_samples=1)
    next_token = torch.gather(probs_idx, -1, next_token)
    return next_token

# class DeviceType(Enum):
#     CPU = auto()
#     CUDA = auto()
#     DISK = auto()
#     MIXED = auto()
#     COMPRESSED = auto()

#     @staticmethod
#     def convert(name):
#         if name == "cpu":
#             return DeviceType.CPU
#         elif name == "cuda":
#             return DeviceType.CUDA
#         elif name == "disk":
#             return DeviceType.DISK
#         elif name == "mixed":
#             return DeviceType.MIXED
#         elif name == "compressed":
#             return DeviceType.COMPRESSED
#         else:
#             raise ValueError(f"Invalid name: {name}")

class TorchTensor:
    """
    Wrap pytorch tensors to support
      - Unified representation for normal and compressed tensors on
        GPUs, CPUs, disks and mixed devices.
      - Asynchronous copy between tensors on any formats and any devices.

    This is achieved by implementing the data movement APIs for primitive cases
    and using recursive structures to handle other combinations.

    Note:
    For a tensor on a TorchDevice, self.data is a primitive tensor.
      type: torch.Tensor.
    For a tensor on a TorchDisk, self.data is a filename.
      type: str
    For a tensor on a TorchMixedDevice, self.data is (tensors, segment_points)
      type: Tuple[Tuple[TorchTensor], Tuple[int]]
    For a tensor on a TorchCompressedDevice, self.data is (data, scale, compression_config)
      type: Tuple[TorchTensor, TorchTensor, CompressionConfig]
    """
    name_count = count()

    def __init__(self, shape, dtype, data, device, name=None):
        # if isinstance(data, torch.Tensor):
            # assert data.device == device.dev ####

        self.shape = shape
        self.dtype = dtype
        self.data = data
        self.device = device

        # Whether delete the file when the tensor is deleted
        self.delete_file = True

        self.name = name or TorchTensor.next_name()

    @property
    def bytes(self):
        return np.prod(self.shape) * torch_dtype_to_num_bytes[self.dtype]

    @classmethod
    def next_name(cls):
        return f"t_{next(cls.name_count)}"

    @classmethod
    def create_from_torch(cls, data, device, name=None):
        return cls(data.shape, data.dtype, data, device, name=name)

    def delete(self):
        assert self.device is not None, "already deleted"
        if self.device.device_type == DeviceType.DISK:
            self.device.delete(self)
        self.device = self.data = None

    def load_from_np(self, np_array):
        # print(np_array.shape)
        if self.device.device_type == DeviceType.DISK:
            with open(self.data, "wb") as fout:
                np.save(fout, np_array)
        else:
            if self.device.device_type == DeviceType.COMPRESSED:
                tmp = torch.from_numpy(np_array)
                tmp = global_cpu_device.compressed_device.compress(tmp, self.data[2])
                general_copy(self, None, tmp, None)
            else:
                self.data.copy_(torch.from_numpy(np_array))

    def load_from_np_file(self, filename):
        if self.device.device_type == DeviceType.DISK:
            shutil.copy(filename, self.data)
        else:
            self.load_from_np(np.load(filename))
    ##############################################################  
    def load_from_state(self, param):
        # print(param.shape)
        if self.device.device_type == DeviceType.DISK:
            with open(self.data, "wb") as fout:
                np.save(fout, np.array(param))
        else:
            if self.device.device_type == DeviceType.COMPRESSED:
                tmp = param
                tmp = global_cpu_device.compressed_device.compress(tmp, self.data[2])
                general_copy(self, None, tmp, None)
            else:
                self.data.copy_(param) 
    #--------------------------------------------------------------#     
    def load_from_state_dict(self, state_dict):
        if self.device.device_type == DeviceType.DISK:
            shutil.copy(state_dict, self.data)
        else:
            self.load_from_state(state_dict)
    ########-----------------------------------------##################
    def copy(self, dst, src_indices=None):
        if src_indices:
            assert all(x.step is None for x in src_indices)
            shape = tuple(x.stop - x.start for x in src_indices
                ) + self.shape[len(src_indices):]
        else:
            shape = self.shape

        if dst.device_type == DeviceType.COMPRESSED:
            ret = dst.allocate(shape, torch_dtype_to_np_dtype[self.dtype], self.data[2])
        else:
            ret = dst.allocate(shape, torch_dtype_to_np_dtype[self.dtype])
        general_copy(ret, None, self, src_indices)
        return ret

    def smart_copy(self, dst, src_indices=None):
        if self.device == dst:
            if src_indices is not None:
                # Assume self.data is a torch.Tensor
                sliced_data = self.data[src_indices]
                # Create a new wrapper object of the same type as self
                new_obj = self.create_from_torch(
                    sliced_data, device=self.device, name=self.name
                )
                return new_obj, True
            return self, False

        return self.copy(dst, src_indices=src_indices), True

    def move(self, dst):
        if self.device == dst:
            return self
        ret = self.copy(dst)
        self.delete()
        return ret

    def __str__(self):
        return (f"TorchTensor(shape={self.shape}, dtype={str(self.dtype)}, "
                f"device={self.device.name if self.device else None})")

class TorchDevice:
    """Wrap tensor and computation APIs of a single CPU or GPU."""

    def __init__(self, name, mem_capacity=None, flops=None):
        self.name = name
        self.mem_capacity = mem_capacity
        self.flops = flops

        self.dev = torch.device(name)
        self.device_type = DeviceType.convert(self.dev.type)
        # print('TorchDevice name', name) # cuda:0
        # print('TorchDevice dev', self.dev) # cuda:0
        # print('TorchDevice device_type', self.device_type) # DeviceType.CUDA
        # # TorchCompressedDevice
        # print('TorchDevice, TorchCompressedDevice ',TorchCompressedDevice)
        # print('TorchDevice, self ',self)
        self.compressed_device = TorchCompressedDevice(self)
        
        self.links = {}

        self.attention_compute_workspace = None
        self.workspace_pt = 0

        if self.device_type == DeviceType.CPU:
            global global_cpu_device
            global_cpu_device = self

    def add_link(self, link):
        dst = link.b if link.a == self else link.a
        self.links[dst] = link

    def allocate(self, shape, dtype, pin_memory=None, name=None):
        if self.device_type == DeviceType.CPU:
            # Disable pin_memory on systems without CUDA support (e.g., macOS with MPS)
            # to avoid MPS kernel compatibility issues
            if torch.cuda.is_available():
                pin_memory = True if pin_memory is None else pin_memory
            else:
                pin_memory = False
        else:
            pin_memory = False
        if dtype in np_type:
            dtype = np_dtype_to_torch_dtype[dtype]
        data = torch.zeros(shape, dtype=dtype, pin_memory=pin_memory, device=self.dev)
        return TorchTensor.create_from_torch(data, self, name=name)

    def delete(self, tensor):
        pass

    def init_attention_compute_workspace(self, config, task, policy):
        if self.device_type != DeviceType.CPU:
            return  # Only CPU requires this fp32 workspace

        if not policy.compress_cache:
            b = policy.gpu_batch_size
            num_attention_heads = config.num_attention_heads
            head_dim = getattr(config, "head_dim", None) or (
                config.hidden_size // num_attention_heads
            )
            max_seq_len = task.prompt_len + task.gen_len - 1
            self.attention_compute_workspace = []
            self.workspace_pt = 0

            # We currently separate SelfAttention and MLP as two layers,
            # so we only need one workspace instead of two.
            for i in range(1 if policy.sep_layer else 2):
                shape = (max_seq_len, b * num_attention_heads, head_dim)
                k_cache = self.allocate(shape, np.float32, pin_memory=False)
                v_cache = self.allocate(shape, np.float32, pin_memory=False)
                self.attention_compute_workspace.append((k_cache, v_cache))
        else:
            self.compressed_device.init_attention_compute_workspace(
                config, task, policy)

    def next_attention_compute_workspace(self):
        self.workspace_pt = (self.workspace_pt + 1) % len(
            self.attention_compute_workspace)
        return self.attention_compute_workspace[self.workspace_pt]

    def del_attention_compute_workspace(self):
        self.attention_compute_workspace = None

    def gen_attention_mask(self, token_ids, pad_token_id, donate):
        data = token_ids.data.ne(pad_token_id)
        if donate[0]: token_ids.delete()
        return TorchTensor.create_from_torch(data, self)

    def extend_attention_mask(self, attention_mask, donate):
        bs = attention_mask.shape[0]
        data = torch.concat((attention_mask.data,
             torch.ones((bs, 1), dtype=attention_mask.dtype, device=self.dev)), dim=1)
        if donate[0]: attention_mask.delete()
        return TorchTensor.create_from_torch(data, self)

    def opt_input_embed(self, inputs, attention_mask, w_token, w_pos, pad_token_id, donate):
        # decompress weights
        if w_token.device.device_type == DeviceType.COMPRESSED:
            w_token = w_token.device.decompress(w_token)
            w_pos = w_pos.device.decompress(w_pos)

        token_ids = inputs.data
        mask = attention_mask.data
        if donate[0]: inputs.delete()
        if donate[1]: attention_mask.delete()

        # token embedding
        token_embed = F.embedding(token_ids, w_token.data, pad_token_id)

        # pos embedding
        positions = torch.cumsum(mask, dim=1).int() * mask + 1
        # cut positions if `past_key_values_length` is > 0
        past_key_values_length = mask.shape[1] - token_ids.shape[1]
        positions = positions[:, past_key_values_length:]

        pos_embed = F.embedding(positions, w_pos.data)

        data = token_embed + pos_embed
        return TorchTensor.create_from_torch(data, self)
    
    ## seq_len is here key states shape [-2]
    def llama_input_embed(self, inputs, attention_mask, w_token, pad_token_id, donate, token_type_embeddings):
        # decompress weights
        if w_token.device.device_type == DeviceType.COMPRESSED:
            w_token = w_token.device.decompress(w_token)

        token_ids = inputs.data
        # mask = attention_mask.data
        if donate[0]: inputs.delete()
        if donate[1]: attention_mask.delete()
        
        # token embedding
        token_embed = F.embedding(token_ids, w_token.data, pad_token_id)
        # token_type_ids = torch.zeros(
        #         token_ids.size(), dtype=torch.long, device=token_embed.device
        # )

        # tte = token_type_embeddings(token_type_ids).half()
        # embeddings = token_embed + tte
        embeddings = token_embed
        return TorchTensor.create_from_torch(embeddings, self)

    def opt_output_embed(self, inputs, w_ln, b_ln, w_token, donate,
                         do_sample, temperature):
        # decompress weights
        if w_token.device.device_type == DeviceType.COMPRESSED:
            w_token = w_token.device.decompress(w_token)

        b, s, h = inputs.shape

        hidden = F.layer_norm(inputs.data, (h,), weight=w_ln.data, bias=b_ln.data)
        if donate[0]: inputs.delete()

        # output embedding
        logits = F.linear(hidden, w_token.data)
        last_token_logits = logits[:,-1,:]

        if do_sample and not temperature < 1e-5:
            probs = torch.softmax(last_token_logits / temperature, dim=-1)
            ids = torch.multinomial(probs, num_samples=1)
        else:
            ids = last_token_logits.argmax(dim=1, keepdim=True)
        return TorchTensor.create_from_torch(ids, self)

    def llama_output_embed(self, inputs, w_ln, donate,
                         do_sample, temperature, lm_head, top_p):
        # decompress weights
        if lm_head.device.device_type == DeviceType.COMPRESSED:
            lm_head = lm_head.device.decompress(lm_head)

        b, s, h = inputs.shape
        # hidden = inputs.data
        hidden = rms_norm(inputs.data, w_ln.data)
        # hidden = F.layer_norm(inputs.data, (h,), weight=w_ln.data)
        if donate[0]: inputs.delete()

        # output embedding
        logits = F.linear(hidden, lm_head.data)
        last_token_logits = logits[:,-1,:]

        if do_sample and not temperature < 1e-5:
            probs = torch.softmax(last_token_logits / temperature, dim=-1)
            ids = torch.multinomial(probs, num_samples=1)
            # ids = sample_top_p(probs, top_p)
        else:
            ids = last_token_logits.argmax(dim=1, keepdim=True)
        return TorchTensor.create_from_torch(ids, self)

    def init_cache_one_gpu_batch(self, config, task, policy, descriptor=None):
        # A per-block TensorDescriptor, when supplied, is the source of truth
        # for (num_heads, head_dim). BloomBee's heterogeneous-layer families
        # (Gemma-4: sliding head_dim=256 vs full head_dim=512) need this
        # because `config.head_dim` is only the *default* layer type; reading
        # it globally collapses full layers onto the sliding D and the KV
        # write path later asserts D mismatch. For uniform families (Llama,
        # Qwen3, Mixtral, Bloom, Falcon) no descriptor is passed and we fall
        # back to the legacy config-driven shape. Memory-cache tests still
        # pass 3D token descriptors, which are not per-block KV descriptors.
        shape, _ = _kv_cache_shape_from_descriptor(config, task, policy, descriptor)
        # NOTE: disable pin_memory due to high memory overhead
        pin_memory = False
        k_cache = self.allocate(shape, np.float16, pin_memory=pin_memory)
        v_cache = self.allocate(shape, np.float16, pin_memory=pin_memory)
        return k_cache, v_cache

    def mha(self, inputs, attention_mask, w_q, b_q, w_k, b_k, w_v, b_v,
            w_out, b_out, w_ln, b_ln, n_head, donate, compress_cache, comp_config):
        """Multi-head attention (prefill phase)."""
        # decompress weights
        if w_q.device.device_type == DeviceType.COMPRESSED:
            w_q = w_q.device.decompress(w_q)
            w_k = w_k.device.decompress(w_k)
            w_v = w_v.device.decompress(w_v)
            w_out = w_out.device.decompress(w_out)

        b, s, h = inputs.shape
        head_dim = h // n_head
        scaling = head_dim ** -0.5
        hidden = F.layer_norm(inputs.data, (h,), weight=w_ln.data, bias=b_ln.data)
        dprint('mha hidden size ', hidden.shape)
        # shape: (b, s, h)
        q = F.linear(hidden, w_q.data, bias=b_q.data) * scaling
        k = F.linear(hidden, w_k.data, bias=b_k.data)
        v = F.linear(hidden, w_v.data, bias=b_v.data)
        # shape: (b, s, n_head, head_dim)
        q = q.view(b, s, n_head, head_dim)
        k = k.view(b, s, n_head, head_dim)
        v = v.view(b, s, n_head, head_dim)

        # shape: (b * n_head, s, head_dim)
        q = q.permute(0, 2, 1, 3).reshape(b * n_head, s, head_dim)
        # shape: (b * n_head, head_dim, s)
        k = k.permute(0, 2, 3, 1).reshape(b * n_head, head_dim, s)
        # shape: (b * n_head, s, head_dim)
        v = v.permute(0, 2, 1, 3).reshape(b * n_head, s, head_dim)

        # shape: (b * n_head, s, s)
        attn_weights = torch.bmm(q, k)

        # shape: (b, 1, s, s)
        idx = torch.arange(s, device=self.dev)
        causal_mask = (idx <= idx.view(s, 1)).view(1, 1, s, s)
        mask = attention_mask.data.view(b, 1, 1, s) & causal_mask

        # shape: (b, n_head, s, s)
        attn_weights = attn_weights.view(b, n_head, s, s)
        attn_weights = torch.where(mask, attn_weights, -1e4)
        attn_weights = attn_weights.view(b * n_head, s, s)
        attn_weights = F.softmax(attn_weights, dim=2)
        # shape: (b, n_head, s, head_dim)
        value = torch.bmm(attn_weights, v).view(b, n_head, s, head_dim)
        # shape: (b, s, h)
        value = value.transpose(1, 2).reshape(b, s, h)
        value = F.linear(value, w_out.data, bias=b_out.data)

        value.add_(inputs.data)

        if donate[0]: inputs.delete()
        if donate[1]: attention_mask.delete()

        # (s, b * n_head, head_dim)
        k = k.permute(2, 0, 1)
        v = v.permute(1, 0, 2)

        if compress_cache:
            k = self.compressed_device.compress(k, comp_config)
            v = self.compressed_device.compress(v, comp_config)
        else:
            k = TorchTensor.create_from_torch(k, self)
            v = TorchTensor.create_from_torch(v, self)

        return TorchTensor.create_from_torch(value, self), k, v

    def mha_gen(self, inputs, attention_mask, w_q, w_k, w_v,
                w_out, num_attention_heads, k_cache, v_cache, donate,
                attn_sparsity, compress_cache, comp_config):
        """Multi-head attention (decoding phase)."""
        # decompress weights
        if w_q.device.device_type == DeviceType.COMPRESSED:
            w_q = w_q.device.decompress(w_q)
            w_k = w_k.device.decompress(w_k)
            w_v = w_v.device.decompress(w_v)
            w_out = w_out.device.decompress(w_out)

        b, tgt_s, h = inputs.shape
        src_s = attention_mask.shape[1]
        head_dim = h // num_attention_heads
        scaling = head_dim ** -0.5

        hidden = F.layer_norm(inputs.data, (h,), weight=w_ln.data, bias=b_ln.data)

        # shape: (b, 1, h)
        q = F.linear(hidden, w_q.data)
        k = F.linear(hidden, w_k.data)
        v = F.linear(hidden, w_v.data)
        # shape: (b, 1, num_attention_heads, head_dim)
        q = q.view(b, tgt_s, num_attention_heads, head_dim)
        k = k.view(b, tgt_s, num_attention_heads, head_dim)
        v = v.view(b, tgt_s, num_attention_heads, head_dim)
        q, k = apply_rotary_emb(q, k, freqs_cis=freq_cis[src_s: src_s + tgt_s])

        # shape: (b * num_attention_heads, 1, head_dim)
        q = q.permute(0, 2, 1, 3).reshape(b * num_attention_heads, tgt_s, head_dim)
        # shape: (1, b * num_attention_heads, head_dim)
        k_new = k.permute(1, 0, 2, 3).reshape(tgt_s, b * num_attention_heads, head_dim)
        # shape: (1, b * num_attention_heads, head_dim)
        v_new = v.permute(1, 0, 2, 3).reshape(tgt_s, b * num_attention_heads, head_dim)
        if isinstance(k_cache, TorchTensor):
            if attn_sparsity >= 1.0:  # Dense attention
                if compress_cache:
                    # shape: (s, b * num_attention_heads, head_dim)
                    k = k_cache.device.decompress(k_cache)[:src_s]
                    v = v_cache.device.decompress(v_cache)[:src_s]
                else:
                    # shape: (s, b * num_attention_heads, head_dim)
                    k = k_cache.data[:src_s]
                    v = v_cache.data[:src_s]
                k[src_s - 1:src_s] = k_new
                v[src_s - 1:src_s] = v_new

                # shape: (b * num_attention_heads, head_dim, s)
                k = k.permute(1, 2, 0).reshape(b * num_attention_heads, head_dim, src_s)
                # shape: (b * num_attention_heads, s, head_dim)
                v = v.permute(1, 0, 2).reshape(b * num_attention_heads, src_s, head_dim)
                if is_accelerator_tensor(k):
                    value = self._attention_value(q, k, v, attention_mask.data,
                        b, src_s, tgt_s, num_attention_heads, head_dim)
                else:
                    q = q.float().cpu()
                    k, v = k.float(), v.float()
                    value = self._attention_value(q, k, v, attention_mask.data,
                        b, src_s, tgt_s, num_attention_heads, head_dim).to(self.dev).half()
            else:  # Sparse attention
                # shape: (s, b * num_attention_heads, head_dim)
                k = k_cache.data[:src_s]
                k[src_s - 1:src_s] = k_new
                # shape: (b * num_attention_heads, head_dim, s)
                k = k.permute(1, 2, 0).reshape(b * num_attention_heads, head_dim, src_s)

                if is_accelerator_tensor(k):
                    value = self._sparse_attention_value(q, k, v_new, v_cache,
                        attention_mask.data, b, src_s, tgt_s, num_attention_heads, head_dim,
                        attn_sparsity)
                else:
                    q = q.float().cpu()
                    value = self._sparse_attention_value(q, k, v_new, v_cache,
                        attention_mask.data, b, src_s, tgt_s, num_attention_heads, head_dim,
                        attn_sparsity).to(self.dev).half()
        else:  # Mixed device attention
            assert attn_sparsity >= 1.0
            value = self._mixed_device_attention(q, k_cache, v_cache,
                k_new, v_new, attention_mask.data, b, src_s, tgt_s,
                num_attention_heads, head_dim)

        # shape: (b, 1, h)
        value = value.transpose(1, 2).view(b, tgt_s, h)
        value = F.linear(value, w_out.data, bias=b_out.data)

        value.add_(inputs.data)

        if donate[0]: inputs.delete()
        if donate[1]: attention_mask.delete()

        if compress_cache:
            if comp_config.group_dim == 0:
                s_ = src_s // comp_config.group_size * comp_config.group_size
                k_new = k[:, :, s_:].permute(2, 0, 1)
                v_new = v[:, s_:, :].permute(1, 0, 2)
            k_new = self.compressed_device.compress(k_new, comp_config)
            v_new = self.compressed_device.compress(v_new, comp_config)
        else:
            k_new = TorchTensor.create_from_torch(k_new, self)
            v_new = TorchTensor.create_from_torch(v_new, self)

        return TorchTensor.create_from_torch(value, self), k_new, v_new
    
    def mha_llama(self, hidden_states, attention_mask, w_q, w_k, w_v, w_out, num_attention_heads, donate, compress_cache, comp_config, input_layernorm, rotary_emb_inv_freq, rotary_position_ids, rms_norm_eps=1e-5):
        """Multi-head attention (prefill phase)."""
        
        if w_q.device.device_type == DeviceType.COMPRESSED:
            w_q = w_q.device.decompress(w_q)
            w_k = w_k.device.decompress(w_k)
            w_v = w_v.device.decompress(w_v)
            w_out = w_out.device.decompress(w_out)
            
        bsz, q_len, hidden_size = hidden_states.shape
        qkv_hidden_size = w_q.shape[0]
        assert qkv_hidden_size % num_attention_heads == 0, (
            f"q_proj rows={qkv_hidden_size} must be divisible by num_attention_heads={num_attention_heads}"
        )
        head_dim = qkv_hidden_size // num_attention_heads
        # GQA/MQA: k/v projections may produce fewer heads than q. They are
        # broadcast to num_attention_heads right after rotary, so the cache
        # and everything below keeps the MHA layout.
        num_kv_heads = w_k.shape[0] // head_dim
        
        freq_cis = precompute_freqs_cis(
            head_dim,
            _rope_table_len(q_len),
            rotary_emb_inv_freq.data,
            position_ids=rotary_position_ids,
        )
        scaling = head_dim ** -0.5
        
        hidden = rms_norm(hidden_states.data, input_layernorm.data, variance_epsilon=rms_norm_eps)
        
        q = lora_linear(hidden, w_q.data, "q_proj")
        k = lora_linear(hidden, w_k.data, "k_proj")
        v = lora_linear(hidden, w_v.data, "v_proj")
        
        q = q.view(bsz, q_len, num_attention_heads, head_dim)
        k = k.view(bsz, q_len, num_kv_heads, head_dim)
        v = v.view(bsz, q_len, num_kv_heads, head_dim)
        
        if rotary_position_ids is not None:
            freqs_slice = freq_cis
        else:
            freqs_slice = freq_cis[:q_len]
        q, k = apply_rotary_emb(q, k, freqs_cis=freqs_slice)
        if num_kv_heads < num_attention_heads:
            groups = num_attention_heads // num_kv_heads
            k = k.repeat_interleave(groups, dim=2)
            v = v.repeat_interleave(groups, dim=2)
        
        # (b * n_head, s, d), (b * n_head, d, s), (b * n_head, s, d)
        q = q.permute(0, 2, 1, 3).reshape(bsz * num_attention_heads, q_len, head_dim)
        k = k.permute(0, 2, 3, 1).reshape(bsz * num_attention_heads, head_dim, q_len)
        v = v.permute(0, 2, 1, 3).reshape(bsz * num_attention_heads, q_len, head_dim)
        
        attn_scores = torch.bmm(q, k) * scaling  # Match HF eager attention rounding.
        
        attn_scores = attn_scores.view(bsz, num_attention_heads, q_len, q_len)
        attn_scores = attn_scores + attention_mask.data
        attn_scores = attn_scores.to(torch.float32)
        attn_weights = F.softmax(attn_scores, dim=-1).to(q.dtype)  # [B, n_h, q_len, q_len]
        
        attn_weights = attn_weights.view(bsz * num_attention_heads, q_len, q_len)
        value = torch.bmm(attn_weights, v).view(bsz, num_attention_heads, q_len, head_dim)
        value = value.transpose(1, 2).reshape(bsz, q_len, qkv_hidden_size)

        value = lora_linear(value, w_out.data, "o_proj")
        value.add_(hidden_states.data)
        
        if donate[0]: hidden_states.delete()
        if donate[1]: attention_mask.delete()

        k = k.permute(2, 0, 1)
        v = v.permute(1, 0, 2)

        if compress_cache:
            k = self.compressed_device.compress(k, comp_config)
            v = self.compressed_device.compress(v, comp_config)
        else:
            k = TorchTensor.create_from_torch(k, self)
            v = TorchTensor.create_from_torch(v, self)
        return TorchTensor.create_from_torch(value, self), k, v
    
    def mha_gen_llama(self, inputs, attention_mask, w_q, w_k, w_v,
                w_out, n_head, k_cache, v_cache, donate,
                attn_sparsity, compress_cache, comp_config, input_layernorm, rotary_emb_inv_freq, rotary_position_ids, rms_norm_eps=1e-5):
        """Multi-head attention (decoding phase)."""
        global _MHA_GEN_DECODE_PROBE_EMITTED, _MHA_GEN_DECODE_BRANCH_PROBE_EMITTED
        # decompress weights
        if w_q.device.device_type == DeviceType.COMPRESSED:
            w_q = w_q.device.decompress(w_q)
            w_k = w_k.device.decompress(w_k)
            w_v = w_v.device.decompress(w_v)
            w_out = w_out.device.decompress(w_out)
            
        b, tgt_s, hidden_size = inputs.shape
        src_s = attention_mask.shape[-1]
        qkv_hidden_size = w_q.shape[0]
        assert qkv_hidden_size % n_head == 0, (
            f"q_proj rows={qkv_hidden_size} must be divisible by n_head={n_head}"
        )
        head_dim = qkv_hidden_size // n_head
        # GQA/MQA: see mha_llama; new k/v are broadcast to n_head below so the
        # cache keeps its (s, b * n_head, head_dim) layout.
        num_kv_heads = w_k.shape[0] // head_dim
        freq_cis = precompute_freqs_cis(
            head_dim,
            _rope_table_len(src_s),
            rotary_emb_inv_freq.data,
            position_ids=rotary_position_ids,
        )
        scaling = head_dim ** -0.5

        hidden = rms_norm(inputs.data, input_layernorm.data, variance_epsilon=rms_norm_eps)
        
        # logger.info(f"after norm, hidden states: {hidden}")
        
        # shape: (b, 1, h)
        q = lora_linear(hidden, w_q.data, "q_proj")
        k = lora_linear(hidden, w_k.data, "k_proj")
        v = lora_linear(hidden, w_v.data, "v_proj")
        
        # shape: (b, 1, n_head, head_dim) for q; (b, 1, n_kv, head_dim) for k/v
        q = q.view(b, tgt_s, n_head, head_dim)
        k = k.view(b, tgt_s, num_kv_heads, head_dim)
        v = v.view(b, tgt_s, num_kv_heads, head_dim)
        
        # logger.info(f"after projection, query_states: {q}")
        # logger.info(f"after projection, key_states: {k}")
        # logger.info(f"after projection, value_states: {v}")
        
        # logger.info(f"attention_mask: {attention_mask.shape}")
        # logger.info(f"inputs: {inputs.shape}")
        # logger.info(f"freq_cis: {freq_cis.shape}")
        # logger.info(f"src_s: {src_s}")
        # logger.info(f"tgt_s: {tgt_s}")
        
        if rotary_position_ids is not None:
            freqs_slice = freq_cis
        else:
            freqs_slice = freq_cis[src_s - tgt_s: src_s]
        
        q, k = apply_rotary_emb(q, k, freqs_cis=freqs_slice)
        if num_kv_heads < n_head:
            groups = n_head // num_kv_heads
            k = k.repeat_interleave(groups, dim=2)
            v = v.repeat_interleave(groups, dim=2)
        
        # shape: (b * n_head, 1, head_dim)
        q = q.permute(0, 2, 1, 3).reshape(b * n_head, tgt_s, head_dim)
        # shape: (1, b * n_head, head_dim)
        k_new = k.permute(1, 0, 2, 3).reshape(tgt_s, b * n_head, head_dim)
        # shape: (1, b * n_head, head_dim)
        v_new = v.permute(1, 0, 2, 3).reshape(tgt_s, b * n_head, head_dim)
        if not isinstance(k_cache, TorchTensor):
            k_cache = TorchTensor.create_from_torch(k_cache, attention_mask.device)
            v_cache = TorchTensor.create_from_torch(v_cache, attention_mask.device)

        if not _MHA_GEN_DECODE_PROBE_EMITTED:
            cache_type = type(k_cache).__name__
            is_torch_tensor = isinstance(k_cache, TorchTensor)
            cache_device_type = None
            cache_data_type = None
            cache_data_is_cuda = None
            if is_torch_tensor:
                cache_device_type = getattr(getattr(k_cache, "device", None), "device_type", None)
                cache_data = getattr(k_cache, "data", None)
                cache_data_type = type(cache_data).__name__
                if torch.is_tensor(cache_data):
                    cache_data_is_cuda = bool(cache_data.is_cuda)
                elif isinstance(cache_data, tuple):
                    cache_data_is_cuda = False
            logger.info(
                f"[CACHE_PATH_PROBE] backend_device_type={getattr(self, 'device_type', None)} "
                f"compress_cache={compress_cache} attn_sparsity={attn_sparsity} "
                f"k_cache_type={cache_type} is_torch_tensor={is_torch_tensor} "
                f"cache_device_type={cache_device_type} cache_data_type={cache_data_type} "
                f"cache_data_is_cuda={cache_data_is_cuda}"
            )
            if is_torch_tensor and cache_device_type == DeviceType.MIXED:
                logger.warning(
                    "[CACHE_PATH_PROBE] k_cache is MIXED, but decode will still enter the TorchTensor branch "
                    "before _mixed_device_attention(). If you expected mixed-device attention, verify this path."
                )
            _MHA_GEN_DECODE_PROBE_EMITTED = True
        
        if isinstance(k_cache, TorchTensor):
            if attn_sparsity >= 1.0:  # Dense attention
                if compress_cache and k_cache.device.device_type == DeviceType.COMPRESSED:
                    # Compressed backing store: decompress to a new tensor first.
                    k = k_cache.device.decompress(k_cache)
                    v = v_cache.device.decompress(v_cache)
                    cache_capacity = k.shape[0]
                else:
                    k = k_cache.data
                    v = v_cache.data
                    cache_capacity = k.shape[0]
                # If the cache tensor is the FlexGen pre-allocated slab (capacity
                # ≥ src_s), write the new tokens in place at the current position
                # and take a view of the populated prefix. Otherwise (server path
                # where the cache is a fresh-per-step tensor shaped exactly to the
                # history length), fall back to concat.
                if cache_capacity >= src_s:
                    k[src_s - tgt_s:src_s] = k_new
                    v[src_s - tgt_s:src_s] = v_new
                    k = k[:src_s]
                    v = v[:src_s]
                else:
                    k = torch.cat([k, k_new], dim=0)
                    v = torch.cat([v, v_new], dim=0)
                # shape: (b * n_head, head_dim, s)
                k = k.permute(1, 2, 0).reshape(b * n_head, head_dim, src_s)
                # shape: (b * n_head, s, head_dim)
                v = v.permute(1, 0, 2).reshape(b * n_head, src_s, head_dim)
                if is_accelerator_tensor(k):
                    if not _MHA_GEN_DECODE_BRANCH_PROBE_EMITTED:
                        logger.info("[CACHE_PATH_BRANCH] decode_branch=dense_cuda")
                        _MHA_GEN_DECODE_BRANCH_PROBE_EMITTED = True
                    value = self._attention_value(q, k, v, attention_mask.data,
                        b, src_s, tgt_s, n_head, head_dim)
                else:
                    if not _MHA_GEN_DECODE_BRANCH_PROBE_EMITTED:
                        logger.info("[CACHE_PATH_BRANCH] decode_branch=dense_cpu")
                        _MHA_GEN_DECODE_BRANCH_PROBE_EMITTED = True
                    q = q.float().cpu()
                    k, v = k.float(), v.float()
                    value = self._attention_value(q, k, v, attention_mask.data,
                        b, src_s, tgt_s, n_head, head_dim).to(self.dev).half()
                        
            else:  # Sparse attention
                # shape: (s, b * n_head, head_dim)
                k = k_cache.data[:src_s]
                k[src_s - 1:src_s] = k_new
                # shape: (b * n_head, head_dim, s)
                k = k.permute(1, 2, 0).reshape(b * n_head, head_dim, src_s)

                if is_accelerator_tensor(k):
                    value = self._sparse_attention_value(q, k, v_new, v_cache,
                        attention_mask.data, b, src_s, tgt_s, n_head, head_dim,
                        attn_sparsity)
                else:
                    q = q.float().cpu()
                    value = self._sparse_attention_value(q, k, v_new, v_cache,
                        attention_mask.data, b, src_s, tgt_s, n_head, head_dim,
                        attn_sparsity).to(self.dev).half()
        else:  # Mixed device attention
            assert attn_sparsity >= 1.0
            if not _MHA_GEN_DECODE_BRANCH_PROBE_EMITTED:
                logger.info("[CACHE_PATH_BRANCH] decode_branch=mixed_device")
                _MHA_GEN_DECODE_BRANCH_PROBE_EMITTED = True
            value = self._mixed_device_attention(q, k_cache, v_cache,
                k_new, v_new, attention_mask.data, b, src_s, tgt_s,
                n_head, head_dim)

        # shape: (b, 1, h)
        value = value.permute(0, 2, 1, 3).contiguous().view(b, tgt_s, qkv_hidden_size)
        
        value = lora_linear(value, w_out.data, "o_proj")

        value.add_(inputs.data)
        
        if donate[0]: inputs.delete()
        if donate[1]: attention_mask.delete()
        
        if compress_cache:
            if comp_config.group_dim == 0:
                s_ = src_s // comp_config.group_size * comp_config.group_size
                k_new = k[:, :, s_:].permute(2, 0, 1)
                v_new = v[:, s_:, :].permute(1, 0, 2)
            k_new = self.compressed_device.compress(k_new, comp_config)
            v_new = self.compressed_device.compress(v_new, comp_config)
        else:
            k_new = TorchTensor.create_from_torch(k_new, self)
            v_new = TorchTensor.create_from_torch(v_new, self)

        return TorchTensor.create_from_torch(value, self), k_new, v_new


    def _attention_weights(self, q, k, mask, b, src_s, tgt_s, n_head, head_dim):
        # shape: (b * n_head, tgt_s, src_s)
        attn_scores = torch.bmm(q, k) / math.sqrt(head_dim)
        attn_scores = attn_scores.view(b, n_head, tgt_s, src_s).to(torch.float32)
        mask_expanded = mask.reshape(b, 1, tgt_s, src_s).to(attn_scores.device)
        if mask_expanded.dtype == torch.bool:
            attn_scores = attn_scores.masked_fill(~mask_expanded, -65504.0)
        else:
            attn_scores = attn_scores + mask_expanded
        attn_weights = F.softmax(attn_scores, dim=-1)  # [b, n_head, tgt_s, src_s]
        
        attn_weights = attn_weights.view(b * n_head, tgt_s, src_s)
        return attn_weights.to(q.dtype)


    def _attention_value(self, q, k, v, mask, b, src_s, tgt_s, n_head, head_dim):
        if (
            is_accelerator_tensor(q)
            and hasattr(F, "scaled_dot_product_attention")
            and os.environ.get("BLOOMBEE_DISABLE_SDPA_ATTENTION", "0") != "1"
        ):
            try:
                q_4d = q.reshape(b, n_head, tgt_s, head_dim)
                k_4d = k.transpose(1, 2).reshape(b, n_head, src_s, head_dim)
                v_4d = v.reshape(b, n_head, src_s, head_dim)
                attn_mask = mask.reshape(b, 1, tgt_s, src_s).to(q.device)
                if attn_mask.dtype != torch.bool:
                    attn_mask = attn_mask.to(dtype=q.dtype)
                return F.scaled_dot_product_attention(
                    q_4d,
                    k_4d,
                    v_4d,
                    attn_mask=attn_mask,
                    dropout_p=0.0,
                    is_causal=False,
                )
            except RuntimeError:
                logger.debug("SDPA attention path failed; falling back to bmm attention", exc_info=True)
        attn_weights = self._attention_weights(q, k, mask, b, src_s, tgt_s, n_head, head_dim)
        return torch.bmm(attn_weights, v).view(b, n_head, tgt_s, head_dim)

    def _sparse_attention_value(self, q, k, v_new, v_cache, mask, b,
                                src_s, tgt_s, n_head, head_dim, attn_sparsity):
        # shape: (b * n_head, 1, s)
        attn_weights = self._attention_weights(q, k, mask, b, src_s, tgt_s, n_head, head_dim)
        topk = int(attn_sparsity * (attn_weights.shape[2] - 1))
        topk_weights, topk_indices = attn_weights[:, :, :-1].topk(
            topk, dim=2, sorted=False)
        topk_indices = topk_indices.view(b * n_head, topk).transpose(0, 1)
        # shape: (b * n_head, 1, topk+1)
        attn_weights = torch.cat([topk_weights,
            attn_weights[:, :, -1].unsqueeze(-1)], dim=-1)

        if is_accelerator_tensor(k):
            v_home = v_cache
            v_buf = self.allocate((topk+1, b*n_head, head_dim), np.float16)
            topk_indices = topk_indices.cpu()
        else:
            (v_home, v_buf) = v_cache

        # shape: (s, b * n_head, head_dim)
        indices_src = topk_indices
        indices_tgt = (slice(0, indices_src.shape[0]), slice(0, v_home.shape[1]))
        general_copy(v_buf, indices_tgt, v_home, indices_src)
        v_home.device.synchronize()

        # shape: (topk+1, b * n_head, head_dim)
        v = v_buf.data[:topk+1]
        v[topk:topk+1] = v_new
        # shape: (b * n_head, topk+1, head_dim)
        v = v.permute(1, 0, 2).reshape(b * n_head, topk+1, head_dim)

        # shape: (b * n_head, 1, head_dim)
        return torch.bmm(attn_weights, v).view(b, n_head, tgt_s, head_dim)

    def _mixed_device_attention(self, q, k_cache, v_cache, k_new, v_new,
            mask, b, src_s, tgt_s, n_head, head_dim):
        # The caches are stored on both gpu and cpu.
        # Compute attention on gpu for caches stored on gpu.
        # Compute attention on cpu for caches stored on cpu.
        k_gpu, k_cpu = k_cache[0].data, k_cache[1].data
        v_gpu, v_cpu = v_cache[0].data, v_cache[1].data
        seg = k_gpu.shape[1]

        # Compute GPU part
        b_gpu = seg // n_head
        q_gpu = q[:seg]
        # shape: (s, b * n_head, head_dim)
        k_gpu = k_gpu[:src_s, :seg, :]
        v_gpu = v_gpu[:src_s, :seg, :]
        k_gpu[src_s-1:src_s, :, :] = k_new[:, :seg, :]
        v_gpu[src_s-1:src_s, :, :] = v_new[:, :seg, :]
        # shape: (b * n_head, head_dim, s)
        k_gpu = k_gpu.permute(1, 2, 0)
        # shape: (b * n_head, s, head_dim)
        v_gpu = v_gpu.permute(1, 0, 2)

        mask_gpu = mask[:b_gpu].to(self.dev)
        value_gpu = self._attention_value(q_gpu, k_gpu, v_gpu, mask_gpu,
            b_gpu, src_s, tgt_s, n_head, head_dim)

        # Compute CPU Part
        b_cpu = b - b_gpu
        q_cpu = q[seg:].float().cpu()
        # shape: (s, b * n_head, head_dim)
        k_cpu = k_cpu[:src_s, seg:, :]
        v_cpu = v_cpu[:src_s, seg:, :]
        k_cpu[src_s-1:src_s, :, :] = k_new[:, seg:, :]
        v_cpu[src_s-1:src_s, :, :] = v_new[:, seg:, :]
        # shape: (b * n_head, head_dim, s)
        k_cpu = k_cpu.permute(1, 2, 0)
        # shape: (b * n_head, s, head_dim)
        v_cpu = v_cpu.permute(1, 0, 2)

        mask_cpu = mask[b_gpu:]
        value_cpu = self._attention_value(q_cpu, k_cpu, v_cpu, mask_cpu,
            b_cpu, src_s, tgt_s, n_head, head_dim)

        value = torch.cat([value_gpu, value_cpu.to(self.dev).half()], dim=0)
        return value

    def mlp(self, inputs, wi, bi, wo, bo, w_ln, b_ln, donate):
        # decompress weights
        if wi.device.device_type == DeviceType.COMPRESSED:
            wi = wi.device.decompress(wi)
            wo = wo.device.decompress(wo)

        b, s, h = inputs.shape

        out = F.layer_norm(inputs.data, (h,), weight=w_ln.data, bias=b_ln.data)
        out = F.linear(out, wi.data, bias=bi.data)
        F.relu(out, inplace=True)
       
        out = F.linear(out, wo.data, bias=bo.data)

        out.add_(inputs.data)
        if donate[0]: inputs.delete()
        return TorchTensor.create_from_torch(out, self)

    def mlp_llama(self, inputs, gate, down, up, donate, config, post_attention_layernorm):
        if gate.device.device_type == DeviceType.COMPRESSED:
            gate = gate.device.decompress(gate)
            down = down.device.decompress(down)
            up = up.device.decompress(up)
        b, s, h = inputs.shape
        hidden_act = config.hidden_act
        act_fn = ACT2FN[hidden_act]
        src_out = rms_norm(
            inputs.data,
            post_attention_layernorm.data,
            variance_epsilon=float(getattr(config, "rms_norm_eps", 1e-5)),
        )
        # src_out = F.layer_norm(inputs.data, (h,), weight=post_attention_layernorm.data)
        out = lora_linear(
            act_fn(lora_linear(src_out, gate.data, "gate_proj"))
            * lora_linear(src_out, up.data, "up_proj"), down.data, "down_proj"
        )

        out.add_(inputs.data)
        # if donate[0]: inputs.delete()
        return TorchTensor.create_from_torch(out, self)

    def synchronize(self):
        # A CPU "device" still has to wait for in-flight accelerator copies (the original behavior).
        accelerator_synchronize(self.dev if self.dev.type == "mps" else None)

    def mem_stats(self):
        if self.device_type == DeviceType.CUDA:
            cur_mem = torch.cuda.memory_allocated(self.dev)
            peak_mem = torch.cuda.max_memory_allocated(self.dev)
        elif self.device_type == DeviceType.MPS:
            cur_mem = memory_allocated(self.dev)
            peak_mem = 0
        elif self.device_type == DeviceType.CPU:
            cur_mem = cpu_mem_stats()
            peak_mem = 0
        else:
            raise NotImplementedError()

        return cur_mem, peak_mem

    def print_stats(self, output_file=None):
        accelerator_synchronize(self.dev if self.dev.type == "mps" else None)
        cur_mem, peak_mem = self.mem_stats()

        if output_file is not None:
            with open(output_file, "w") as f:
                f.write(f"TorchDevice: {self.name}\n")
                f.write(f"  cur_mem: {cur_mem/GB:.4f} GB, "
                        f" peak_mem: {peak_mem/GB:.4f} GB\n")
        else:
            dprint(f"TorchDevice: {self.name}")
            dprint(f"  cur_mem: {cur_mem/GB:.4f} GB, "
                   f" peak_mem: {peak_mem/GB:.4f} GB")

        return cur_mem, peak_mem

    def __str__(self):
        return f"TorchDevice(name={self.name})"

class TorchDisk:
    """Manage tensors stored on a disk."""

    def __init__(self, path, mem_capacity=None, cuda_id=0, num_copy_threads=4):
        self.name = path
        self.path = os.path.abspath(os.path.expanduser(path))
        self.mem_capacity = mem_capacity

        self.device_type = DeviceType.DISK
        # TorchCompressedDevice = compression.TorchCompressedDevice
        self.compressed_device = TorchCompressedDevice(self)
        dprint('TorchDisk, self.compressed_device ', self.compressed_device)

        if os.path.exists(self.path):
            assert os.path.isdir(self.path)
        else:
            os.makedirs(self.path)

        self.links = {}

        # # Copy threads
        self.copy_queue = queue.Queue()
        self.copy_threads = [
            threading.Thread(
                target=copy_worker_func, args=(self.copy_queue, cuda_id)
            ) for _ in range(num_copy_threads)
        ]
        for t in self.copy_threads:
            t.start()

        global global_disk_device
        global_disk_device = self

    def add_link(self, link):
        dst = link.b if link.a == self else link.a
        self.links[dst] = link

    def allocate(self, shape, dtype, pin_memory=None, name=None):
        name = name or TorchTensor.next_name()
        path = os.path.join(self.path, name)
        np.lib.format.open_memmap(path, mode="w+", shape=shape, dtype=dtype)
        return TorchTensor(shape, np_dtype_to_torch_dtype[dtype],
                           path, self, name=name)

    def delete(self, tensor):
        if os.path.exists(tensor.data) and tensor.delete_file:
            os.remove(tensor.data)

    def init_cache_one_gpu_batch(self, config, task, policy, descriptor=None):
        shape, _ = _kv_cache_shape_from_descriptor(config, task, policy, descriptor)
        k_cache = self.allocate(shape, np.float16)
        v_cache = self.allocate(shape, np.float16)
        return k_cache, v_cache

    def submit_copy(self, *args):
        self.copy_queue.put_nowait(args)

    def synchronize(self):
        self.copy_queue.join()

    def close_copy_threads(self):
        for _ in range(len(self.copy_threads)):
            self.copy_queue.put_nowait(None)
        for t in self.copy_threads:
            t.join()
        self.copy_queue.join()
        self.copy_queue = None

    def mem_stats(self):
        raise NotImplementedError()

    def print_stats(self):
        raise NotImplementedError()

    def __del__(self):
        if self.copy_queue:
            self.close_copy_threads()


# Segment dimension for tensors stored on TorchMixedDevice
SEG_DIM = 1

class TorchMixedDevice:
    """Manage tensors stored on multiple physical devices."""

    def __init__(self, base_devices):
        self.name = "mixed"
        self.device_type = DeviceType.MIXED
        self.base_devices = base_devices

    def allocate(self, shape, dtype, seg_lengths, pin_memory=None, name=None):
        assert sum(seg_lengths) == shape[SEG_DIM]
        assert len(seg_lengths) == len(self.base_devices)
        seg_points = [0]
        for l in seg_lengths:
            seg_points.append(seg_points[-1] + l)

        devices = self.base_devices
        tensors = []
        for i in range(len(devices)):
            seg_len = seg_points[i+1] - seg_points[i]
            if seg_len == 0:
                tensors.append(None)
            else:
                seg_shape = shape[:SEG_DIM] + (seg_len,) + shape[SEG_DIM+1:]
                tensors.append(devices[i].allocate(seg_shape, dtype,
                    pin_memory=pin_memory))

        return TorchTensor(shape, np_dtype_to_torch_dtype[dtype],
                           (tensors, seg_points), self, name=name)

    def delete(self, tensor):
        for x in self.tensor.data[0]:
            if x:
                x.delete()

    def init_cache_one_gpu_batch(self, config, task, policy, descriptor=None):
        shape, num_heads_for_shape = _kv_cache_shape_from_descriptor(config, task, policy, descriptor)

        # We have to round to a multiple of `num_head`
        if policy.cache_disk_percent == 0:
            len_gpu = int(shape[SEG_DIM] * policy.cache_gpu_percent / 100) // num_heads_for_shape * num_heads_for_shape
            len_cpu = shape[SEG_DIM]  - len_gpu
            len_disk = 0
        else:
            len_gpu = int(shape[SEG_DIM] * policy.cache_gpu_percent / 100) // num_heads_for_shape * num_heads_for_shape
            len_cpu = int(shape[SEG_DIM] * policy.cache_cpu_percent / 100) // num_heads_for_shape * num_heads_for_shape
            len_disk = shape[SEG_DIM] - len_gpu - len_cpu
        lens = [len_gpu, len_cpu, len_disk]

        pin_memory = False
        k_cache = self.allocate(shape, np.float16,
            seg_lengths=lens, pin_memory=pin_memory)
        v_cache = self.allocate(shape, np.float16,
            seg_lengths=lens, pin_memory=pin_memory)
        return k_cache, v_cache


class TorchLink:
    """An I/O link between two devices."""

    def __init__(self, a, b, a_to_b_bandwidth, b_to_a_bandwidth):
        self.a = a
        self.b = b
        self.a_to_b_bandwidth = a_to_b_bandwidth
        self.b_to_a_bandwidth = b_to_a_bandwidth

        a.add_link(self)
        b.add_link(self)

    def io_time(self, src, dst, size):
        if src == self.a:
            assert dst == self.b
            bandwidth = self.a_to_b_bandwidth
        elif src == self.b:
            assert dst == self.a
            bandwidth = self.b_to_a_bandwidth
        else:
            raise ValueError(f"Invalid source {src}")

        if force_io_time is not None:
            return force_io_time

        return size / bandwidth


def general_copy(dst: TorchTensor, dst_indices: Tuple[slice],
                 src: TorchTensor, src_indices: Tuple[slice]):
    """Launch a general asynchronous copy between two tensors.
    It is equivalent to `dst[dst_indices] = src[src_indices]` in numpy syntax.
    The copy is asynchronous. To wait for the copy to complete, you need to call
    >>> env.disk.synchronize()
    >>> torch.cuda.synchronize()
    """
    if dst.device.device_type == DeviceType.MIXED:
        # The tensor is on mixed devices, do recursive calls
        assert src.device.device_type != DeviceType.MIXED
        seg_points = dst.data[1]

        for i in range(len(dst.device.base_devices)):
            if seg_points[i] == seg_points[i+1]:
                continue
            src_indices = src_indices or tuple(slice(0, x) for x in src.shape)
            dst_indices = dst_indices or tuple(slice(0, x) for x in dst.shape)
            tmp_src_indices = cut_indices(src_indices, seg_points[i], seg_points[i+1])
            tmp_dst_indices = cut_indices(dst_indices, seg_points[i], seg_points[i+1],
                base=seg_points[i])
            general_copy(dst.data[0][i], tmp_dst_indices, src, tmp_src_indices)
    elif src.device.device_type == DeviceType.MIXED:
        # The tensor is on mixed devices, do recursive calls
        assert dst.device.device_type != DeviceType.MIXED
        seg_points = src.data[1]

        for i in range(len(src.device.base_devices)):
            if seg_points[i] == seg_points[i+1]:
                continue
            src_indices = src_indices or tuple(slice(0, x) for x in src.shape)
            dst_indices = dst_indices or tuple(slice(0, x) for x in dst.shape)
            tmp_src_indices = cut_indices(src_indices, seg_points[i], seg_points[i+1],
                base=seg_points[i])
            tmp_dst_indices = cut_indices(dst_indices, seg_points[i], seg_points[i+1])
            general_copy(dst, tmp_dst_indices, src.data[0][i], tmp_src_indices)
    elif (src.device.device_type == DeviceType.COMPRESSED or
          dst.device.device_type == DeviceType.COMPRESSED):
        # The tensor is compressed, do recursive calls
        general_copy_compressed(dst, dst_indices, src, src_indices)
    elif src.device.device_type == DeviceType.DISK:
        # The tensor is on the disk, dispatch to copy threads for asynchronous copy
        src.device.submit_copy(dst, dst_indices, src, src_indices)
    elif dst.device.device_type == DeviceType.DISK:
        # The tensor is on the disk, dispatch to copy threads for asynchronous copy
        dst.device.submit_copy(dst, dst_indices, src, src_indices)
    elif (src.device.device_type == DeviceType.CUDA and
          dst.device.device_type == DeviceType.CPU and
          not dst.data.is_pinned() and src.shape[0] > 1):
        # The cpu tensor is not pinned, dispatch to copy threads and use pin_memory
        # as a relay
        global_disk_device.submit_copy(dst, dst_indices, src, src_indices)
    elif (src.device.device_type == DeviceType.CPU and
          dst.device.device_type == DeviceType.CUDA and
          not src.data.is_pinned()):
        # The cpu tensor is not pinned, use pin_memory as a relay
        src = src.data[src_indices] if src_indices else src.data
        dst = dst.data[dst_indices] if dst_indices else dst.data
        src = src.pin_memory()
        dst.copy_(src, non_blocking=True)
    else:
        # The normal path
        src = src.data[src_indices] if src_indices else src.data
        dst = dst.data[dst_indices] if dst_indices else dst.data
        dst.copy_(src, non_blocking=True)


def cut_indices(indices, start, stop, base=0):
    assert all(x.step is None for x in indices)
    seg = indices[SEG_DIM]
    return (indices[:SEG_DIM] +
            (slice(max(seg.start, start) - base, min(seg.stop, stop) - base),) +
            indices[SEG_DIM + 1:])


def map_to_torch_tensor(tensor, indices):
    if tensor.device.device_type == DeviceType.DISK:
        data = torch.from_numpy(np.lib.format.open_memmap(tensor.data))
    else:
        data = tensor.data

    # BC: this is supposed to only handle the sparse v_cache case
    if torch.is_tensor(indices):
        return vector_gather(data, indices)
    return data[indices] if indices else data


def copy_worker_func(queue, cuda_id):
    """The copy worker thread."""
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(cuda_id)
        # Pinned cpu buffer used as a relay for cpu <-> cuda copies
        cpu_buf = torch.empty((1 * GB,), dtype=torch.float16, pin_memory=True)
    else:
        # CPU / MPS: no pinned memory or streams, copy directly
        cpu_buf = None
    copy_stream = make_stream()

    with stream_context(copy_stream), torch.inference_mode():
        while True:
            item = queue.get()
            if item is None:
                queue.task_done()
                return

            dst, dst_indices, src, src_indices = item
            src_data = map_to_torch_tensor(src, src_indices)
            dst_data = map_to_torch_tensor(dst, dst_indices)

            if use_cuda and (src.device.device_type == DeviceType.CUDA or
                             dst.device.device_type == DeviceType.CUDA):
                # Use a pinned cpu buffer as a relay
                size = np.prod(src_data.shape)
                tmp_cpu_buf = cpu_buf[:size].view(src_data.shape)
                tmp_cpu_buf.copy_(src_data)
                dst_data.copy_(tmp_cpu_buf)
            else:
                dst_data.copy_(src_data)

            queue.task_done()

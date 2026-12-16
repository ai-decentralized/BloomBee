"""Monolithic span executor: one CUDA-graph replay instead of N eager block calls.

A BloomBee worker that owns a contiguous layer range already has those layers
loaded as HF decoder layers. This executor repacks their weights (fused QKV,
fused gate/up), keeps a static KV cache and captures the decode step as a CUDA
graph. The RPC contract is unchanged: hidden states in, hidden states out, so
the executor can serve any contiguous span (0:28 on a single worker, or 0:14 /
14:28 in a pipeline).

Differences from the normal FlexGen path that matter for semantics:
* the final norm is NOT applied (the client owns it, exactly like the regular
  block path);
* one active session per executor (static KV buffers); the pool hands one replica
  to each session, sharing the packed weights but not the KV cache, so concurrent
  sessions cannot overwrite each other;
* supports dense decoder stacks with RMSNorm + GQA attention (Qwen3/Qwen2/Llama
  family). Anything else raises and the caller falls back to the normal path.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


_T_MIN = 0.05
_UNIFORM_BITS = int(os.environ.get("BLOOMBEE_SAMPLING_UNIFORM_BITS", "19"))
_UNIFORM_SIZE = 1 << _UNIFORM_BITS


class _Sampling:
    """Per-row sampling state: temperature, top-p and a reproducible random stream.

    Two constraints shaped this. The head runs *inside* a captured graph, so the
    parameters and the randomness must be device buffers (a host write before a
    replay, never a re-capture). And a session's stream must not depend on how busy
    the deployment is: generators advance on every replay of the shared row graph,
    including replays that belong to other sessions, which made a seeded run
    irreproducible under load (measured: 3 of 4 sessions differed from their solo
    run). So the randomness is a uniform table plus a per-row counter: the counter
    advances by one only when that row actually decodes, the draw is a gather at
    `counter % size`, and a seed is just the starting offset. Same seed and same
    number of own steps -> same tokens, whatever the row and whatever the crowd.
    """

    def __init__(self, rows: int, device: torch.device, dtype: torch.dtype,
                 temperature: float, top_p: float, seed: int, kcap: int) -> None:
        self.rows = int(rows)
        # The scale is applied in fp16 (the head GEMM dominates otherwise), so the
        # smallest usable temperature is one where |hidden| / T stays inside fp16:
        # 0.05 keeps a 1000-magnitude activation below the 65504 ceiling and is
        # already indistinguishable from greedy sampling.
        self.temperature = torch.full((self.rows,), max(_T_MIN, float(temperature)),
                                      dtype=dtype, device=device)
        self.top_p = torch.full((self.rows,), float(top_p), dtype=dtype, device=device)
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        # one shared 1-D table: the draw at a given counter must not depend on which
        # row a session happens to hold, or a seeded run would differ between a solo
        # and a concurrent run (that is exactly how this was caught)
        self.uniform = torch.rand(_UNIFORM_SIZE, dtype=torch.float32, device=device,
                                  generator=gen)
        self.counter = torch.zeros(self.rows, dtype=torch.long, device=device)
        self.draw = torch.zeros(self.rows, 1, dtype=torch.float32, device=device)
        self.kcap = int(kcap)
        self.tokens = torch.zeros(self.rows, 1, dtype=torch.long, device=device)

    def seed_of(self, seed: int) -> int:
        """Where a seed starts in the table: spread out, so two seeds never alias."""
        return (int(seed) * 7919) % _UNIFORM_SIZE


class MonolithicSpanExecutor:
    """Runs a contiguous range of already-loaded HF decoder layers as one graph."""

    def __init__(
        self,
        blocks: Sequence[torch.nn.Module],
        config,
        dtype: torch.dtype = torch.float16,
        max_len: int = 2048,
        device: str = "cuda",
        start_layer: int = 0,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.max_len = int(max_len)
        self.device = torch.device(device)
        self.is_cpu = self.device.type == "cpu"
        self.start_layer = int(start_layer)
        self.end_layer = self.start_layer + len(blocks)
        self.embed_w = None
        self.lm_w = None
        self.norm_w = None
        self.tok_in = None
        self.out_tok = None
        self.out_hid = None
        self._pos = 0
        self.rows = 0
        self.kv_rows = None
        self._row_graphs = {}
        # sampling is a deployment constant: the head is captured, so enabling it is
        # decided before the first graph (see _Sampling)
        self._samp_cfg = dict(
            enabled=os.environ.get("BLOOMBEE_SAMPLING", "0") == "1",
            temperature=float(os.environ.get("BLOOMBEE_SAMPLING_TEMPERATURE", "0.7")),
            top_p=float(os.environ.get("BLOOMBEE_SAMPLING_TOP_P", "0.9")),
            seed=int(os.environ.get("BLOOMBEE_SAMPLING_SEED", "0")),
            kcap=int(os.environ.get("BLOOMBEE_SAMPLING_TOP_K", "256")),
        )
        self._samp_single: Optional[_Sampling] = None
        self._samp_rows: Optional[_Sampling] = None

        cfg = config
        self.hidden = int(cfg.hidden_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", self.hidden // self.n_heads))
        self.eps = float(cfg.rms_norm_eps)
        self.inter = int(cfg.intermediate_size)

        self.blocks = list(blocks)
        self.n_layers = len(self.blocks)
        self._hf_cache = None
        self._hf_forwards: List = []
        self._pack(blocks)
        if self.is_cpu:
            self._hf_forwards = [self._cache_friendly_forward(b) for b in self.blocks]
        self.cos, self.sin, self.sin_signed = self._rope_tables()
        # the GPU path reads the packed copies only; dropping the HF layers here
        # frees a second full model (1.7B: 3.1 GiB) once Pack has run
        if not self.is_cpu:
            self.blocks = []
        self._allocate(self.n_layers)
        self._session_started = False
        self._graphs: Dict[int, Tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._capture_failed = set()
        self._prefill_graphs: Dict[int, Tuple] = {}
        self._x: Optional[torch.Tensor] = None
        logger.info(
            "[MONOLITHIC] span %d:%d ready (%d layers, dtype=%s, max_len=%d)",
            self.start_layer, self.end_layer, len(blocks), dtype, self.max_len,
        )

    @staticmethod
    def _cache_friendly_forward(blk):
        """Prefer the transformers forward, which honours past_key_values.

        BloomBee wraps each decoder layer (WrappedQwen3Block subclasses the HF
        layer) and overrides forward with a stateless version that takes
        `layer_past` and silently ignores `past_key_values`. Calling that on CPU
        made every decode step see only the new token: prefill looked right, the
        next token was garbage. The base class implementation has the standard
        signature, so bind it to the same module.
        """
        import inspect

        if "past_key_values" in inspect.signature(blk.forward).parameters:
            return blk.forward
        for cls in type(blk).__mro__:
            fwd = cls.__dict__.get("forward")
            if fwd is None or not cls.__module__.startswith("transformers"):
                continue
            try:
                params = inspect.signature(fwd).parameters
            except (TypeError, ValueError):
                continue
            if "past_key_values" in params and "use_cache" in params:
                return fwd.__get__(blk, type(blk))
        return blk.forward

    # ------------------------------------------------------------------ packing
    def _pack(self, blocks: Sequence[torch.nn.Module]) -> None:
        dev, dt = self.device, self.dtype
        self.packed: List[dict] = []
        with torch.no_grad():
            for blk in blocks:
                attn, mlp = blk.self_attn, blk.mlp

                def bias(proj, n):
                    b = getattr(proj, "bias", None)
                    return b if b is not None else torch.zeros(n, dtype=dt, device=dev)

                entry = {
                    "ln1": blk.input_layernorm.weight.detach().to(dev, dt).contiguous(),
                    "qkv_w": torch.cat(
                        [attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], dim=0
                    ).detach().to(dev, dt).contiguous(),
                    "qkv_b": torch.cat(
                        [bias(attn.q_proj, self.n_heads * self.head_dim),
                         bias(attn.k_proj, self.n_kv * self.head_dim),
                         bias(attn.v_proj, self.n_kv * self.head_dim)], dim=0
                    ).detach().to(dev, dt).contiguous(),
                    "o_w": attn.o_proj.weight.detach().to(dev, dt).contiguous(),
                    "ln2": blk.post_attention_layernorm.weight.detach().to(dev, dt).contiguous(),
                    "gu_w": torch.cat(
                        [mlp.gate_proj.weight, mlp.up_proj.weight], dim=0
                    ).detach().to(dev, dt).contiguous(),
                    "down_w": mlp.down_proj.weight.detach().to(dev, dt).contiguous(),
                }
                qn = getattr(attn, "q_norm", None)
                kn = getattr(attn, "k_norm", None)
                entry["q_norm"] = qn.weight.detach().to(dev, dt).contiguous() if qn is not None else None
                entry["k_norm"] = kn.weight.detach().to(dev, dt).contiguous() if kn is not None else None
                self.packed.append(entry)

    def _rope_tables(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """RoPE tables, taken from the model's own rotary embedding when possible.

        Reading `config.rope_theta` is not enough: Qwen3 keeps 1e6 in its rotary
        module while the config attribute is absent, so a fallback to 10000
        silently scrambled every position past 0 (position 0 is identity for any
        base, which is why the first token of a prompt still looked right).
        """
        inv = None
        for blk in self.blocks:
            rot = getattr(getattr(blk, "self_attn", None), "rotary_emb", None)
            inv_freq = getattr(rot, "inv_freq", None)
            if inv_freq is not None:
                inv = inv_freq.detach().to(self.device, torch.float32).flatten()[: self.head_dim // 2]
                break
        if inv is None:
            cfg = self.config
            base = getattr(cfg, "rope_theta", None)
            if base is None:  # newer transformers keeps it in rope_parameters
                params = getattr(cfg, "rope_parameters", None)
                base = params.get("rope_theta") if isinstance(params, dict) else None
            base = float(base if base is not None else 10000.0)
            inv = 1.0 / (base ** (torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32)
                                  / self.head_dim))
        pos = torch.arange(self.max_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(self.dtype).contiguous()
        sin = emb.sin().to(self.dtype).contiguous()
        # rotate_half(t) = cat([-t2, t1]); the negation is a constant, so fold it
        # into the sine table (`[-sin1, sin2]`) and rotate with `cat([t2, t1])`:
        # the same arithmetic with one kernel less per tensor per layer (56 fewer
        # kernel launches per step). The CPU path keeps the plain table because it
        # hands cos/sin to the HF layer, which negates on its own.
        sin_signed = torch.cat([-sin[:, : self.head_dim // 2], sin[:, self.head_dim // 2:]], dim=-1)
        return cos, sin, sin_signed.contiguous()

    def _allocate(self, n_layers: int) -> None:
        dev, dt = self.device, self.dtype
        self.kv = [
            (torch.zeros(1, self.n_kv, self.max_len, self.head_dim, dtype=dt, device=dev),
             torch.zeros(1, self.n_kv, self.max_len, self.head_dim, dtype=dt, device=dev))
            for _ in range(n_layers)
        ]
        # row p = 0 for j <= p, -inf otherwise; gathered inside the graph, no per-step H2D
        idx = torch.arange(self.max_len, device=dev)
        self.causal = torch.where(idx.unsqueeze(0) <= idx.unsqueeze(1), 0.0, float("-inf")).to(dt).contiguous()
        self.pos_in = torch.zeros(1, dtype=torch.long, device=dev)
        self.x_in = torch.zeros(1, 1, self.hidden, dtype=dt, device=dev)
        self.out_hid = torch.zeros(1, 1, self.hidden, dtype=dt, device=dev)

    # --------------------------------------------------------------- math core
    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Fused RMSNorm: one kernel instead of the seven the manual form costs.

        There are four norms per layer, so at 28 layers the manual version paid
        ~780 tiny kernels per token and a float upcast on top.
        """
        return F.rms_norm(x, (x.shape[-1],), w, self.eps)

    def _attend(self, q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """GQA attention without SDPA; `mask` is [b, 1, t, S] additive.

        SDPA with such a mask picks the math fallback and costs 0.19 ms per layer
        at one row and 1.33 ms at eight; the mask add and the softmax then run on a
        broadcast copy of [rows, heads, t, S].

        The two products are issued as flat `bmm` over (batch * kv_head) rather than
        as a 5-D broadcast matmul: torch's broadcast path for [b, kv, groups, t, hd]
        lands on a batched-GEMV kernel that costs 38 us per layer at one row, while
        the same math spelled as `bmm` of [b*kv, groups*t, hd] costs 16 us, so the
        28-layer step loses 0.7 ms for nothing. Same arithmetic, same order of the
        reduction, only a kernel-selection difference.
        """
        b, n_heads, t, hd = q.shape
        n_kv = self.n_kv
        groups = n_heads // n_kv
        s = kc.shape[-2]
        qb = q.reshape(b * n_kv, groups * t, hd)
        kb = kc.reshape(b * n_kv, s, hd).transpose(1, 2)
        scores = torch.bmm(qb, kb).view(b, n_kv, groups, t, s)
        scores = scores * (hd ** -0.5) + mask.view(b, 1, 1, t, -1)
        probs = torch.softmax(scores, dim=-1).view(b * n_kv, groups * t, s)
        out = torch.bmm(probs, vc.reshape(b * n_kv, s, hd))
        return out.view(b, n_heads, t, hd)

    @staticmethod
    def _rotate(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, hd: int) -> torch.Tensor:
        """`sin` here is the signed table `[-sin1, sin2]` (see _rope_tables).

        Three kernels per tensor (mul, cat, addcmul) instead of five; at 4 KiB of
        data each of these is pure launch cost, so the count is what matters.
        """
        half = torch.cat([t[..., hd // 2:], t[..., : hd // 2]], dim=-1)
        return torch.addcmul(t.mul(cos), half, sin)

    def _stack_cpu(self, h: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """CPU path: run the original HF decoder layers with a DynamicCache.

        transformers' per-layer CPU kernels are ~4x faster than the manual
        unpacked math used for the GPU graph, so on CPU we reuse them.
        """
        from transformers.cache_utils import DynamicCache

        if self._hf_cache is None:
            self._hf_cache = DynamicCache()
        pos = positions.reshape(1, -1)
        idx = pos.reshape(-1)
        cos = self.cos.index_select(0, idx).view(1, -1, self.head_dim)
        sin = self.sin.index_select(0, idx).view(1, -1, self.head_dim)
        for fwd in (self._hf_forwards or [b.forward for b in self.blocks]):
            out = fwd(
                h,
                position_embeddings=(cos, sin),
                past_key_values=self._hf_cache,
                use_cache=True,
                attention_mask=None,
            )
            # Keep the cache the layer hands back: some wrappers return a new cache
            # instead of mutating the one passed in, and then decode silently runs
            # with an empty cache (only the newest token is attended to).
            if isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                self._hf_cache = out[1]
            h = out[0] if isinstance(out, tuple) else out
        return h

    def _stack(self, h: torch.Tensor, positions: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.is_cpu:
            return self._stack_cpu(h, positions)
        b, t, _ = h.shape
        hd = self.head_dim
        cos = self.cos.index_select(0, positions.reshape(-1)).view(b, 1, t, hd)
        sin = self.sin_signed.index_select(0, positions.reshape(-1)).view(b, 1, t, hd)
        if t == 1:  # identical for every layer: gather once instead of 28 times
            mask = self.causal.index_select(0, positions.reshape(-1)).view(1, 1, 1, -1)
        for li, w in enumerate(self.packed):
            n = self._rms(h, w["ln1"])
            qkv = torch.addmm(w["qkv_b"], n.reshape(-1, self.hidden), w["qkv_w"].t()).view(b, t, -1)
            q, k, v = qkv.split(
                [self.n_heads * hd, self.n_kv * hd, self.n_kv * hd], dim=-1
            )
            q = q.view(b, t, self.n_heads, hd)
            k = k.view(b, t, self.n_kv, hd)
            v = v.view(b, t, self.n_kv, hd)
            if w["q_norm"] is not None:
                q = self._rms(q, w["q_norm"])
            if w["k_norm"] is not None:
                k = self._rms(k, w["k_norm"])
            q = self._rotate(q.transpose(1, 2), cos, sin, hd)
            k = self._rotate(k.transpose(1, 2), cos, sin, hd)
            v = v.transpose(1, 2)
            kc, vc = self.kv[li]
            if t == 1:
                kc.index_copy_(2, positions.reshape(-1), k)
                vc.index_copy_(2, positions.reshape(-1), v)
                attn = self._attend(q, kc, vc, mask)
            else:
                kc[:, :, :t] = k
                vc[:, :, :t] = v
                attn = self._attend(q, kc[:, :, :t], vc[:, :, :t], mask)
            h = h + attn.transpose(1, 2).reshape(b, t, self.n_heads * hd) @ w["o_w"].t()
            n = self._rms(h, w["ln2"])
            gu = n @ w["gu_w"].t()
            g, u = gu.split([self.inter, self.inter], dim=-1)
            h = h + F.silu(g).mul_(u) @ w["down_w"].t()
        return h

    # ------------------------------------------------------------- row batching
    def enable_rows(self, rows: int) -> None:
        """Serve `rows` sessions concurrently in one replay (one KV row per session).

        Each session keeps its own slot in a [rows, heads, max_len, dim] cache and
        its own position; one replay processes one token per session, so the weights
        are read once for all of them. Only the paths a chain stage needs are
        captured: hidden states in/out and tokens in/tokens out.
        """
        self.rows = int(rows)
        dev, dt, hd = self.device, self.dtype, self.head_dim
        self.kv_rows = [
            (torch.zeros(self.rows, self.n_kv, self.max_len, hd, dtype=dt, device=dev),
             torch.zeros(self.rows, self.n_kv, self.max_len, hd, dtype=dt, device=dev))
            for _ in self.packed
        ]
        self.pos_rows = torch.zeros(self.rows, dtype=torch.long, device=dev)
        self.pos_now = torch.zeros(self.rows, dtype=torch.long, device=dev)
        self.tok_rows = torch.zeros(self.rows, 1, dtype=torch.long, device=dev)
        self.x_rows = torch.zeros(self.rows, 1, self.hidden, dtype=dt, device=dev)
        self.out_tok_rows = torch.zeros(self.rows, 1, dtype=torch.long, device=dev)
        self.out_hid_rows = torch.zeros(self.rows, 1, self.hidden, dtype=dt, device=dev)
        self._row_graphs = {}
        # The width must not depend on how many clients happen to be online: a
        # different GEMM tiling can flip a token at an fp16 near-tie, and then the
        # same prompt would decode differently depending on the load.
        self._sampling_rows(self.rows)  # must exist before the graphs are captured
        if not self.is_cpu:
            self._capture_rows()
        logger.info("[MONOLITHIC] row mode: %d rows, one replay per step", self.rows)

    def _stack_rows(self, h: torch.Tensor, positions: torch.Tensor, mask: Optional[torch.Tensor] = None,
                    kv: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None) -> torch.Tensor:
        """Span math over rows [b, t, H]; every row has its own positions.

        `positions` is [b] (one token per row) or [b, t] (a prompt: t positions of
        one row). The row cache is [rows, heads, seq, dim]; a row's write is one
        `index_copy_` over the flattened [rows*heads*seq, dim] view, so no per-head
        loop and no strided copy for attention.
        """
        b, t, _ = h.shape
        hd = self.head_dim
        if positions.dim() == 1:  # one per row, or one per token of a single row
            positions = positions.view(b, t) if positions.numel() == b * t else positions.view(b, 1)
        pflat = positions.reshape(-1)
        cos = self.cos.index_select(0, pflat).view(b, 1, t, hd)
        sin = self.sin_signed.index_select(0, pflat).view(b, 1, t, hd)
        if mask is None:
            mask = self.causal.index_select(0, pflat).view(b, 1, t, -1)
        heads = torch.arange(self.n_kv, device=self.device).view(1, -1)
        row_base = (torch.arange(b, device=self.device) * self.n_kv).view(b, 1) + heads  # [b, heads]
        for li, w in enumerate(self.packed):
            n = self._rms(h, w["ln1"])
            qkv = torch.addmm(w["qkv_b"], n.reshape(-1, self.hidden), w["qkv_w"].t()).view(b, t, -1)
            q, k, v = qkv.split([self.n_heads * hd, self.n_kv * hd, self.n_kv * hd], dim=-1)
            q = q.view(b, t, self.n_heads, hd)
            k = k.view(b, t, self.n_kv, hd)
            v = v.view(b, t, self.n_kv, hd)
            if w["q_norm"] is not None:
                q = self._rms(q, w["q_norm"])
            if w["k_norm"] is not None:
                k = self._rms(k, w["k_norm"])
            q = self._rotate(q.transpose(1, 2), cos, sin, hd)
            k = self._rotate(k.transpose(1, 2), cos, sin, hd)
            v = v.transpose(1, 2)
            kc, vc = (self.kv_rows if kv is None else kv)[li]
            flat_k = kc.view(-1, hd)
            flat_v = vc.view(-1, hd)
            # one write for every (row, head, position): the address of a row's
            # token is (row * heads + head) * max_len + position
            idx = (row_base[:, :, None] * self.max_len + positions[:, None, :]).reshape(-1)
            flat_k.index_copy_(0, idx, k.reshape(-1, hd))
            flat_v.index_copy_(0, idx, v.reshape(-1, hd))
            if t == 1:
                keys_k, keys_v = kc, vc
            else:  # a prompt fills positions 0..t-1 of its row: only those can be read
                keys_k, keys_v = kc[:, :, :t], vc[:, :, :t]
            attn = self._attend(q, keys_k, keys_v, mask)
            h = torch.addmm(
                h.reshape(b * t, self.hidden),
                attn.transpose(1, 2).reshape(b * t, self.n_heads * hd),
                w["o_w"].t(),
            ).view(b, t, self.hidden)
            n = self._rms(h, w["ln2"])
            gu = n.reshape(-1, self.hidden).matmul(w["gu_w"].t()).view(b, t, -1)
            g, u = gu.split([self.inter, self.inter], dim=-1)
            h = torch.addmm(
                h.reshape(b * t, self.hidden),
                F.silu(g).mul_(u).reshape(b * t, self.inter),
                w["down_w"].t(),
            ).view(b, t, self.hidden)
        return h

    def _capture_rows(self) -> None:
        pos, tok = self.pos_rows, self.tok_rows

        def fwd_hidden():
            return self._stack_rows(self.x_rows, pos)

        def fwd_tokens():
            h = F.embedding(tok, self.embed_w)
            return self._head_rows(self._stack_rows(h, pos))

        for out_tok, fn in ((False, fwd_hidden), (True, fwd_tokens)):
            if out_tok and self.lm_w is None:
                continue
            dst = self.out_tok_rows if out_tok else self.out_hid_rows
            with torch.no_grad():
                for _ in range(3):
                    dst.copy_(fn())
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle()):
                    dst.copy_(fn())
            self._row_graphs[out_tok] = (g, dst)
        logger.info("[MONOLITHIC] captured row graphs for %d rows", self.rows)

    def prefill_row(self, row: int, ids: torch.Tensor) -> torch.Tensor:
        """Prompt of one session into its own KV row; returns the first token."""
        ids = ids.to(device=self.device, dtype=torch.long)
        t = ids.shape[1]
        if t > 1:
            pos = torch.arange(t, device=self.device)
            causal = torch.triu(torch.ones(t, t, device=self.device, dtype=torch.bool), diagonal=1)
            mask = torch.zeros(1, 1, t, t, dtype=self.dtype, device=self.device).masked_fill(causal, float("-inf"))
            kv = [(kc[row:row + 1], vc[row:row + 1]) for kc, vc in self.kv_rows]
            with torch.no_grad():
                h = F.embedding(ids, self.embed_w)
                out = self._stack_rows(h, pos, mask, kv=kv)
                # prefill runs eagerly (outside the graph), so it argmaxes: drawing
                # from a generator registered with a captured graph is illegal there
                tok = self._head_argmax(out) if self.lm_w is not None else out[:, -1:]
            self.pos_now[row] = t  # a prompt starts the session on this row
            return tok
        # a single-token prompt continues that row
        return self.step_rows(ids, only_row=row)

    def step_rows(self, tokens: torch.Tensor, active: Optional[torch.Tensor] = None,
                  only_row: Optional[int] = None, out_tokens: bool = True) -> torch.Tensor:
        """One token per active row in a single replay (or just `only_row`)."""
        tokens = tokens.to(device=self.device, dtype=torch.long).reshape(self.rows, 1)
        if active is None:
            active = torch.ones(self.rows, dtype=torch.bool, device=self.device)
        else:
            active = active.to(device=self.device, dtype=torch.bool)
        if only_row is not None:
            active = torch.zeros(self.rows, dtype=torch.bool, device=self.device)
            active[only_row] = True
        # always the configured width: identical math for one client and for many
        out_tok = bool(out_tokens and self.lm_w is not None)
        g, dst = self._row_graphs[out_tok]
        if out_tok:
            self.tok_rows.copy_(tokens)
        self.pos_rows.copy_(self.pos_now)
        g.replay()
        step = active.to(torch.long)
        self.pos_now += step
        if self._samp_rows is not None:
            # a row's random stream advances only when that row decodes, which is what
            # makes a seeded run reproduce itself regardless of the other sessions
            self._samp_rows.counter += step
        return dst.clone()

    # -------------------------------------------------------------------- api
    def begin_session(self) -> None:
        self._pos = 0
        self._hf_cache = None
        # Graph capture inside a live session corrupts work already queued on the
        # stream (observed as "device-side assert triggered" on the next session),
        # so every variant we may need is captured at startup instead.
        self._session_started = True

    def end_session(self) -> None:
        self._pos = 0

    def prefill(self, hidden: torch.Tensor) -> torch.Tensor:
        b, t, _ = hidden.shape
        start = self._pos
        if start + t > self.max_len:
            raise RuntimeError(f"monolithic: need {start + t} tokens, max_len={self.max_len}")
        pos = torch.arange(start, start + t, device=self.device).unsqueeze(0).expand(b, -1).contiguous()
        causal = torch.triu(torch.ones(t, t, device=self.device, dtype=torch.bool), diagonal=1)
        mask = torch.zeros(b, 1, t, t, dtype=self.dtype, device=self.device).masked_fill(causal, float("-inf"))
        out = self._stack(hidden, pos, mask)
        self._pos = start + t
        return out

    def _graph(self) -> Tuple[torch.cuda.CUDAGraph, torch.Tensor]:
        """The hidden-states decode graph: one token, one session, fixed buffers.

        The batch dimension is 1 by construction. Sessions that arrive together are
        served by the row engine (one KV row each, one replay), not by widening this
        graph: a different width changes the GEMM tiling and can flip a token at an
        fp16 near-tie, and every extra copy of the weights costs VRAM.
        """
        cached = self._graphs.get(1)
        if cached is not None:
            return cached
        x = torch.zeros(1, 1, self.hidden, dtype=self.dtype, device=self.device)
        out = torch.zeros(1, 1, self.hidden, dtype=self.dtype, device=self.device)
        pos = self.pos_in.reshape(1, 1)
        with torch.no_grad():
            for _ in range(3):
                out.copy_(self._stack(x, pos))
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=torch.cuda.graph_pool_handle()):
                out.copy_(self._stack(x, pos))
        self._x = x
        self._graphs[1] = (graph, out)
        logger.info("[MONOLITHIC] captured decode graph")
        return self._graphs[1]

    def _prefill_graph(self, ids: torch.Tensor) -> torch.Tensor:
        """Prompt of a fixed length: one graph replay instead of an eager forward."""
        t = ids.shape[1]
        cached = self._prefill_graphs.get(t)
        if cached is None:
            bufs = torch.zeros(1, t, dtype=torch.long, device=self.device)
            pos = torch.arange(t, device=self.device).unsqueeze(0)
            causal = torch.triu(torch.ones(t, t, device=self.device, dtype=torch.bool), diagonal=1)
            mask = torch.zeros(1, 1, t, t, dtype=self.dtype, device=self.device).masked_fill(causal, float("-inf"))
            out = torch.zeros(1, 1, dtype=torch.long, device=self.device)

            def fwd():
                h = F.embedding(bufs, self.embed_w)
                o = self._stack(h, pos, mask)
                return self._head_argmax(o)  # warm-up is eager, so no sampling here

            with torch.no_grad():
                for _ in range(2):
                    out.copy_(fwd())
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle()):
                    out.copy_(fwd())
            self._prefill_graphs[t] = (g, bufs, out)
            logger.info("[MONOLITHIC] captured prefill graph for prompt_len=%d", t)
            cached = self._prefill_graphs[t]
        g, bufs, out = cached
        bufs.copy_(ids)
        g.replay()
        return out.clone()

    def decode(self, hidden: torch.Tensor) -> torch.Tensor:
        """One token of one session; the graph buffers are batch-1 by construction."""
        self.pos_in.fill_(self._pos)
        graph, out = self._graph()
        self._x.copy_(hidden)
        graph.replay()
        self._pos += 1
        return out.clone()

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden.to(device=self.device, dtype=self.dtype)
        if hidden.shape[1] > 1:
            return self.prefill(hidden)
        return self.decode(hidden)


    # ------------------------------------------------------------- head mode
    def enable_head(self, model_name: str, want_embed: bool, want_head: bool) -> None:
        """Load the parts of the head/tail the worker owns.

        want_embed: this span starts at layer 0 -> it must embed token ids.
        want_head:  this span ends at the last layer -> it must apply norm+lm_head.
        """
        from transformers import AutoModelForCausalLM

        self.embed_w = None
        self.lm_w = None
        self.norm_w = None
        m = AutoModelForCausalLM.from_pretrained(model_name, dtype=self.dtype)
        with torch.no_grad():
            in_w = m.get_input_embeddings().weight.detach() if want_embed else None
            out_w = m.get_output_embeddings().weight.detach() if want_head else None
            # With tie_word_embeddings (Qwen3, Llama, ...) both names are the same
            # tensor, so copying the device copy twice spent 0.62 GiB on a 1.7B span
            # and ~2.5 GB on a 60B-class one. Same values, one buffer.
            tied = in_w is not None and out_w is not None and in_w.data_ptr() == out_w.data_ptr()
            if in_w is not None:
                self.embed_w = in_w.to(self.device, self.dtype).contiguous()
            if out_w is not None:
                self.lm_w = self.embed_w if tied else out_w.to(self.device, self.dtype).contiguous()
            if want_head:
                self.norm_w = m.model.norm.weight.detach().to(self.device, self.dtype).contiguous()
        del m, in_w, out_w
        torch.cuda.empty_cache()
        self.tok_in = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.out_tok = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.out_hid = torch.zeros(1, 1, self.hidden, dtype=self.dtype, device=self.device)
        self._graphs = {}
        self._precapture()
        if not self.is_cpu and want_head and want_embed and os.environ.get("BLOOMBEE_PREFILL_GRAPH", "0") == "1":
            # pre-capture the prompt path so the first request does not pay for it
            try:
                _pl = int(os.environ.get("BLOOMBEE_PREFILL_CHUNK", "32"))
                if _pl > 1:
                    self._prefill_graph(torch.zeros(1, _pl, dtype=torch.long, device=self.device))
                    self._pos = 0
            except Exception as _exc:
                logger.warning("[MONOLITHIC] prefill pre-capture skipped (%s)", type(_exc).__name__)
        logger.info(
            "[MONOLITHIC] head split: embed=%s lm_head=%s (span %d:%d)",
            want_embed, want_head, self.start_layer, self.end_layer,
        )

    def _precapture(self) -> None:
        """Capture every graph variant this span can serve.

        Must run before the first session: capturing inside a live session corrupts
        work already queued on the stream, so `_capture` refuses to do it later.
        """
        if self.is_cpu:
            return
        self._sampling_single()  # must exist before the graphs are captured
        combos = [(False, False)]
        if self.embed_w is not None:
            combos.append((True, False))
        if self.lm_w is not None and self.embed_w is not None:
            combos.append((True, True))  # only a span that owns the head can emit tokens
        if self.lm_w is not None and self._samp_single is not None:
            # a tail span owns the head but no embedding; sampled decoding there needs
            # a captured hidden->token graph (see apply_head)
            combos.append((False, True))
        for _in_tok, _out_tok in combos:
            try:
                self._capture(_in_tok, _out_tok)
            except Exception as _exc:
                logger.warning(
                    "[MONOLITHIC] pre-capture of %s skipped (%s)",
                    (_in_tok, _out_tok), type(_exc).__name__,
                )

    def clone(self) -> "MonolithicSpanExecutor":
        """A second executor with its own KV cache and graphs, sharing the packed weights.

        One executor serves one session at a time, so a worker with several
        concurrent clients needs one replica per session: a single shared executor
        let two sessions overwrite each other's KV entries and positions, and the
        decoded tokens interleaved into garbage. Weights, rope tables and the head
        stay shared (read-only); only the per-session state is copied.
        """
        import copy as _copy

        other = _copy.copy(self)
        other._allocate(self.n_layers)
        other._graphs = {}
        other._prefill_graphs = {}
        other._x = None
        other._capture_failed = set()
        other._hf_cache = None
        other._samp_single = None
        other._samp_rows = None
        other._session_started = False
        other._pos = 0
        if self.tok_in is not None:
            other.tok_in = torch.zeros_like(self.tok_in)
            other.out_tok = torch.zeros_like(self.out_tok)
            other.out_hid = torch.zeros_like(self.out_hid)
        # also captures the hidden->hidden graph of a span without embed/head
        other._precapture()
        return other

    def _sampling_single(self) -> Optional["_Sampling"]:
        """State for the batch-1 head (`_head`), created before the graphs are captured."""
        cfg = self._samp_cfg
        if not cfg["enabled"] or self.lm_w is None:
            return None
        if self._samp_single is None:
            self._samp_single = _Sampling(1, self.device, self.dtype, cfg["temperature"],
                                          cfg["top_p"], cfg["seed"], cfg["kcap"])
        return self._samp_single

    def _sampling_rows(self, rows: int) -> Optional["_Sampling"]:
        """State for the row head (`_head_rows`); width 1 is a row width too."""
        cfg = self._samp_cfg
        if not cfg["enabled"] or self.lm_w is None:
            return None
        if self._samp_rows is None:
            self._samp_rows = _Sampling(int(rows), self.device, self.dtype, cfg["temperature"],
                                        cfg["top_p"], cfg["seed"], cfg["kcap"])
        return self._samp_rows

    def _sample_last(self, out: torch.Tensor, samp: "_Sampling") -> torch.Tensor:
        """Temperature + top-p sampling for every row, inside the captured graph.

        The temperature is folded into the head's input, so the big GEMM produces
        already-scaled logits: dividing 150k logits per row afterwards would cost an
        extra kernel over 300 KiB for no reason. Top-p is applied over the best
        `kcap` candidates and the nucleus is renormalized there, then one uniform per
        row (gathered at that row's own counter) picks a token by inverting the CDF.

        Measured against a plain argmax on the same shapes: +0.115 / +0.110 / +0.177
        ms per step at 1 / 4 / 8 rows, i.e. 2-3% of a 28-layer step. The greedy path is
        untouched, so a deployment that does not need sampling pays nothing.
        """
        rows = out.shape[0]
        hn = self._rms(out, self.norm_w).reshape(rows, -1)
        logits = (hn / samp.temperature[:rows, None]) @ self.lm_w.t()
        probs = torch.softmax(logits, dim=-1)
        topv, topi = torch.topk(probs, min(samp.kcap, probs.shape[-1]), dim=-1)
        cum = topv.cumsum(-1, dtype=torch.float32)
        # keep the tokens up to and including the one that crosses top_p
        keep = (cum - topv.float()) < samp.top_p[:rows, None]
        zero = torch.zeros((), dtype=torch.float32, device=topv.device)
        topv = torch.where(keep, topv.float(), zero)
        topv = topv / topv.sum(-1, keepdim=True)
        # one uniform per row from the shared table, at the row's own position
        at = torch.index_select(samp.uniform, 0, samp.counter[:rows] % samp.uniform.shape[0])
        samp.draw.copy_(at.view(rows, 1))
        cdf = topv.cumsum(-1)
        idx = (cdf < samp.draw).sum(-1, keepdim=True).clamp_(max=topv.shape[-1] - 1)
        samp.tokens.copy_(topi.gather(-1, idx))
        return samp.tokens

    def _head_argmax(self, out: torch.Tensor) -> torch.Tensor:
        hn = self._rms(out[:, -1:], self.norm_w)
        logits = hn.reshape(1, -1) @ self.lm_w.t()
        return logits.argmax(-1, keepdim=True)

    def _head_rows_argmax(self, out: torch.Tensor) -> torch.Tensor:
        hn = self._rms(out, self.norm_w)
        logits = hn.reshape(hn.shape[0], -1) @ self.lm_w.t()
        return logits.argmax(-1, keepdim=True)

    def _head(self, out: torch.Tensor) -> torch.Tensor:
        """The head used *inside captured graphs*: samples when sampling is enabled."""
        if self._samp_single is not None:
            return self._sample_last(out[:, -1:], self._samp_single)
        return self._head_argmax(out)

    def _head_rows(self, out: torch.Tensor) -> torch.Tensor:
        """lm_head for every row of the row cache: [R, 1, H] -> [R, 1] tokens."""
        if self._samp_rows is not None:
            return self._sample_last(out, self._samp_rows)
        return self._head_rows_argmax(out)

    def set_sampling(self, temperature: float, top_p: float, seed: Optional[int] = None,
                     row: Optional[int] = None) -> None:
        """Change temperature / top-p / seed of one row without re-capturing.

        The graph reads these from device buffers, so a request can pick its own
        parameters; `seed` restarts that row's stream, which is what makes a run
        reproducible when the caller asks for it.
        """
        samp = self._samp_rows or self._samp_single
        if samp is None:
            raise RuntimeError(
                "sampling is not enabled on this worker (start it with BLOOMBEE_SAMPLING=1)"
            )
        r = 0 if row is None else int(row)
        samp.temperature[r] = max(_T_MIN, float(temperature))
        samp.top_p[r] = float(top_p)
        if seed is not None:
            samp.counter[r] = samp.seed_of(seed)

    def _capture(self, in_tok: bool, out_tok: bool):
        key = (in_tok, out_tok)
        cached = self._graphs.get(key)
        if cached is not None:
            return cached
        if self._session_started:
            raise RuntimeError(f"graph {key} was not pre-captured; serving eagerly")
        xin = self.tok_in if in_tok else self.x_in
        pos = self.pos_in.reshape(1, 1)

        def fwd():
            h = F.embedding(xin, self.embed_w) if in_tok else xin
            out = self._stack(h, pos, None)
            return self._head(out) if out_tok else out

        dst = self.out_tok if out_tok else self.out_hid
        with torch.no_grad():
            for _ in range(3):
                dst.copy_(fwd())
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle()):
                dst.copy_(fwd())
        self._graphs[key] = c = (g, dst)
        logger.info("[MONOLITHIC] captured graph tok_in=%s tok_out=%s", in_tok, out_tok)
        return c

    def _run_eager(self, in_tok: bool, out_tok: bool, value: torch.Tensor) -> torch.Tensor:
        # `out_tok` on the eager path always argmaxes: a generator registered with a
        # captured graph cannot be drawn from outside a replay, and a fallback that
        # changes the sampling stream would be worse than one that is merely greedy.

        # pos_in is only filled on the graph path; the eager path (and the whole CPU
        # path) used to run every step at position 0, which scrambled the rope and
        # made decoding look right for the first token only.
        pos = torch.full((1, 1), self._pos, dtype=torch.long, device=self.device)
        h = F.embedding(value, self.embed_w) if in_tok else value
        out = self._stack(h, pos, None)
        out = self._head_argmax(out) if out_tok else out
        self._pos += 1
        return out

    def _run_one(self, in_tok: bool, out_tok: bool, value: torch.Tensor) -> torch.Tensor:
        if self.is_cpu:
            return self._run_eager(in_tok, out_tok, value)
        try:
            g, dst = self._capture(in_tok, out_tok)
        except Exception as exc:  # graph capture can fail mid-session; stay functional
            key = (in_tok, out_tok)
            if key not in self._capture_failed:
                self._capture_failed.add(key)
                logger.warning("[MONOLITHIC] capture failed for %s (%s); serving this variant eagerly",
                               key, type(exc).__name__)
            return self._run_eager(in_tok, out_tok, value)
        self.pos_in.fill_(self._pos)
        (self.tok_in.copy_(value) if in_tok else self.x_in.copy_(value))
        g.replay()
        self._pos += 1
        return dst.clone()

    def step_tokens(self, ids: torch.Tensor, apply_head: Optional[bool] = None) -> torch.Tensor:
        """ids [1,T] int64 -> token ids [1,k] (head) or hidden states [1,T,H].

        apply_head=False forces hidden states even when this span owns the lm_head
        (an edge node that applies the head only after the last stage answered).
        """
        ids = ids.to(device=self.device, dtype=torch.long)
        t = ids.shape[1]
        out_tok = (self.lm_w is not None) if apply_head is None else bool(apply_head)
        if out_tok and self.lm_w is None:
            raise RuntimeError("cannot apply the lm_head: this span does not own one")
        if t > 1:  # prefill
            if not self.is_cpu and self._pos == 0 and out_tok and os.environ.get("BLOOMBEE_PREFILL_GRAPH", "0") == "1":
                try:
                    res = self._prefill_graph(ids)
                    self._pos = t
                    return res
                except Exception as exc:
                    key = ("prefill", t)
                    if key not in self._capture_failed:
                        self._capture_failed.add(key)
                        logger.warning("[MONOLITHIC] prefill capture failed (%s); eager prefill", type(exc).__name__)
            pos = torch.arange(self._pos, self._pos + t, device=self.device).unsqueeze(0)
            with torch.no_grad():
                h = F.embedding(ids, self.embed_w)
                causal = torch.triu(torch.ones(t, t, device=self.device, dtype=torch.bool), diagonal=1)
                mask = torch.zeros(1, 1, t, t, dtype=self.dtype, device=self.device).masked_fill(causal, float("-inf"))
                out = self._stack(h, pos, mask)
                out = self._head_argmax(out) if out_tok else out
            self._pos += t
            return out
        chunk = max(1, int(os.environ.get("BLOOMBEE_TOKEN_CHUNK", "8"))) if out_tok else 1
        if chunk == 1:
            return self._run_one(True, out_tok, ids[:, -1:])
        outs, cur = [], ids[:, -1:]
        for _ in range(chunk):
            tok = self._run_one(True, True, cur)
            outs.append(tok)
            cur = tok
            if self._pos >= self.max_len:
                break
        return torch.cat(outs, dim=1)

    def step_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden states in -> hidden states out, no head (middle and edge spans)."""
        hidden = hidden.to(device=self.device, dtype=self.dtype)
        if hidden.shape[1] > 1:  # prompt rows
            return self.prefill(hidden)
        return self._run_one(False, False, hidden)

    def apply_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden states in -> token ids out (norm + lm_head on the last row)."""
        hidden = hidden.to(device=self.device, dtype=self.dtype)
        if self.lm_w is None:
            return hidden
        cached = self._graphs.get((False, True))
        if cached is not None and hidden.shape[:2] == (1, 1):
            # a captured hidden->token graph advances the sampling generators; the
            # eager path below could not (eager use of a registered generator is not
            # allowed), so sampling needs this graph
            graph, dst = cached
            self.x_in.copy_(hidden)
            graph.replay()
            if self._samp_single is not None:
                self._samp_single.counter[0] += 1
            return dst.clone()
        return self._head_argmax(hidden[:, -1:])

    def decode(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden states in -> hidden states out (the head is used in token mode only)."""
        b = hidden.shape[0]
        if b == 1:
            return self._run_one(False, False, hidden)
        # fallback for batch > 1: eager
        pos = torch.full((b, 1), self._pos, dtype=torch.long, device=self.device)
        self.pos_in.fill_(self._pos)
        with torch.no_grad():
            out = self._stack(hidden, pos, None)
            out = self._head_argmax(out) if self.lm_w is not None else out
        self._pos += 1
        return out

# --------------------------------------------------------------------------- service
class MonolithicService:
    """Owns the executor in the CUDA-capable process; handlers talk to it over queues.

    hivemind forks connection handlers, and CUDA cannot be initialized in a forked
    child, so the executor must live in the parent process. The handler submits
    (hidden states -> hidden states) through two mp.Queues.
    """

    def __init__(self, executor: "MonolithicSpanExecutor") -> None:
        import multiprocessing as mp
        import threading

        self.executor = executor
        self._req = mp.Queue()
        self._resp = mp.Queue()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="monolithic-span")
        self._thread.start()

    def _loop(self) -> None:
        while True:
            try:
                cmd, payload = self._req.get()
            except (EOFError, OSError):
                return
            try:
                if cmd == "begin":
                    self._token_mode = bool(payload)
                    self.executor.begin_session()
                    self._resp.put(None)
                elif cmd == "end":
                    self.executor.end_session()
                elif cmd == "tokens":
                    import time as _t
                    _t0 = _t.perf_counter()
                    with torch.no_grad():
                        _out = self.executor.step_tokens(payload[0], payload[1]).detach().to("cpu")
                    self._n = getattr(self, "_n", 0) + 1
                    self._acc = getattr(self, "_acc", 0.0) + (_t.perf_counter() - _t0)
                    if self._n % 32 == 0:
                        logger.info("[MONOLITHIC] token step %.2f ms step over last %d", 1000 * self._acc / 32, self._n)
                        self._acc = 0.0
                    self._resp.put(_out)
                elif cmd == "hidden":
                    import time as _t
                    _t0 = _t.perf_counter()
                    with torch.no_grad():
                        _out = self.executor.step_hidden(payload).detach().to("cpu")
                    self._n = getattr(self, "_n", 0) + 1
                    self._acc = getattr(self, "_acc", 0.0) + (_t.perf_counter() - _t0)
                    if self._n % 32 == 0:
                        logger.info("[MONOLITHIC] hidden step %.2f ms over last %d", 1000 * self._acc / 32, self._n)
                        self._acc = 0.0
                    self._resp.put(_out)
                elif cmd == "head":
                    with torch.no_grad():
                        _out = self.executor.apply_head(payload).detach().to("cpu")
                    self._resp.put(_out)
                elif cmd == "step":
                    import time as _t
                    _t0 = _t.perf_counter()
                    with torch.no_grad():
                        # CUDA tensors cannot cross a fork()ed queue: hand back a CPU copy
                        _out = self.executor(payload).detach().to("cpu")
                    self._n = getattr(self, "_n", 0) + 1
                    self._acc = getattr(self, "_acc", 0.0) + (_t.perf_counter() - _t0)
                    if self._n % 32 == 0:
                        logger.info("[MONOLITHIC] executor %.2f ms/step over last %d steps", 1000 * self._acc / 32, self._n)
                        self._acc = 0.0
                    self._resp.put(_out)
                elif cmd == "prefill_row":
                    import time as _t
                    _t0 = _t.perf_counter()
                    with torch.no_grad():
                        _out = self.executor.prefill_row(payload[0], payload[1]).detach().to("cpu")
                    self._n = getattr(self, "_n", 0) + 1
                    self._acc = getattr(self, "_acc", 0.0) + (_t.perf_counter() - _t0)
                    self._resp.put(_out)
                elif cmd == "rows":
                    import time as _t
                    _t0 = _t.perf_counter()
                    with torch.no_grad():
                        _out = self.executor.step_rows(payload[0], payload[1]).detach().to("cpu")
                    self._n = getattr(self, "_n", 0) + 1
                    self._acc = getattr(self, "_acc", 0.0) + (_t.perf_counter() - _t0)
                    if self._n % 32 == 0:
                        logger.info("[MONOLITHIC] row step %.2f ms over last %d", 1000 * self._acc / 32, self._n)
                        self._acc = 0.0
                    self._resp.put(_out)
                elif cmd == "sample":
                    # (temperature, top_p, seed, row); the head reads these buffers
                    # on the next replay, so no graph is re-captured
                    self.executor.set_sampling(payload[0], payload[1], payload[2], payload[3])
                    self._resp.put(None)
            except Exception as exc:  # propagate to the handler
                self._resp.put(exc)

    # handler-side API (safe from a forked process)
    def begin(self, token_mode: bool = False) -> None:
        self._req.put(("begin", token_mode))
        self._resp.get()

    def end(self) -> None:
        self._req.put(("end", None))

    def begin_session(self) -> None:
        self._req.put(("begin", True))
        self._resp.get()

    def step_hidden(self, hidden_cpu: torch.Tensor) -> torch.Tensor:
        self._req.put(("hidden", hidden_cpu))
        out = self._resp.get()
        if isinstance(out, BaseException):
            raise out
        return out

    def apply_head(self, hidden_cpu: torch.Tensor) -> torch.Tensor:
        self._req.put(("head", hidden_cpu))
        out = self._resp.get()
        if isinstance(out, BaseException):
            raise out
        return out

    def step_tokens(self, ids_cpu: torch.Tensor, apply_head: Optional[bool] = None) -> torch.Tensor:
        self._req.put(("tokens", (ids_cpu, apply_head)))
        out = self._resp.get()
        if isinstance(out, BaseException):
            raise out
        return out

    def step(self, hidden_cpu: torch.Tensor) -> torch.Tensor:
        self._req.put(("step", hidden_cpu))
        out = self._resp.get()
        if isinstance(out, BaseException):
            raise out
        return out

    def prefill_row(self, row: int, ids_cpu: torch.Tensor) -> torch.Tensor:
        self._req.put(("prefill_row", (row, ids_cpu)))
        out = self._resp.get()
        if isinstance(out, BaseException):
            raise out
        return out

    def set_sampling(self, temperature: float, top_p: float, seed=None, row=None) -> None:
        self._req.put(("sample", (temperature, top_p, seed, row)))
        out = self._resp.get()
        if isinstance(out, BaseException):
            raise out

    def step_rows(self, tokens_cpu: torch.Tensor, active_cpu: torch.Tensor) -> torch.Tensor:
        self._req.put(("rows", (tokens_cpu, active_cpu)))
        out = self._resp.get()
        if isinstance(out, BaseException):
            raise out
        return out


def build_services(module_backends, max_len: int, replicas: int = 1) -> List[MonolithicService]:
    """Build one service (with its own executor) per concurrent session."""
    indices = sorted(int(str(uid).split(".")[-1]) for uid in module_backends)
    if indices != list(range(indices[0], indices[0] + len(indices))):
        raise RuntimeError(f"blocks are not contiguous: {indices[:3]}...{indices[-3:]}")

    def _takes_cache(mod) -> bool:
        """Does this module's forward honour past_key_values/use_cache?

        A wrapper can expose `self_attn` by proxy and still drop the cache kwargs,
        which silently turns the CPU path into a cache-less decode: every step
        then attends to the new token only.
        """
        import inspect

        try:
            params = inspect.signature(mod.forward).parameters
        except (TypeError, ValueError):
            return False
        if "past_key_values" not in params or "use_cache" not in params:
            return False
        # A wrapper may accept past_key_values (often through **kwargs) and drop
        # it on the floor. Only trust the real transformers layer.
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return False
        return type(mod).__module__.startswith("transformers.") or hasattr(mod, "layer_idx")

    def _unwrap(mod):
        fallback = None
        for _ in range(4):
            if hasattr(mod, "self_attn"):
                if _takes_cache(mod):
                    return mod
                fallback = fallback or mod
            nxt = getattr(mod, "_module", None) or getattr(mod, "wrapped_module", None) or getattr(mod, "module", None)
            if nxt is None:
                break
            mod = nxt
        return mod if _takes_cache(mod) else (fallback or mod)

    ordered = [module_backends[uid] for uid in sorted(module_backends, key=lambda u: int(str(u).split(".")[-1]))]
    blocks = [_unwrap(b.module) for b in ordered]
    if not all(hasattr(b, "self_attn") for b in blocks):
        raise RuntimeError("unsupported block wrapper for the monolithic executor")
    device = next(blocks[0].parameters()).device
    executor = MonolithicSpanExecutor(
        blocks,
        ordered[0].config,
        dtype=ordered[0].dtype,
        max_len=max_len,
        device=str(device),
        start_layer=indices[0],
    )
    model_name = getattr(ordered[0].config, "_name_or_path", None)
    want_embed = indices[0] == 0
    want_head = indices[-1] == int(getattr(ordered[0].config, "num_hidden_layers", -1)) - 1
    if os.environ.get("BLOOMBEE_HEAD_ON_EDGE", "0") == "1":
        # Edge-node layout: the worker holding the embed also holds norm+lm_head,
        # so the middle stages never stream the huge head matrix in fp32.
        want_head = want_embed
    if model_name and (want_embed or want_head):
        try:
            executor.enable_head(model_name, want_embed=want_embed, want_head=want_head)
        except Exception as exc:
            logger.warning("[MONOLITHIC] head split unavailable (%s: %s)", type(exc).__name__, exc)
    elif not executor.is_cpu:
        # A middle span has no embed/head to load, but it still serves hidden
        # states: capture its graph now, while capture is still allowed.
        executor._precapture()

    def _decorate(svc: "MonolithicService") -> "MonolithicService":
        # the chain asks a service whether its span embeds / owns the lm_head
        svc.want_embed = bool(want_embed and executor.embed_w is not None)
        svc.want_head = bool(want_head and executor.lm_w is not None)
        return svc

    services = [_decorate(MonolithicService(executor))]
    # Each replica carries a full static K/V cache, so cap the total by a budget
    # (default 1 GiB): the rest of the sessions then stay on the standard path.
    # BLOOMBEE_MONO_SESSIONS raises the replica count explicitly.
    itemsize = torch.empty(0, dtype=executor.dtype).element_size()
    kv_mb = 2 * len(blocks) * executor.n_kv * executor.head_dim * max_len * itemsize / (1 << 20)
    budget_mb = int(os.environ.get("BLOOMBEE_MONO_KV_BUDGET_MB", "1024"))
    by_mem = max(1, int(budget_mb // max(kv_mb, 1e-6)))
    if int(replicas) > by_mem:
        logger.info("[MONOLITHIC] replica count limited to %d by the KV budget (%.0f MiB each)", by_mem, kv_mb)
        replicas = by_mem
    for _ in range(max(0, int(replicas) - 1)):
        services.append(_decorate(MonolithicService(executor.clone())))
    if len(services) > 1:
        logger.info("[MONOLITHIC] %d executor replicas (weights shared, KV per session)", len(services))
    return services

class MonolithicPool:
    """Hands one executor replica to each active session, across forked handlers.

    A handler can run several rpc_inference sessions at once, so binding one
    executor to one handler is not enough: a second session on the same handler
    would either fall back to the slow path or share the KV cache. The pool is
    process-shared (handlers are forked): `acquire` marks a slot busy under an
    mp.Lock, `release` frees it. Sessions that find no free replica keep the
    standard path, exactly like the other guards.
    """

    def __init__(self, services: Sequence["MonolithicService"], in_process: bool = False) -> None:
        import multiprocessing as mp

        self.services = list(services)
        self.in_process = in_process  # CPU worker: handlers drive the executor directly
        self._lock = mp.Lock()
        self._busy = mp.Array("b", len(self.services), lock=False)

    def __len__(self) -> int:
        return len(self.services)

    def acquire(self, timeout=None):
        """Return a free slot index, or None when every replica is busy.

        With a timeout, wait for a replica instead of failing immediately: a chain
        connection uses this to queue for admission rather than being dropped.
        """
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            with self._lock:
                for i in range(len(self.services)):
                    if not self._busy[i]:
                        self._busy[i] = 1
                        return i
            if deadline is None or time.monotonic() >= deadline:
                return None
            time.sleep(0.005)

    def release(self, slot: int) -> None:
        with self._lock:
            self._busy[slot] = 0

    def service(self, slot: int) -> "MonolithicService":
        return self.services[slot]

    def executor(self, slot: int) -> MonolithicSpanExecutor:
        return self.services[slot].executor


def build_pool(module_backends, max_len: int, replicas: int = 2) -> MonolithicPool:
    """Build the replica pool (services + per-session KV) for this worker."""
    import torch as _torch

    services = build_services(module_backends, max_len, replicas=replicas)
    return MonolithicPool(services, in_process=not _torch.cuda.is_available())

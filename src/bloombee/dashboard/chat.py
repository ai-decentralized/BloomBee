"""Token-by-token generation through the swarm, with timing statistics.

Generation follows the chat.petals.dev pattern: open one inference session sized
for the whole request and call ``model.generate(max_new_tokens=1)`` inside it,
so each token is measured and streamed as soon as it arrives. Greedy decoding
keeps BloomBee's fast path (``_fast_generate_greedy``); sampling uses the
regular transformers path.
"""

from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional

import torch

from bloombee.utils.hivemind_compat import get_logger

logger = get_logger(__name__)


@dataclass
class GenerationRequest:
    dht_prefix: str
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 0.9
    use_chat_template: bool = True
    system_prompt: Optional[str] = None


@dataclass
class _LoadedModel:
    name_or_path: str
    model: Any
    tokenizer: Any
    lock: threading.Lock = field(default_factory=threading.Lock)


class ChatEngine:
    """Loads one distributed client per model (lazily) and serves generation requests."""

    def __init__(
        self,
        initial_peers: List[str],
        *,
        model_paths: Optional[Dict[str, str]] = None,
        resolve_name: Optional[Callable[[str], Optional[str]]] = None,
        torch_dtype: str = "float32",
        device: str = "cpu",
        history_size: int = 200,
    ):
        self.initial_peers = list(initial_peers)
        self.model_paths = dict(model_paths or {})
        self.resolve_name = resolve_name
        self.torch_dtype = getattr(torch, torch_dtype)
        self.device = device
        self._models: Dict[str, _LoadedModel] = {}
        self._load_lock = threading.Lock()
        self.history: Deque[Dict[str, Any]] = collections.deque(maxlen=history_size)
        self.totals = {"requests": 0, "failed": 0, "prompt_tokens": 0, "generated_tokens": 0, "busy_seconds": 0.0}
        self._stats_lock = threading.Lock()

    # ------------------------------------------------------------------ model loading

    def _name_or_path(self, dht_prefix: str) -> str:
        if dht_prefix in self.model_paths:
            return self.model_paths[dht_prefix]
        if self.resolve_name is not None:
            name = self.resolve_name(dht_prefix)
            if name:
                return name
        raise ValueError(
            f"Don't know where to load the client for {dht_prefix!r}: "
            f"pass --model_path {dht_prefix}=<HF repo or local dir> to the dashboard"
        )

    def _get_model(self, dht_prefix: str) -> _LoadedModel:
        with self._load_lock:
            loaded = self._models.get(dht_prefix)
            if loaded is not None:
                return loaded
            from transformers import AutoTokenizer

            from bloombee import AutoDistributedModelForCausalLM

            name_or_path = self._name_or_path(dht_prefix)
            logger.info(f"Loading client for {dht_prefix} from {name_or_path}")
            model = AutoDistributedModelForCausalLM.from_pretrained(
                name_or_path,
                initial_peers=self.initial_peers,
                dht_prefix=dht_prefix,
                torch_dtype=self.torch_dtype,
            )
            model.eval()
            if self.device != "cpu":
                model = model.to(self.device)
            tokenizer = AutoTokenizer.from_pretrained(name_or_path)
            loaded = self._models[dht_prefix] = _LoadedModel(name_or_path, model, tokenizer)
            return loaded

    def loaded_models(self) -> List[str]:
        return sorted(self._models)

    # ------------------------------------------------------------------ generation

    def _build_prompt(self, tokenizer, request: GenerationRequest) -> str:
        if not request.use_chat_template or not getattr(tokenizer, "chat_template", None):
            return request.prompt
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        try:
            return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            return tokenizer.apply_chat_template(messages, **kwargs)

    def generate(self, request: GenerationRequest) -> Iterator[Dict[str, Any]]:
        """Yields events: ``status``, ``token`` (one per new token), then ``done`` or ``error``."""
        started = time.perf_counter()
        stats: Dict[str, Any] = {
            "dht_prefix": request.dht_prefix,
            "started_at": time.time(),
            "prompt_tokens": 0,
            "generated_tokens": 0,
            "max_new_tokens": request.max_new_tokens,
            "temperature": request.temperature,
        }
        try:
            yield {"type": "status", "message": "Загружаю клиент модели…"}
            loaded = self._get_model(request.dht_prefix)
            model, tokenizer = loaded.model, loaded.tokenizer
            stats["model"] = loaded.name_or_path

            prompt_text = self._build_prompt(tokenizer, request)
            input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
            if self.device != "cpu":
                input_ids = input_ids.to(self.device)
            stats["prompt_tokens"] = int(input_ids.shape[1])

            gen_kwargs: Dict[str, Any] = {"max_new_tokens": 1}
            if request.temperature and request.temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=float(request.temperature), top_p=float(request.top_p))
            else:
                gen_kwargs["do_sample"] = False

            eos_ids = _eos_ids(tokenizer, model)
            max_length = stats["prompt_tokens"] + request.max_new_tokens

            if not loaded.lock.acquire(timeout=0.1):
                yield {"type": "status", "message": "Модель занята другим запросом, жду очереди…"}
                loaded.lock.acquire()
            try:
                yield {"type": "status", "message": "Открываю сессию инференса…"}
                session_started = time.perf_counter()
                with torch.inference_mode(), model.inference_session(max_length=max_length) as session:

                    generated: List[int] = []
                    text_so_far = ""
                    token_times: List[float] = []
                    step_inputs = input_ids
                    first_token_at = None
                    for _ in range(request.max_new_tokens):
                        step_started = time.perf_counter()
                        outputs = model.generate(step_inputs, session=session, **gen_kwargs)
                        step_time = time.perf_counter() - step_started
                        token_id = int(outputs[0, -1])
                        step_inputs = None
                        if first_token_at is None:
                            # Servers are chosen lazily, on the first step (prefill).
                            first_token_at = time.perf_counter()
                            stats["prefill_s"] = round(first_token_at - session_started, 4)
                            stats["route"] = _route(session)
                            yield {"type": "route", "route": stats["route"]}
                        else:
                            token_times.append(step_time)
                        if token_id in eos_ids:
                            break
                        generated.append(token_id)
                        new_text = tokenizer.decode(generated, skip_special_tokens=True)
                        if new_text.endswith("\ufffd"):
                            continue  # an incomplete multi-byte character: wait for the next token
                        delta, text_so_far = new_text[len(text_so_far) :], new_text
                        yield {
                            "type": "token",
                            "text": delta,
                            "index": len(generated),
                            "step_ms": round(step_time * 1000, 1),
                        }
            finally:
                loaded.lock.release()

            total = time.perf_counter() - started
            stats.update(_timing_stats(total, started, first_token_at, token_times, len(generated)))
            stats["text"] = text_so_far
            stats["ok"] = True
            self._record(stats)
            yield {"type": "done", "stats": stats}
        except Exception as exc:
            logger.warning(f"Generation failed: {exc!r}", exc_info=True)
            stats.update(
                ok=False, error=f"{type(exc).__name__}: {exc}", total_s=round(time.perf_counter() - started, 3)
            )
            self._record(stats)
            yield {"type": "error", "message": stats["error"], "stats": stats}

    def _record(self, stats: Dict[str, Any]) -> None:
        with self._stats_lock:
            entry = {k: v for k, v in stats.items() if k != "text"}
            self.history.append(entry)
            self.totals["requests"] += 1
            if not stats.get("ok"):
                self.totals["failed"] += 1
            self.totals["prompt_tokens"] += stats.get("prompt_tokens", 0)
            self.totals["generated_tokens"] += stats.get("generated_tokens", 0)
            self.totals["busy_seconds"] = round(self.totals["busy_seconds"] + stats.get("total_s", 0.0), 3)

    def stats(self) -> Dict[str, Any]:
        with self._stats_lock:
            history = list(self.history)
            totals = dict(self.totals)
        ok = [h for h in history if h.get("ok") and h.get("decode_tokens_per_s")]
        totals["avg_decode_tokens_per_s"] = (
            round(sum(h["decode_tokens_per_s"] for h in ok) / len(ok), 2) if ok else None
        )
        ttft = [h["ttft_s"] for h in history if h.get("ok") and h.get("ttft_s") is not None]
        totals["avg_ttft_s"] = round(sum(ttft) / len(ttft), 3) if ttft else None
        return {"totals": totals, "history": history[-50:], "loaded_models": self.loaded_models()}


def _eos_ids(tokenizer, model) -> set:
    ids = set()
    for source in (tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(source, int):
            ids.add(source)
        elif isinstance(source, (list, tuple)):
            ids.update(int(x) for x in source)
    return ids


def _route(session) -> List[Dict[str, Any]]:
    route = []
    for server_session in getattr(session, "_server_sessions", []):
        span = server_session.span
        peer_id = span.peer_id.to_base58()
        route.append(
            {
                "peer_id": peer_id,
                "short_id": "…" + peer_id[-6:],
                "public_name": getattr(span.server_info, "public_name", None),
                "start": span.start,
                "end": span.end,
            }
        )
    return route


def _timing_stats(total, started, first_token_at, token_times, n_generated) -> Dict[str, Any]:
    result: Dict[str, Any] = {"total_s": round(total, 3), "generated_tokens": n_generated}
    if first_token_at is not None:
        result["ttft_s"] = round(first_token_at - started, 3)
    if token_times:
        decode = sum(token_times)
        result["decode_s"] = round(decode, 3)
        result["decode_tokens_per_s"] = round(len(token_times) / decode, 2) if decode > 0 else None
        ordered = sorted(token_times)
        result["step_ms_p50"] = round(ordered[len(ordered) // 2] * 1000, 1)
        result["step_ms_p90"] = round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))] * 1000, 1)
    if n_generated and total > 0:
        result["e2e_tokens_per_s"] = round(n_generated / total, 2)
    return result

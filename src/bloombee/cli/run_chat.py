"""Interactive chat with a BloomBee chain: the worker generates, the client collects.

The decode chain keeps the autoregressive loop inside the pipeline, so the client
needs no weights and no lm_head - only the tokenizer. It sends the prompt as token
ids and receives generated token ids, which makes a chat loop cheap enough to run
from a laptop:

    # on the GPU host
    python -m bloombee.cli.run_server Qwen/Qwen3-0.6B ... --block_indices 0:28 \\
        --env BLOOMBEE_MONOLITHIC=1 BLOOMBEE_CHAIN_LISTEN=0.0.0.0:32801
    # on the client
    python -m bloombee.cli.run_chat --host 127.0.0.1 --port 32801 --model Qwen/Qwen3-0.6B

Temperature and top-p are sent per session: a worker started with
`BLOOMBEE_SAMPLING=1` samples inside its captured decode graph (2% slower than
argmax), keeps one random stream per session, and reproduces the same answer for
the same prompt and `--seed`. A worker without that flag decodes greedily and the
client says so. Multi-turn works because a prompt frame with more than one token
starts a new session, which resets that session's KV cache on the worker.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from typing import List, Optional

REPL_HELP = "/reset - forget the conversation, /exit - quit"


class Chat:
    def __init__(self, args) -> None:
        from transformers import AutoTokenizer

        from bloombee.server.decode_chain import ChainSession

        self.session = ChainSession(args.host, args.port)
        self.tok = AutoTokenizer.from_pretrained(args.model)
        self.args = args
        self.messages: List[dict] = []
        if args.system:
            self.messages.append({"role": "system", "content": args.system})
        self.stop_ids = set()
        for token in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tok.convert_tokens_to_ids(token)
            if isinstance(tid, int) and tid >= 0:
                self.stop_ids.add(tid)
        if self.tok.eos_token_id is not None:
            self.stop_ids.add(int(self.tok.eos_token_id))

    # ------------------------------------------------------------------ prompt
    def _encode(self, turn: str) -> Optional["object"]:
        """Chat template for the whole conversation, trimmed to fit the context."""
        self.messages.append({"role": "user", "content": turn})
        budget = max(1, self.args.max_context - self.args.max_new_tokens)
        while True:
            ids = self.tok.apply_chat_template(
                self.messages,
                add_generation_prompt=True,
                return_tensors="pt",
                # Qwen3-style templates honour this; others ignore the variable
                enable_thinking=self.args.thinking,
            )
            if not hasattr(ids, "shape"):  # some versions hand back a BatchEncoding
                ids = ids["input_ids"]
            if ids.shape[1] <= budget:
                return ids
            if not self._drop_oldest():
                return None

    def _drop_oldest(self) -> bool:
        """Drop the oldest non-system turn; False when nothing is left to drop."""
        for i, msg in enumerate(self.messages):
            if msg["role"] == "system":
                continue
            if i + 1 < len(self.messages):  # never drop the message just added
                del self.messages[i]
                self.messages = [m for m in self.messages if m["role"] != "tool"]
                sys.stderr.write("[chat] context is full, dropped the oldest turn\n")
                return True
            break
        return False

    # --------------------------------------------------------------- streaming
    def _print_token(self, token_id: int, pending: List[int]) -> List[int]:
        """Detokenize lazily: a token can split a multi-byte character."""
        pending.append(token_id)
        text = self.tok.decode(pending, skip_special_tokens=True)
        if text.endswith("\ufffd"):  # incomplete character, wait for the next token
            return pending
        sys.stdout.write(text)
        sys.stdout.flush()
        return []

    async def ask(self, turn: str) -> str:
        ids = self._encode(turn)
        if ids is None:
            sys.stderr.write("[chat] the message does not fit the context even alone\n")
            self.messages.pop()
            return ""
        n_prompt = int(ids.shape[1])
        t0 = time.perf_counter()
        first = await self.session.send(ids)
        ttft = time.perf_counter() - t0
        answer: List[int] = []
        pending: List[int] = []
        token = int(first.reshape(-1)[-1])
        t1 = time.perf_counter()
        while True:
            if token in self.stop_ids:
                break
            answer.append(token)
            pending = self._print_token(token, pending)
            if len(answer) >= self.args.max_new_tokens:
                break
            async for nxt in self.session.generate(1):
                token = int(nxt)
        dt = time.perf_counter() - t1
        rate = len(answer) / dt if dt > 0 else 0.0
        sys.stdout.write(
            f"\n[chat] prompt {n_prompt} tok, {len(answer)} new tok, "
            f"TTFT {ttft * 1000:.0f} ms, {rate:.1f} tok/s\n"
        )
        sys.stdout.flush()
        self.messages.append({"role": "assistant", "content": self.tok.decode(answer, skip_special_tokens=True)})
        return self.tok.decode(answer, skip_special_tokens=True)

    async def start(self) -> None:
        """Connect, learn what the worker supports, and set this session's sampling."""
        await self.session.connect()
        if self.session.max_len:
            if self.args.max_context > self.session.max_len:
                sys.stderr.write(
                    f"[chat] worker holds {self.session.max_len} tokens, "
                    f"--max-context lowered from {self.args.max_context}\n"
                )
                self.args.max_context = self.session.max_len
        if not self.session.sampling:
            if self.args.temperature > 0:
                sys.stderr.write(
                    "[chat] this worker decodes greedily only "
                    "(start it with BLOOMBEE_SAMPLING=1); ignoring temperature/top-p\n"
                )
        else:
            # always set the session's parameters: the worker's own default (0.7/0.9
            # from its environment) must not leak into a client that asked for T=0
            await self.session.set_sampling(
                self.args.temperature, self.args.top_p, self.args.seed
            )
            print(
                f"[chat] sampling: T={self.args.temperature} "
                f"top_p={self.args.top_p} seed={self.args.seed}",
                flush=True,
            )

    async def reset(self) -> None:
        # Take a fresh session instead of reusing this one: a new connection gets a
        # clean row, so a reset conversation answers exactly like a fresh one (same
        # seed, same prompt, same tokens) without relying on what the old session
        # left in its KV cache.
        self.messages = [m for m in self.messages if m["role"] == "system"]
        await self.session.close()
        await self.session.connect()
        if self.session.sampling:
            await self.session.set_sampling(
                self.args.temperature, self.args.top_p, self.args.seed
            )
        print("[chat] conversation cleared", flush=True)

    async def close(self) -> None:
        await self.session.close()


async def repl(chat: Chat) -> None:
    print(f"[chat] connected; {REPL_HELP}", flush=True)
    while True:
        try:
            line = await asyncio.get_running_loop().run_in_executor(None, lambda: input("\nyou> "))
        except EOFError:
            break
        line = line.strip()
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/reset":
            await chat.reset()
            continue
        sys.stdout.write("bot> ")
        sys.stdout.flush()
        await chat.ask(line)


async def main_async(args) -> int:
    chat = Chat(args)
    try:
        await chat.start()
        if args.prompt:
            await chat.ask(args.prompt)
            return 0
        await repl(chat)
    except (ConnectionError, asyncio.IncompleteReadError, OSError) as exc:
        sys.stderr.write(
            f"[chat] cannot talk to the chain at {args.host}:{args.port} ({type(exc).__name__}).\n"
            "start a worker with BLOOMBEE_MONOLITHIC=1 and BLOOMBEE_CHAIN_LISTEN=0.0.0.0:32801\n"
        )
        return 1
    finally:
        await chat.close()
    return 0


def main() -> int:
    import logging

    from transformers import logging as hf_logging

    hf_logging.set_verbosity_error()  # keep the chat clean
    for noisy in ("httpx", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=32801)
    parser.add_argument("--model", required=True, help="tokenizer to use (the worker's model)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--max-context",
        type=int,
        default=512,
        help="tokens the worker can hold (its --inference_max_length); older turns are dropped",
    )
    parser.add_argument("--system", default=None)
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="let a reasoning model emit its  thinking block (slower, more tokens)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="0 = greedy; needs a worker started with BLOOMBEE_SAMPLING=1",
    )
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0, help="per-session RNG seed")
    parser.add_argument("--prompt", default=None, help="ask one question and exit")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())

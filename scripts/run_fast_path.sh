#!/usr/bin/env bash
# Fast path in one command: a packed-graph worker plus the self-driving decode
# chain, with an N-session benchmark.
#
#   ./scripts/run_fast_path.sh bench                       # width 8, 8 clients, 64 tokens
#   ./scripts/run_fast_path.sh bench --rows 4 --clients 4  # a smaller deployment
#   ./scripts/run_fast_path.sh serve --rows 8              # leave the worker running
#   ./scripts/run_fast_path.sh down                        # stop the containers
#
# The worker is the configuration from docs/RUNBOOK.md: one 0:28 span on one GPU
# with BLOOMBEE_MONOLITHIC=1 (packed weights, one captured graph per step),
# fast-only mode, the decode-chain listener on --chain-port and the replay width
# BLOOMBEE_CHAIN_BATCH equal to --rows. `bench` opens N concurrent chain sessions
# against it and prints per-client and aggregate tokens/s.
#
# The checkout's src/bloombee is mounted over the copy inside the image, so this
# runs the code from the current clone. The model cache is --hf-dir (mounted at
# /opt/hf); the first run downloads the model there.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

usage() {
  cat <<'EOF'
usage: scripts/run_fast_path.sh [bench|serve|down] [options]

Modes:
  bench   start bootstrap + worker, run the clients, print results, stop  (default)
  serve   start bootstrap + worker and leave them running
  down    stop and remove the containers started here

Benchmark (bench):
  --rows N            replay width = KV rows = BLOOMBEE_CHAIN_BATCH      [8]
  --clients N         concurrent chain sessions                           [rows]
  --steps N           tokens generated per session                        [64]
  --check             decode every prompt solo first, print match_solo    [default]
  --no-check          skip the solo reference pass

Worker:
  --model NAME        Hugging Face model (tokenizer fetched too)          [Qwen/Qwen3-0.6B]
  --blocks A:B        layer range served by the worker                    [0:28]
  --max-len N         context / KV length per row                         [512]
  --dtype DTYPE       float16, bfloat16, float32, ...                     [float16]
  --handlers N        RPC handler processes (standard path only)          [2]
  --temperature F     0 = greedy; > 0 turns on in-graph sampling          [0]
  --top-p F           nucleus cutoff when sampling                        [0.9]
  --seed N            sampling seed (reproducible)                        [0]
  --window MS         chain coalescing window                             [1.0]
  --trace             log one line per replay (BLOOMBEE_CHAIN_TRACE=1)
  --chain-port N      decode-chain TCP port                               [32801]
  --dht-port N        bootstrap (DHT) port                                [31340]
  --p2p-port N        worker p2p port                                     [31341]

Image and paths:
  --image IMG         container image                                     [ghcr.io/tobusoo/bloombee:0.1.0-cu128]
  --src DIR           package directory to mount over the image's copy    [<repo>/src/bloombee]
  --hf-dir DIR        model cache, mounted at /opt/hf                     [~/.cache/bloombee-hf]
  --keep              leave the worker running after bench
  --name NAME         container name prefix                               [bb-fast]
  -h, --help          this text
EOF
}

MODE="${1:-bench}"
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in
  bench|serve|down) ;;
  -h|--help|help) usage; exit 0 ;;
  *) echo "unknown mode: $MODE" >&2; usage >&2; exit 2 ;;
esac

MODEL="Qwen/Qwen3-0.6B"
BLOCKS="0:28"
ROWS=8
CLIENTS=""
STEPS=64
MAX_LEN=512
DTYPE="float16"
HANDLERS=2
TEMPERATURE=0
TOP_P=0.9
SEED=0
WINDOW=1.0
CHAIN_PORT=32801
DHT_PORT=31340
P2P_PORT=31341
HF_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/bloombee-hf"
IMAGE="ghcr.io/tobusoo/bloombee:0.1.0-cu128"
SRC="$ROOT/src/bloombee"
CHECK=1
KEEP=0
TRACE=0
NAME="bb-fast"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rows) ROWS="${2:?--rows needs a value}"; shift 2 ;;
    --clients) CLIENTS="${2:?--clients needs a value}"; shift 2 ;;
    --steps) STEPS="${2:?--steps needs a value}"; shift 2 ;;
    --model) MODEL="${2:?--model needs a value}"; shift 2 ;;
    --blocks) BLOCKS="${2:?--blocks needs a value}"; shift 2 ;;
    --max-len) MAX_LEN="${2:?--max-len needs a value}"; shift 2 ;;
    --dtype) DTYPE="${2:?--dtype needs a value}"; shift 2 ;;
    --handlers) HANDLERS="${2:?--handlers needs a value}"; shift 2 ;;
    --temperature) TEMPERATURE="${2:?--temperature needs a value}"; shift 2 ;;
    --top-p) TOP_P="${2:?--top-p needs a value}"; shift 2 ;;
    --seed) SEED="${2:?--seed needs a value}"; shift 2 ;;
    --window) WINDOW="${2:?--window needs a value}"; shift 2 ;;
    --chain-port) CHAIN_PORT="${2:?--chain-port needs a value}"; shift 2 ;;
    --dht-port) DHT_PORT="${2:?--dht-port needs a value}"; shift 2 ;;
    --p2p-port) P2P_PORT="${2:?--p2p-port needs a value}"; shift 2 ;;
    --image) IMAGE="${2:?--image needs a value}"; shift 2 ;;
    --src) SRC="${2:?--src needs a value}"; shift 2 ;;
    --hf-dir) HF_DIR="${2:?--hf-dir needs a value}"; shift 2 ;;
    --name) NAME="${2:?--name needs a value}"; shift 2 ;;
    --check) CHECK=1; shift ;;
    --no-check) CHECK=0; shift ;;
    --keep) KEEP=1; shift ;;
    --trace) TRACE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
CLIENTS="${CLIENTS:-$ROWS}"

DHT_NAME="$NAME-dht"
WORKER_NAME="$NAME-worker"

if [[ "$MODE" == "down" ]]; then
  docker rm -f "$WORKER_NAME" "$DHT_NAME" >/dev/null 2>&1 || true
  echo "stopped $WORKER_NAME and $DHT_NAME"
  exit 0
fi

if [[ ! -f "$SRC/server/monolithic.py" ]]; then
  echo "error: $SRC does not look like the fast-path package (server/monolithic.py not found)" >&2
  echo "       run from the repository root or pass --src <repo>/src/bloombee" >&2
  exit 1
fi

if [[ "$MODE" == "bench" && "$ROWS" -gt 1 && "$CLIENTS" -gt "$ROWS" ]]; then
  echo "error: $CLIENTS clients but the replay width is $ROWS." >&2
  echo "       A connection beyond the width is dropped (no free row); raise --rows." >&2
  exit 2
fi

mkdir -p "$HF_DIR"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "pulling $IMAGE ..."
  docker pull "$IMAGE" >/dev/null
fi

docker rm -f "$WORKER_NAME" "$DHT_NAME" >/dev/null 2>&1 || true

SAMPLING=0
if awk -v t="$TEMPERATURE" 'BEGIN { exit !(t > 0) }'; then SAMPLING=1; fi

cleanup() {
  if [[ "$MODE" == "bench" && "$KEEP" == "0" ]]; then
    docker rm -f "$WORKER_NAME" "$DHT_NAME" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

docker run -d --name "$DHT_NAME" --network host -v "$HF_DIR:/opt/hf" "$IMAGE" \
  python -m bloombee.cli.run_dht \
    --host_maddrs /ip4/0.0.0.0/tcp/"$DHT_PORT" \
    --announce_maddrs /ip4/127.0.0.1/tcp/"$DHT_PORT" \
    --identity_path /opt/hf/"$DHT_NAME".id --no_relay --refresh_period 10 >/dev/null

ADDR=""
for _ in $(seq 1 60); do
  ADDR="$(docker logs "$DHT_NAME" 2>&1 | grep -oE "/ip4/[0-9.]+/tcp/$DHT_PORT/p2p/[A-Za-z0-9]+" | head -1 || true)"
  if [[ -n "$ADDR" ]]; then break; fi
  sleep 1
done
if [[ -z "$ADDR" ]]; then
  echo "bootstrap did not start:" >&2
  docker logs "$DHT_NAME" 2>&1 | tail -5 >&2
  exit 1
fi

WORKER_ENV=(
  -e BLOOMBEE_MONOLITHIC=1
  -e BLOOMBEE_FAST_ONLY=1
  -e BLOOMBEE_CHAIN_LISTEN=0.0.0.0:"$CHAIN_PORT"
  -e BLOOMBEE_CHAIN_BATCH="$ROWS"
  -e BLOOMBEE_MONO_SESSIONS="$ROWS"
  -e BLOOMBEE_SAMPLING="$SAMPLING"
  -e BLOOMBEE_SAMPLING_TEMPERATURE="$TEMPERATURE"
  -e BLOOMBEE_SAMPLING_TOP_P="$TOP_P"
  -e BLOOMBEE_CHAIN_BATCH_WINDOW_MS="$WINDOW"
)
if [[ "$TRACE" == "1" ]]; then WORKER_ENV+=(-e BLOOMBEE_CHAIN_TRACE=1); fi

docker run -d --name "$WORKER_NAME" --gpus all --network host --ipc=host \
  "${WORKER_ENV[@]}" \
  -v "$HF_DIR:/opt/hf" \
  -v "$SRC:/usr/local/lib/python3.11/site-packages/bloombee:ro" \
  "$IMAGE" python -m bloombee.cli.run_server "$MODEL" \
    --initial_peers "$ADDR" --dht_prefix "$NAME" \
    --block_indices "$BLOCKS" \
    --identity_path /opt/hf/"$WORKER_NAME".id \
    --host_maddrs /ip4/0.0.0.0/tcp/"$P2P_PORT" \
    --announce_maddrs /ip4/127.0.0.1/tcp/"$P2P_PORT" \
    --cache_dir /opt/hf/bloombee --torch_dtype "$DTYPE" \
    --batch_size 1 --num_handlers "$HANDLERS" \
    --inference_max_length "$MAX_LEN" >/dev/null

echo "waiting for the worker (model load; first run downloads it into $HF_DIR) ..."
logs=""
ready=0
for _ in $(seq 1 900); do
  logs="$(docker logs "$WORKER_NAME" 2>&1 || true)"
  case "$logs" in *"CHAIN] listening"*) ready=1; break ;; esac
  case "$logs" in *OutOfMemoryError*|*"RuntimeError:"*) break ;; esac
  if [[ "$(docker inspect -f '{{.State.Running}}' "$WORKER_NAME" 2>/dev/null || true)" != "true" ]]; then
    break
  fi
  sleep 1
done
if [[ "$ready" != "1" ]]; then
  echo "worker failed to start:" >&2
  docker logs "$WORKER_NAME" 2>&1 | tail -15 >&2
  exit 1
fi
printf '%s\n' "$logs" | grep -E "row mode|batched row engine|CHAIN\] listening" | tail -3 || true

if [[ "$MODE" == "bench" ]]; then
  BENCH_ARGS=(
    --host 127.0.0.1 --port "$CHAIN_PORT"
    --clients "$CLIENTS" --steps "$STEPS"
    --model "$MODEL"
    --temperature "$TEMPERATURE" --top-p "$TOP_P" --seed "$SEED"
  )
  if [[ "$CHECK" == "1" ]]; then BENCH_ARGS+=(--check); else BENCH_ARGS+=(--no-check); fi
  docker run --rm --network host -e HF_HOME=/opt/hf \
    -v "$HF_DIR:/opt/hf" \
    -v "$SRC:/usr/local/lib/python3.11/site-packages/bloombee:ro" \
    -v "$ROOT/benchmarks/chain_bench.py:/bbrun/chain_bench.py:ro" \
    --entrypoint python "$IMAGE" /bbrun/chain_bench.py "${BENCH_ARGS[@]}"
  if [[ "$KEEP" == "1" ]]; then
    echo "worker left running in $WORKER_NAME; stop with: $0 down --name $NAME"
  fi
else
  echo "worker is up: chain on 127.0.0.1:$CHAIN_PORT (rows=$ROWS, model=$MODEL)"
  echo "chat:"
  echo "  docker run --rm -it --network host -e HF_HOME=/opt/hf \\"
  echo "    -v \"$HF_DIR:/opt/hf\" \\"
  echo "    -v \"$SRC:/usr/local/lib/python3.11/site-packages/bloombee:ro\" \\"
  echo "    $IMAGE python -m bloombee.cli.run_chat --host 127.0.0.1 --port $CHAIN_PORT --model $MODEL --temperature $TEMPERATURE"
  echo "stop: $0 down --name $NAME"
fi

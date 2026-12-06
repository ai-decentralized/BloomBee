#!/usr/bin/env bash
# Run the BloomBee web dashboard next to the containerized swarm from sim/docker.
#
#   ./sim/docker/run.sh up          # 1) start the swarm (once)
#   ./dashboard/run.sh up           # 2) start the dashboard -> http://localhost:8080
#   ./dashboard/run.sh logs         #    dashboard logs
#   ./dashboard/run.sh down         #    stop the dashboard (the swarm keeps running)
#
# Options for `up`:
#   --build           rebuild the dashboard image even if it exists
#   --port N          host port (default 8080, or $DASHBOARD_PORT)
#   --token TOKEN     require this admin token for node management (or $DASHBOARD_ADMIN_TOKEN)
#   --no-docker       do not mount the Docker socket (no node management)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIM_ENV="$ROOT/sim/docker/.env"
NAME="${DASHBOARD_CONTAINER:-bloombee-dashboard}"
IMAGE="${DASHBOARD_IMAGE:-bloombee-dashboard:local}"
SIM_NETWORK="${SIM_NETWORK:-bloombee-sim_simnet}"
PORT="${DASHBOARD_PORT:-8080}"
TOKEN="${DASHBOARD_ADMIN_TOKEN:-}"

COMMAND="${1:-up}"
shift || true

load_sim_env() {
  if [[ ! -s "$SIM_ENV" ]]; then
    echo "ERROR: $SIM_ENV not found. Start the swarm first: ./sim/docker/run.sh up" >&2
    exit 2
  fi
  set -a
  # shellcheck disable=SC1090
  source "$SIM_ENV"
  set +a
  if [[ -z "${BOOTSTRAP_ADDR:-}" ]]; then
    echo "ERROR: BOOTSTRAP_ADDR is empty in $SIM_ENV. Is the swarm running? ./sim/docker/run.sh up" >&2
    exit 2
  fi
}

case "$COMMAND" in
  up)
    BUILD=0
    USE_DOCKER=1
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --build) BUILD=1; shift ;;
        --port) PORT="$2"; shift 2 ;;
        --token) TOKEN="$2"; shift 2 ;;
        --no-docker) USE_DOCKER=0; shift ;;
        *) echo "unknown up argument: $1" >&2; exit 2 ;;
      esac
    done
    load_sim_env
    BASE_IMAGE="${IMAGE_TAG:-bloombee-sim:cpu}"

    if ! docker network inspect "$SIM_NETWORK" >/dev/null 2>&1; then
      echo "ERROR: Docker network $SIM_NETWORK not found. Start the swarm first: ./sim/docker/run.sh up" >&2
      exit 2
    fi
    if [[ "$BUILD" == "1" ]] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
      echo "[dashboard] building $IMAGE on top of $BASE_IMAGE"
      docker build -f "$ROOT/dashboard/Dockerfile" --build-arg "BASE_IMAGE=$BASE_IMAGE" -t "$IMAGE" "$ROOT"
    fi

    docker rm -f "$NAME" >/dev/null 2>&1 || true
    run_args=(
      --name "$NAME"
      -p "127.0.0.1:${PORT}:8080"
      -e "BOOTSTRAP_ADDR=$BOOTSTRAP_ADDR"
      -e "MODEL=${MODEL:-Qwen/Qwen3-0.6B}"
      -e "DHT_PREFIX=${DHT_PREFIX:-sim-Qwen3-0-6B}"
      -e "CLIENT_DEVICE=${CLIENT_DEVICE:-cpu}"
      -e "CLIENT_DTYPE=${CLIENT_DTYPE:-float32}"
      -e "HF_HUB_OFFLINE=1" -e "TRANSFORMERS_OFFLINE=1"
      -e "BLOOMBEE_SKIP_VERSION_CHECK=1"
      --label "org.bloombee.role=dashboard"
    )
    [[ -n "$TOKEN" ]] && run_args+=(-e "DASHBOARD_ADMIN_TOKEN=$TOKEN")
    [[ "$USE_DOCKER" == "1" ]] && run_args+=(-v /var/run/docker.sock:/var/run/docker.sock)
    [[ "$USE_DOCKER" == "0" ]] && run_args+=(-e "DASHBOARD_NO_DOCKER=1")

    # The swarm network is internal (no published ports), so the container is created on the
    # default bridge for the published port and attached to the swarm network before it starts.
    docker create "${run_args[@]}" "$IMAGE" >/dev/null
    docker network connect "$SIM_NETWORK" "$NAME"
    docker start "$NAME" >/dev/null

    printf '[dashboard] waiting for http://localhost:%s ' "$PORT"
    for _ in $(seq 1 90); do
      if curl -fsS "http://127.0.0.1:${PORT}/api/info" >/dev/null 2>&1; then
        echo
        echo "[dashboard] ready: http://localhost:${PORT}"
        [[ -n "$TOKEN" ]] && echo "[dashboard] admin token is required for node management"
        exit 0
      fi
      if [[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]]; then
        echo; echo "ERROR: dashboard container exited; logs:" >&2
        docker logs --tail 80 "$NAME" >&2 || true
        exit 1
      fi
      printf '.'; sleep 1
    done
    echo; echo "ERROR: dashboard did not answer in 90 s; see: $0 logs" >&2
    exit 1
    ;;

  down)
    docker rm -f "$NAME" >/dev/null 2>&1 && echo "[dashboard] stopped" || echo "[dashboard] not running"
    ;;

  logs)
    docker logs --tail "${1:-200}" "$NAME"
    ;;

  *)
    echo "usage: $0 {up [--build] [--port N] [--token T] [--no-docker]|down|logs [N]}" >&2
    exit 2
    ;;
esac

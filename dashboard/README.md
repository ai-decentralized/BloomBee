# BloomBee dashboard

A web UI for a running BloomBee swarm:

- **Swarm** — models announced in the DHT, block coverage (gaps are red), which node serves which
  blocks, node state, address, throughput, free KV cache, dtype, version and pings between nodes.
- **Chat** — send a prompt to any model in the swarm and watch the answer stream token by token.
  Every answer shows time to first token, decode speed (tokens/s), p50 step latency, prompt/generated
  token counts and the route (which node served which blocks). Session totals and a per-request
  speed chart are on the right.
- **Nodes** — BloomBee containers on the same Docker host: start / stop / restart, logs, and
  "add worker" (clones an existing worker with a new block range). Remote nodes are visible in the
  Swarm tab but are not managed.

It is one Python process (`python -m bloombee.cli.run_dashboard`): FastAPI + a static page, no
frontend build step. It joins the DHT as a client, the same way `sim/wait_ready.py` does, so it
needs network access to the bootstrap and to the servers' announced addresses.

## Quick start with the container swarm (`sim/docker`)

```bash
./sim/docker/run.sh up        # the swarm: bootstrap + 2 workers (CPU), skip if it is already up
./dashboard/run.sh up         # the dashboard on top of the same image
open http://localhost:8080
```

`dashboard/run.sh up` builds `bloombee-dashboard:local` from the swarm image (`IMAGE_TAG` in
`sim/docker/.env`) the first time, attaches it to the swarm network and mounts the Docker socket
for node management. The port is bound to `127.0.0.1` only.

```bash
./dashboard/run.sh up --build             # rebuild after code changes
./dashboard/run.sh up --port 9000
./dashboard/run.sh up --token s3cret      # node management requires this token
./dashboard/run.sh up --no-docker         # read-only: no Docker socket
./dashboard/run.sh logs
./dashboard/run.sh down
```

Workers added from the dashboard are not part of the generated compose file, so
`./sim/docker/run.sh down` / `up` leave them alone (remove them with the "Remove" button).
If the swarm was recreated while they were stopped (new network after `up`, new bootstrap id
after `down --clean`), "Start" / "Restart" recreates the container with the same blocks, name and
IP, attached to the current network and bootstrap.

## Any other swarm

Without Docker:

```bash
pip install -e ".[dashboard]"
python -m bloombee.cli.run_dashboard --initial_peers "$BOOTSTRAP" --port 8080
```

With the `deploy/docker` image (weights mounted the same way as for the workers):

```bash
docker build -f dashboard/Dockerfile --build-arg BASE_IMAGE=bloombee:0.1.0-cpu -t bloombee-dashboard .
docker run -d --name bloombee-dashboard --network host \
  -v /srv/hf:/opt/hf -v /var/run/docker.sock:/var/run/docker.sock \
  -e DASHBOARD_ADMIN_TOKEN=s3cret \
  bloombee-dashboard --initial_peers "$BOOTSTRAP" --port 8080
```

The chat client loads the embeddings and LM head locally, so it needs the model files. Models
registered in the DHT with a Hugging Face repository are found automatically; for a local
directory or a private swarm (`_`-prefixed `--dht_prefix`) pass `--model_path DHT_PREFIX=PATH`.

| Option | Env | Default | |
|---|---|---|---|
| `--initial_peers` | `BOOTSTRAP_ADDR` | — | bootstrap multiaddr(s) |
| `--port` / `--host` | `DASHBOARD_PORT` / `DASHBOARD_HOST` | `8080` / `0.0.0.0` | |
| `--model_path P=PATH` | `DHT_PREFIX` + `MODEL` | — | repeatable |
| `--admin_token` | `DASHBOARD_ADMIN_TOKEN` | none | required for node actions and logs if set |
| `--no_docker` | `DASHBOARD_NO_DOCKER=1` | off | disable node management |
| `--client_dtype` / `--client_device` | `CLIENT_DTYPE` / `CLIENT_DEVICE` | `float32` / `cpu` | chat client |
| `--refresh_period` | | `5` | seconds between DHT polls |

Without `--admin_token` anyone who can open the page can stop and start nodes. Keep the port on
localhost or set a token before exposing it.

## API

The page only uses this JSON API, so scripts can use it too:

| Method | Path | |
|---|---|---|
| GET | `/api/info` | version, bootstrap, whether Docker / admin token are enabled |
| GET | `/api/swarm` | models, per-block servers, per-node info (refreshed in the background) |
| POST | `/api/chat` | server-sent events: `status`, `route`, `token`…, then `done` with stats or `error` |
| GET | `/api/stats` | totals and the last 50 requests |
| GET | `/api/nodes` | local BloomBee containers |
| POST | `/api/nodes` | `{"template": "<worker container>", "blocks": "0:14", "name": null}` |
| POST | `/api/nodes/{name}/{start,stop,restart,remove}` | `remove` only for workers added from the dashboard |
| GET | `/api/nodes/{name}/logs?tail=200` | |

Interactive docs: `http://localhost:8080/docs`.

```bash
curl -N -X POST localhost:8080/api/chat -H 'Content-Type: application/json' \
  -d '{"dht_prefix": "sim-Qwen3-0-6B", "prompt": "Say hello", "max_new_tokens": 16}'
```

## How the numbers are measured

Generation opens one inference session and calls `generate(max_new_tokens=1)` inside it for every
token (the chat.petals.dev pattern), so each step is timed separately:

- **time to first token** — from the request to the first token, including client loading on
  the first request, the route search and the prefill;
- **decode speed** — tokens after the first one divided by their total step time;
- **step p50 / p90** — latency of a single decode step through the whole pipeline.

Greedy decoding (temperature 0) uses BloomBee's fast generate path; sampling uses the regular
transformers path. Requests to the same model are served one at a time.

## Files

```text
src/bloombee/cli/run_dashboard.py   entry point
src/bloombee/dashboard/swarm.py     DHT polling (models, blocks, nodes)
src/bloombee/dashboard/chat.py      streaming generation + statistics
src/bloombee/dashboard/nodes.py     Docker node management
src/bloombee/dashboard/app.py       HTTP API
src/bloombee/dashboard/static/      the page (HTML/CSS/JS, no build)
dashboard/Dockerfile, run.sh        container image and launcher
tests/test_dashboard.py             unit tests
```

"""FastAPI application: JSON API + static single-page UI."""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import bloombee
from bloombee.dashboard.chat import ChatEngine, GenerationRequest
from bloombee.dashboard.nodes import DockerNodeManager, NodeManagerUnavailable
from bloombee.dashboard.swarm import SwarmMonitor

STATIC_DIR = Path(__file__).parent / "static"


class ChatBody(BaseModel):
    dht_prefix: str
    prompt: str = Field(min_length=1, max_length=20000)
    max_new_tokens: int = Field(64, ge=1, le=4096)
    temperature: float = Field(0.0, ge=0.0, le=5.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    use_chat_template: bool = True
    system_prompt: Optional[str] = Field(None, max_length=5000)


class AddWorkerBody(BaseModel):
    template: str
    blocks: str
    name: Optional[str] = None


def create_app(
    *,
    monitor: SwarmMonitor,
    chat: ChatEngine,
    nodes: Optional[DockerNodeManager],
    admin_token: Optional[str],
    initial_peers: list,
) -> FastAPI:
    app = FastAPI(title="BloomBee dashboard", version=bloombee.__version__)

    def require_admin(x_admin_token: Optional[str] = Header(None)) -> None:
        if admin_token and not (x_admin_token and secrets.compare_digest(x_admin_token, admin_token)):
            raise HTTPException(401, "Admin token required for this action")

    def node_manager() -> DockerNodeManager:
        if nodes is None:
            raise HTTPException(503, "Node management is disabled (--no_docker)")
        return nodes

    # ------------------------------------------------------------------ UI

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # ------------------------------------------------------------------ info

    @app.get("/api/info")
    def info() -> Dict[str, Any]:
        docker_state = nodes.available() if nodes is not None else {"available": False, "error": "disabled"}
        return {
            "version": bloombee.__version__,
            "initial_peers": initial_peers,
            "admin_token_required": bool(admin_token),
            "docker": docker_state,
            "configured_models": sorted(chat.model_paths),
        }

    @app.get("/api/swarm")
    def swarm() -> Dict[str, Any]:
        return monitor.snapshot()

    @app.post("/api/swarm/refresh")
    def swarm_refresh() -> Dict[str, Any]:
        monitor.refresh_now()
        return {"ok": True}

    # ------------------------------------------------------------------ chat

    @app.post("/api/chat")
    async def chat_stream(body: ChatBody):
        """Server-sent events: one JSON object per ``data:`` line."""
        request = GenerationRequest(**body.model_dump())
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def worker():
            try:
                for event in chat.generate(request):
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, name="chat-generate", daemon=True).start()

        async def events():
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    @app.get("/api/stats")
    def stats() -> Dict[str, Any]:
        return chat.stats()

    # ------------------------------------------------------------------ nodes

    def _call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except NodeManagerUnavailable as exc:
            raise HTTPException(503, str(exc))
        except PermissionError as exc:
            raise HTTPException(403, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:
            if type(exc).__name__ == "NotFound":
                raise HTTPException(404, "Container not found")
            raise HTTPException(500, f"{type(exc).__name__}: {exc}")

    @app.get("/api/nodes")
    def list_nodes() -> Dict[str, Any]:
        manager = node_manager()
        return {"nodes": _call(manager.list_nodes)}

    @app.get("/api/nodes/{name}/logs", dependencies=[Depends(require_admin)])
    def node_logs(name: str, tail: int = 200) -> Dict[str, Any]:
        return {"name": name, "logs": _call(node_manager().logs, name, tail)}

    @app.post("/api/nodes/{name}/{action}", dependencies=[Depends(require_admin)])
    def node_action(name: str, action: str) -> Dict[str, Any]:
        manager = node_manager()
        handlers = {"start": manager.start, "stop": manager.stop, "restart": manager.restart, "remove": manager.remove}
        if action not in handlers:
            raise HTTPException(404, f"Unknown action {action}")
        _call(handlers[action], name)
        monitor.refresh_now()
        return {"ok": True}

    @app.post("/api/nodes", dependencies=[Depends(require_admin)])
    def add_worker(body: AddWorkerBody) -> Dict[str, Any]:
        node = _call(node_manager().add_worker, body.template, body.blocks, body.name)
        monitor.refresh_now()
        return {"ok": True, "node": node}

    return app
